package com.wearai.localtts.server.net

import com.wearai.localtts.protocol.ChunkTimingRecord
import com.wearai.localtts.protocol.PcmAudioFrame
import com.wearai.localtts.protocol.PcmFrameCodec
import com.wearai.localtts.protocol.PcmFrameFlags
import com.wearai.localtts.protocol.SegmentEnd
import com.wearai.localtts.protocol.SegmentStart
import com.wearai.localtts.protocol.SynthesisMetrics
import com.wearai.localtts.protocol.SynthesizeRequest
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.TtsEngine
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean

data class ScheduledTask(
    val request: SynthesizeRequest,
    val onSegmentStart: suspend (SegmentStart) -> Unit,
    val onPcmFrame: suspend (PcmAudioFrame) -> Unit,
    val onSegmentEnd: suspend (SegmentEnd) -> Unit,
    val onCancelled: suspend (uttId: String, segIndex: Int) -> Unit,
    val onError: suspend (uttId: String, code: String, message: String) -> Unit,
)

/**
 * Serializes TTS inference requests across the single dedicated neural engine on Terminal B
 * while supporting immediate barge-in cancellation by uttId.
 */
class SynthesisScheduler(
    private val scope: CoroutineScope,
    private val engineProvider: () -> TtsEngine,
    private val onMetricsRecorded: (SynthesisMetrics) -> Unit = {},
    private val inferenceMutex: Mutex = Mutex(),
    private val onSynthesisStateChanged: (active: Boolean, engineId: String, uttId: String) -> Unit = { _, _, _ -> },
) {
    private val queue = Channel<ScheduledTask>(capacity = Channel.UNLIMITED)
    private val cancelledUtterances = ConcurrentHashMap.newKeySet<String>()

    @Volatile
    private var activeUttId: String? = null

    @Volatile
    private var activeCancelFlag: AtomicBoolean? = null

    private val workerJob: Job = scope.launch {
        for (task in queue) {
            processTask(task)
        }
    }

    fun enqueue(task: ScheduledTask) {
        cancelledUtterances.remove(task.request.uttId)
        queue.trySend(task)
    }

    /**
     * Immediately aborts the currently synthesizing utterance if it matches [uttId],
     * and marks any queued segments of [uttId] to be skipped cleanly.
     */
    fun cancelUtterance(uttId: String): Boolean {
        cancelledUtterances.add(uttId)
        val currentlyRunning = (activeUttId == uttId)
        if (currentlyRunning) {
            activeCancelFlag?.set(true)
        }
        return currentlyRunning
    }

    fun close() {
        activeCancelFlag?.set(true)
        queue.close()
        workerJob.cancel()
    }

    private suspend fun processTask(task: ScheduledTask) {
        val req = task.request
        if (cancelledUtterances.contains(req.uttId)) {
            task.onCancelled(req.uttId, req.segIndex)
            return
        }

        val engine = engineProvider()
        if (!engine.isReady) {
            task.onError(req.uttId, "ENGINE_NOT_READY", "TTS engine '${engine.id}' is not ready")
            return
        }

        val cancelFlag = AtomicBoolean(false)
        activeUttId = req.uttId
        activeCancelFlag = cancelFlag

        val uttHash = PcmFrameCodec.stableUtteranceHash(req.uttId)
        val sampleRate = engine.capabilities.nativeSampleRate
        val startNs = System.nanoTime()
        var firstAudioMs = -1L
        var prefillEndMs = 0L
        var lastChunkDoneMs = 0L
        var totalAudioMs = 0L
        var chunkCount = 0
        val chunkTimings = mutableListOf<ChunkTimingRecord>()

        try {
            task.onSegmentStart(
                SegmentStart(
                    uttId = req.uttId,
                    uttHash = uttHash,
                    segIndex = req.segIndex,
                    sampleRate = sampleRate,
                ),
            )
            val prefillStartMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(0L)

            inferenceMutex.withLock {
                if (cancelFlag.get() || cancelledUtterances.contains(req.uttId)) {
                    cancelFlag.set(true)
                    return@withLock
                }
                onSynthesisStateChanged(true, engine.id, req.uttId)
                try {
                    engine.synthesizeStream(
                        request = EngineSynthesisRequest(
                            uttId = req.uttId,
                            segIndex = req.segIndex,
                            text = req.text,
                            language = req.language,
                            voiceId = req.voiceId,
                            styleInstruct = req.styleInstruct,
                            maxFrames = req.maxFrames ?: 256,
                        ),
                        cancelFlag = cancelFlag,
                    ).collect { chunk ->
                        if (cancelFlag.get() || cancelledUtterances.contains(req.uttId)) {
                            cancelFlag.set(true)
                            return@collect
                        }

                        val genEndMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(0L)
                        val genStartMs = if (chunkCount == 0) {
                            firstAudioMs = genEndMs
                            // Approximate prefill boundary as the lead-in before the first generated frame
                            prefillEndMs = (prefillStartMs + ((genEndMs - prefillStartMs) * 2L) / 3L)
                                .coerceIn(prefillStartMs, genEndMs)
                            prefillEndMs
                        } else {
                            lastChunkDoneMs
                        }

                        var flags = PcmFrameFlags.NONE
                        if (chunkCount == 0) flags = flags or PcmFrameFlags.FIRST_CHUNK
                        if (chunk.isLast) flags = flags or PcmFrameFlags.LAST_CHUNK

                        val frame = PcmAudioFrame(
                            uttHash = uttHash,
                            segIndex = req.segIndex,
                            seqNo = chunk.seqNo,
                            sampleRate = chunk.sampleRate,
                            flags = flags,
                            pcmBytes = chunk.pcmBytes,
                        )
                        totalAudioMs += frame.durationMs
                        chunkCount++

                        val sendStartMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(genEndMs)
                        task.onPcmFrame(frame)
                        val sendEndMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(sendStartMs)
                        lastChunkDoneMs = sendEndMs

                        if (chunk.pcmBytes.isNotEmpty()) {
                            chunkTimings.add(
                                ChunkTimingRecord(
                                    seqNo = chunk.seqNo,
                                    genStartMs = genStartMs,
                                    genEndMs = genEndMs,
                                    sendStartMs = sendStartMs,
                                    sendEndMs = sendEndMs,
                                    audioMs = frame.durationMs,
                                ),
                            )
                        }
                    }
                } finally {
                    onSynthesisStateChanged(false, engine.id, req.uttId)
                }
            }

            if (cancelFlag.get() || cancelledUtterances.contains(req.uttId)) {
                task.onCancelled(req.uttId, req.segIndex)
                return
            }

            val totalGenMs = ((System.nanoTime() - startNs) / 1_000_000L).coerceAtLeast(1L)
            val rtf = if (totalAudioMs > 0L) totalGenMs.toDouble() / totalAudioMs.toDouble() else 0.0
            val metrics = SynthesisMetrics(
                totalAudioMs = totalAudioMs,
                ttfaMs = if (firstAudioMs >= 0L) firstAudioMs else totalGenMs,
                totalGenMs = totalGenMs,
                rtf = rtf,
                chunkCount = chunkCount,
                prefillStartMs = prefillStartMs,
                prefillEndMs = prefillEndMs,
                chunkTimings = chunkTimings,
            )
            onMetricsRecorded(metrics)
            task.onSegmentEnd(
                SegmentEnd(
                    uttId = req.uttId,
                    segIndex = req.segIndex,
                    metrics = metrics,
                    stopReason = "eos",
                ),
            )
        } catch (ce: CancellationException) {
            throw ce
        } catch (t: Throwable) {
            task.onError(req.uttId, "SYNTHESIS_ERROR", t.message ?: t.javaClass.simpleName)
        } finally {
            activeUttId = null
            activeCancelFlag = null
        }
    }
}
