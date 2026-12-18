package com.wearai.localtts.server.client

import com.wearai.localtts.client.ClientSegmentMetrics
import com.wearai.localtts.client.ConnectionState
import com.wearai.localtts.client.LocalTtsClient
import com.wearai.localtts.client.audio.PcmAudioSink
import com.wearai.localtts.client.audio.PcmAudioTrackPlayer
import com.wearai.localtts.protocol.TtsProtocolConstants
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient
import java.util.UUID
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

enum class PlaybackDeliveryMode(val shortLabel: String, val label: String) {
    STREAMING("Streaming", "Streaming (逐次生成＆再生)"),
    BATCH("Batch", "Batch (一括生成→再生)"),
}

data class TtsPresetUtterance(
    val label: String,
    val text: String,
    val language: String = "ja",
)

data class TtsTestRunRecord(
    val runId: Long,
    val wsUrl: String,
    val engineLabel: String,
    val deliveryMode: PlaybackDeliveryMode = PlaybackDeliveryMode.STREAMING,
    val text: String,
    val playbackStartMs: Long?,
    val generationCompleteMs: Long,
    val firstAudioRxMs: Long?,
    val totalAudioMs: Long,
    val rtf: Double,
    val cancelled: Boolean = false,
    val error: String? = null,
    val timeline: TtsTimelineTrace? = null,
    val sampleRate: Int = TtsProtocolConstants.DEFAULT_SAMPLE_RATE,
    val recordedPcm: ByteArray? = null,
    val createdAtMs: Long = System.currentTimeMillis(),
) {
    val hasAudio: Boolean get() = recordedPcm != null && recordedPcm.isNotEmpty()
}

data class LoopbackTesterUiState(
    val wsUrl: String = LoopbackTtsTester.defaultLoopbackUrl(TtsProtocolConstants.DEFAULT_PORT),
    val deliveryMode: PlaybackDeliveryMode = PlaybackDeliveryMode.STREAMING,
    val isBusy: Boolean = false,
    val playingRunId: Long? = null,
    val connectedEngine: String? = null,
    val statusMessage: String = "Idle",
    val latestRun: TtsTestRunRecord? = null,
    val history: List<TtsTestRunRecord> = emptyList(),
)

/**
 * Wraps a [PcmAudioSink] to timestamp the first received PCM frame (`firstAudioRxNs`),
 * record per-chunk receive timestamps for timeline profiling, retain the received PCM
 * stream for replay, support [PlaybackDeliveryMode.STREAMING] vs [PlaybackDeliveryMode.BATCH]
 * (buffer until generation completes, then play), and measure total received PCM duration.
 */
class TimingPcmAudioSink(
    private val delegate: PcmAudioSink,
) : PcmAudioSink {
    private data class RawRxChunk(val rxNs: Long, val audioMs: Long)

    @Volatile
    private var sampleRate: Int = TtsProtocolConstants.DEFAULT_SAMPLE_RATE

    @Volatile
    var deliveryMode: PlaybackDeliveryMode = PlaybackDeliveryMode.STREAMING

    private val firstAudioRxNs = AtomicLong(-1L)
    private val totalPcmBytes = AtomicLong(0L)
    private val batchBuffer = java.io.ByteArrayOutputStream()
    private val recordedBuffer = java.io.ByteArrayOutputStream()
    private val rxChunks = mutableListOf<RawRxChunk>()

    fun resetTiming(mode: PlaybackDeliveryMode = PlaybackDeliveryMode.STREAMING) {
        deliveryMode = mode
        firstAudioRxNs.set(-1L)
        totalPcmBytes.set(0L)
        synchronized(batchBuffer) { batchBuffer.reset() }
        synchronized(recordedBuffer) { recordedBuffer.reset() }
        synchronized(rxChunks) { rxChunks.clear() }
    }

    fun firstAudioRxTimeNs(): Long = firstAudioRxNs.get()

    fun currentSampleRate(): Int = sampleRate

    fun snapshotRecordedPcm(): ByteArray? = synchronized(recordedBuffer) {
        if (recordedBuffer.size() == 0) null else recordedBuffer.toByteArray()
    }

    fun snapshotRxChunks(t0Ns: Long): List<ClientRxChunk> = synchronized(rxChunks) {
        rxChunks.mapIndexed { idx, raw ->
            ClientRxChunk(
                index = idx,
                rxMs = ((raw.rxNs - t0Ns) / 1_000_000L).coerceAtLeast(0L),
                audioMs = raw.audioMs,
            )
        }
    }

    fun receivedAudioMs(): Long {
        val sr = sampleRate.coerceAtLeast(1)
        val samples = totalPcmBytes.get() / 2L
        return (samples * 1_000L) / sr
    }

    override fun onStreamStart(sampleRate: Int) {
        if (sampleRate > 0) this.sampleRate = sampleRate
        delegate.onStreamStart(sampleRate)
    }

    override fun writePcm(pcmBytes: ByteArray) {
        if (pcmBytes.isNotEmpty()) {
            val nowNs = System.nanoTime()
            firstAudioRxNs.compareAndSet(-1L, nowNs)
            totalPcmBytes.addAndGet(pcmBytes.size.toLong())
            val sr = sampleRate.coerceAtLeast(1)
            val chunkAudioMs = ((pcmBytes.size / 2L) * 1_000L) / sr
            synchronized(rxChunks) {
                rxChunks.add(RawRxChunk(rxNs = nowNs, audioMs = chunkAudioMs))
            }
            synchronized(recordedBuffer) {
                val remaining = MAX_RECORDED_PCM_BYTES - recordedBuffer.size()
                if (remaining > 0) {
                    recordedBuffer.write(pcmBytes, 0, minOf(pcmBytes.size, remaining))
                }
            }
        }
        if (deliveryMode == PlaybackDeliveryMode.BATCH) {
            synchronized(batchBuffer) { batchBuffer.write(pcmBytes) }
        } else {
            delegate.writePcm(pcmBytes)
        }
    }

    override fun onStreamComplete() {
        if (deliveryMode == PlaybackDeliveryMode.BATCH) {
            val allBytes = synchronized(batchBuffer) {
                batchBuffer.toByteArray().also { batchBuffer.reset() }
            }
            if (allBytes.isNotEmpty()) {
                delegate.writePcm(allBytes)
            }
        }
        delegate.onStreamComplete()
    }

    override fun interrupt() {
        synchronized(batchBuffer) { batchBuffer.reset() }
        delegate.interrupt()
    }

    override fun release() {
        synchronized(batchBuffer) { batchBuffer.reset() }
        synchronized(recordedBuffer) { recordedBuffer.reset() }
        delegate.release()
    }

    companion object {
        // Cap recorded clip buffer at ~60 seconds of 48kHz 16-bit mono PCM (~5.76 MB)
        private const val MAX_RECORDED_PCM_BYTES = 48_000 * 2 * 60
    }
}

/**
 * Built-in WebSocket TTS client & latency profiler embedded in Terminal B (`server-app`).
 *
 * Uses the exact same `:client-sdk` (`LocalTtsClient` + `PcmAudioTrackPlayer`) stack as
 * Terminal A so loopback (`ws://127.0.0.1:<port>/v1/tts/stream`) or remote-server tests
 * measure realistic end-to-end latency:
 *  - `playbackStartMs`: request send -> `AudioTrack.play()` start
 *  - `generationCompleteMs`: request send -> final `SegmentEnd` received
 *  - `firstAudioRxMs`: request send -> first PCM binary frame received (TTFA)
 */
class LoopbackTtsTester(
    private val okHttpClient: OkHttpClient = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(0, TimeUnit.MILLISECONDS)
        .build(),
    private val audioSinkFactory: (onPlaybackStarted: () -> Unit) -> PcmAudioSink = { onStart ->
        PcmAudioTrackPlayer(onPlaybackStarted = onStart)
    },
    private val maxHistory: Int = MAX_HISTORY_SIZE,
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val playbackStartNs = AtomicLong(-1L)
    private val runCounter = AtomicLong(0L)
    private val cancelledFlag = AtomicBoolean(false)

    private val timingSink: TimingPcmAudioSink = TimingPcmAudioSink(
        delegate = audioSinkFactory {
            playbackStartNs.compareAndSet(-1L, System.nanoTime())
        },
    )

    private val client: LocalTtsClient = LocalTtsClient(
        audioSink = timingSink,
        scope = scope,
    )

    private val _state = MutableStateFlow(LoopbackTesterUiState())
    val state: StateFlow<LoopbackTesterUiState> = _state.asStateFlow()

    @Volatile
    private var connectedUrl: String? = null

    @Volatile
    private var activeJob: Job? = null

    @Volatile
    private var replayJob: Job? = null

    @Volatile
    private var activeReplaySink: PcmAudioSink? = null

    fun generateAndPlayAsync(
        wsUrl: String,
        text: String,
        language: String = "ja",
        modeHint: String = "",
        deliveryMode: PlaybackDeliveryMode = PlaybackDeliveryMode.STREAMING,
    ): Job {
        stopReplayInternal()
        activeJob?.cancel()
        val job = scope.launch {
            generateAndPlay(
                wsUrl = wsUrl,
                text = text,
                language = language,
                modeHint = modeHint,
                deliveryMode = deliveryMode,
            )
        }
        activeJob = job
        return job
    }

    suspend fun generateAndPlay(
        wsUrl: String,
        text: String,
        language: String = "ja",
        modeHint: String = "",
        deliveryMode: PlaybackDeliveryMode = PlaybackDeliveryMode.STREAMING,
    ): TtsTestRunRecord {
        val trimmedUrl = wsUrl.trim()
        val trimmedText = text.trim()
        require(trimmedUrl.isNotEmpty()) { "WebSocket URL must not be empty" }
        require(trimmedText.isNotEmpty()) { "Test text must not be empty" }

        stopReplayInternal()
        cancelledFlag.set(false)
        timingSink.interrupt()
        timingSink.resetTiming(deliveryMode)
        playbackStartNs.set(-1L)

        _state.value = _state.value.copy(
            wsUrl = trimmedUrl,
            deliveryMode = deliveryMode,
            isBusy = true,
            statusMessage = "Connecting to $trimmedUrl (${deliveryMode.shortLabel})...",
        )

        var engineLabel = "unknown"
        var t0Ns = System.nanoTime()
        var metricsCollector: Job? = null
        var serverTotalAudioMs = 0L
        val collectedSegments = mutableListOf<ClientSegmentMetrics>()

        return try {
            val needConnect = connectedUrl != trimmedUrl || client.connectionState.value != ConnectionState.CONNECTED
            val hello = if (needConnect) {
                client.connect(trimmedUrl, okHttpClient = okHttpClient)
            } else {
                client.serverHello.value ?: client.connect(trimmedUrl, okHttpClient = okHttpClient)
            }
            connectedUrl = trimmedUrl
            engineLabel = buildString {
                append(hello.activeEngine)
                if (modeHint.isNotBlank()) {
                    append(" (")
                    append(modeHint)
                    append(")")
                }
            }

            _state.value = _state.value.copy(
                connectedEngine = hello.activeEngine,
                statusMessage = "Synthesizing [${deliveryMode.shortLabel}] via $engineLabel...",
            )

            val uttId = "loopback-${UUID.randomUUID()}"
            metricsCollector = scope.launch(Dispatchers.Unconfined) {
                client.segmentMetrics.collect { seg ->
                    if (seg.uttId == uttId) {
                        synchronized(collectedSegments) {
                            collectedSegments.add(seg)
                            serverTotalAudioMs += seg.serverMetrics.totalAudioMs
                        }
                    }
                }
            }

            t0Ns = System.nanoTime()
            client.speakText(
                text = trimmedText,
                uttId = uttId,
                language = language,
            )
            val genCompleteMs = ((System.nanoTime() - t0Ns) / 1_000_000L).coerceAtLeast(0L)
            val firstRx = timingSink.firstAudioRxTimeNs().takeIf { it >= 0L }?.let {
                ((it - t0Ns) / 1_000_000L).coerceAtLeast(0L)
            }
            val playStart = playbackStartNs.get().takeIf { it >= 0L }?.let {
                ((it - t0Ns) / 1_000_000L).coerceAtLeast(0L)
            }
            val segmentSnapshot = synchronized(collectedSegments) { collectedSegments.toList() }
            val rxSnapshot = timingSink.snapshotRxChunks(t0Ns)
            val timeline = TimelineTraceBuilder.build(
                segments = segmentSnapshot,
                rxChunks = rxSnapshot,
                playbackStartMs = playStart,
                generationCompleteMs = genCompleteMs,
            )
            val audioMs = maxOf(serverTotalAudioMs, timingSink.receivedAudioMs())
            val rtf = if (audioMs > 0L) genCompleteMs.toDouble() / audioMs.toDouble() else 0.0
            val wasCancelled = cancelledFlag.get()

            val record = TtsTestRunRecord(
                runId = runCounter.incrementAndGet(),
                wsUrl = trimmedUrl,
                engineLabel = engineLabel,
                deliveryMode = deliveryMode,
                text = trimmedText,
                playbackStartMs = playStart,
                generationCompleteMs = genCompleteMs,
                firstAudioRxMs = firstRx,
                totalAudioMs = audioMs,
                rtf = rtf,
                cancelled = wasCancelled,
                timeline = timeline,
                sampleRate = timingSink.currentSampleRate(),
                recordedPcm = timingSink.snapshotRecordedPcm(),
            )
            recordResult(
                record = record,
                status = if (wasCancelled) "Cancelled" else "Done [${deliveryMode.shortLabel}] (再生開始 ${playStart ?: "-"}ms / 生成完了 ${genCompleteMs}ms)",
            )
            record
        } catch (t: Throwable) {
            val elapsedMs = ((System.nanoTime() - t0Ns) / 1_000_000L).coerceAtLeast(0L)
            val wasCancelled = cancelledFlag.get()
            val playStart = playbackStartNs.get().takeIf { it >= 0L }?.let { ((it - t0Ns) / 1_000_000L).coerceAtLeast(0L) }
            val segmentSnapshot = synchronized(collectedSegments) { collectedSegments.toList() }
            val rxSnapshot = timingSink.snapshotRxChunks(t0Ns)
            val timeline = if (segmentSnapshot.isNotEmpty() || rxSnapshot.isNotEmpty()) {
                TimelineTraceBuilder.build(
                    segments = segmentSnapshot,
                    rxChunks = rxSnapshot,
                    playbackStartMs = playStart,
                    generationCompleteMs = elapsedMs,
                )
            } else {
                null
            }
            val record = TtsTestRunRecord(
                runId = runCounter.incrementAndGet(),
                wsUrl = trimmedUrl,
                engineLabel = engineLabel,
                deliveryMode = deliveryMode,
                text = trimmedText,
                playbackStartMs = playStart,
                generationCompleteMs = elapsedMs,
                firstAudioRxMs = timingSink.firstAudioRxTimeNs().takeIf { it >= 0L }?.let { ((it - t0Ns) / 1_000_000L).coerceAtLeast(0L) },
                totalAudioMs = timingSink.receivedAudioMs(),
                rtf = 0.0,
                cancelled = wasCancelled,
                error = if (wasCancelled) null else (t.message ?: t::class.simpleName),
                timeline = timeline,
                sampleRate = timingSink.currentSampleRate(),
                recordedPcm = timingSink.snapshotRecordedPcm(),
            )
            recordResult(
                record = record,
                status = if (wasCancelled) "Cancelled" else "Error: ${record.error}",
            )
            record
        } finally {
            metricsCollector?.cancel()
        }
    }

    fun replayRunAsync(runId: Long): Job {
        stopReplayInternal()
        val job = scope.launch {
            replayRun(runId)
        }
        replayJob = job
        return job
    }

    suspend fun replayRun(runId: Long): Boolean {
        val record = _state.value.history.firstOrNull { it.runId == runId } ?: return false
        val pcm = record.recordedPcm?.takeIf { it.isNotEmpty() } ?: return false

        val sink = audioSinkFactory {}
        activeReplaySink = sink
        _state.value = _state.value.copy(
            playingRunId = runId,
            statusMessage = "Replaying #$runId (${record.engineLabel})...",
        )
        return try {
            sink.onStreamStart(record.sampleRate)
            val chunkSize = 4096
            var offset = 0
            while (offset < pcm.size) {
                if (!kotlinx.coroutines.currentCoroutineContext().let { kotlinx.coroutines.Job.Key.let { k -> it[k]?.isActive != false } }) {
                    break
                }
                val len = minOf(chunkSize, pcm.size - offset)
                sink.writePcm(pcm.copyOfRange(offset, offset + len))
                offset += len
            }
            sink.onStreamComplete()
            true
        } catch (_: kotlinx.coroutines.CancellationException) {
            runCatching { sink.interrupt() }
            false
        } finally {
            runCatching { sink.release() }
            if (activeReplaySink === sink) {
                activeReplaySink = null
            }
            if (_state.value.playingRunId == runId) {
                _state.value = _state.value.copy(
                    playingRunId = null,
                    statusMessage = "Idle",
                )
            }
        }
    }

    fun stopReplayAsync() {
        stopReplayInternal()
    }

    private fun stopReplayInternal() {
        replayJob?.cancel()
        replayJob = null
        runCatching { activeReplaySink?.interrupt() }
        activeReplaySink = null
        if (_state.value.playingRunId != null) {
            _state.value = _state.value.copy(
                playingRunId = null,
                statusMessage = "Replay stopped",
            )
        }
    }

    fun cancelPlaybackAsync() {
        cancelledFlag.set(true)
        stopReplayInternal()
        scope.launch {
            runCatching { client.cancelCurrentSpeech("ui_barge_in") }
            timingSink.interrupt()
            _state.value = _state.value.copy(
                isBusy = false,
                statusMessage = "Cancelled",
            )
        }
    }

    fun clearHistory() {
        stopReplayInternal()
        _state.value = _state.value.copy(
            latestRun = null,
            history = emptyList(),
        )
    }

    fun release() {
        stopReplayInternal()
        activeJob?.cancel()
        runCatching { client.close() }
        scope.cancel()
    }

    private fun recordResult(record: TtsTestRunRecord, status: String) {
        val updatedHistory = (listOf(record) + _state.value.history).take(maxHistory)
        _state.value = _state.value.copy(
            isBusy = false,
            statusMessage = status,
            latestRun = record,
            history = updatedHistory,
        )
    }

    companion object {
        const val MAX_HISTORY_SIZE = 10

        fun defaultLoopbackUrl(port: Int): String =
            "ws://127.0.0.1:$port${TtsProtocolConstants.WS_STREAM_PATH}"

        val PRESET_UTTERANCES: List<TtsPresetUtterance> = listOf(
            TtsPresetUtterance(
                label = "短文",
                text = "あ、わかりました。確認しますね。",
            ),
            TtsPresetUtterance(
                label = "難読漢字",
                text = "今日は一月一日です。辛い料理を食べに行きます。日本橋で待ち合わせましょう。",
            ),
            TtsPresetUtterance(
                label = "英日混在",
                text = "Galaxy S26 Ultra の USB-C で WebSocket 経由の 48kHz Raw PCM をストリーミングしています。",
            ),
            TtsPresetUtterance(
                label = "長文",
                text = "今の構成だと、カメラとマイクの処理を端末エーに任せて、音声合成だけを端末ビーに逃がす形になります。なので、展示会みたいに電波が混んでいる場所でも途切れにくいんですよ。",
            ),
        )
    }
}
