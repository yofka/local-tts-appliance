package com.wearai.localtts.server.client

import com.wearai.localtts.client.ClientSegmentMetrics
import com.wearai.localtts.client.ConnectionState
import com.wearai.localtts.client.LocalTtsClient
import com.wearai.localtts.client.audio.PcmAudioSink
import com.wearai.localtts.client.audio.PcmAudioTrackPlayer
import com.wearai.localtts.client.chunking.ChunkerConfig
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.service.RunResourceCaptureSession
import com.wearai.localtts.server.service.RunResourceProfile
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
    STREAMING("逐次", "逐次ストリーミング（生成しながら再生）"),
    BATCH("一括", "一括再生（生成完了後に再生）"),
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
    val resourceProfile: RunResourceProfile? = null,
    val sampleRate: Int = TtsProtocolConstants.DEFAULT_SAMPLE_RATE,
    val recordedPcm: ByteArray? = null,
    val wavFilePath: String? = null,
    val waveformPeaks: List<Float> = emptyList(),
    val isFavorite: Boolean = false,
    val qualityRating: QualityRating = QualityRating.NONE,
    val memo: String = "",
    val createdAtMs: Long = System.currentTimeMillis(),
) {
    val hasAudio: Boolean
        get() = (recordedPcm != null && recordedPcm.isNotEmpty()) ||
            (wavFilePath != null && java.io.File(wavFilePath).exists())
}

data class LoopbackTesterUiState(
    val wsUrl: String = LoopbackTtsTester.defaultLoopbackUrl(TtsProtocolConstants.DEFAULT_PORT),
    val deliveryMode: PlaybackDeliveryMode = PlaybackDeliveryMode.STREAMING,
    val isBusy: Boolean = false,
    val playingRunId: Long? = null,
    val playerState: ReplayPlayerState = ReplayPlayerState(),
    val connectedEngine: String? = null,
    val statusMessage: String = "待機中",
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
    private val replayOutputFactory: () -> ReplayAudioOutput = { AndroidReplayAudioOutput() },
    private val historyStore: AudioHistoryStore? = null,
    private val maxHistory: Int = MAX_HISTORY_SIZE,
    private val resourceCaptureFactory: ((uttId: String) -> RunResourceCaptureSession)? = null,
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
        chunkerConfig = ChunkerConfig(
            firstClauseMinChars = 18,
            firstClauseMaxChars = 48,
            subsequentSoftLimitChars = 56,
            hardLimitChars = 120,
            minTerminatorChars = 18,
        ),
        scope = scope,
    )

    private val recordedPlayer: RecordedAudioPlayer = RecordedAudioPlayer(
        scope = scope,
        outputFactory = replayOutputFactory,
    )

    private val _state = MutableStateFlow(LoopbackTesterUiState())
    val state: StateFlow<LoopbackTesterUiState> = _state.asStateFlow()

    @Volatile
    private var connectedUrl: String? = null

    @Volatile
    private var activeJob: Job? = null

    @Volatile
    private var activeQueueIds: List<Long> = emptyList()

    init {
        if (historyStore != null) {
            val (nextId, persisted) = historyStore.loadAll()
            runCounter.set((nextId - 1L).coerceAtLeast(0L))
            _state.value = _state.value.copy(
                history = persisted,
                latestRun = persisted.firstOrNull(),
            )
        }
        scope.launch(Dispatchers.Unconfined) {
            recordedPlayer.state.collect { pState ->
                _state.value = _state.value.copy(
                    playerState = pState,
                    playingRunId = if (pState.isPlaying) pState.activeRunId else null,
                )
            }
        }
    }

    fun generateAndPlayAsync(
        wsUrl: String,
        text: String,
        language: String = "ja",
        modeHint: String = "",
        deliveryMode: PlaybackDeliveryMode = PlaybackDeliveryMode.STREAMING,
        voiceId: String = "default",
        styleInstruct: String? = null,
    ): Job {
        recordedPlayer.stop()
        activeJob?.cancel()
        val job = scope.launch {
            generateAndPlay(
                wsUrl = wsUrl,
                text = text,
                language = language,
                modeHint = modeHint,
                deliveryMode = deliveryMode,
                voiceId = voiceId,
                styleInstruct = styleInstruct,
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
        voiceId: String = "default",
        styleInstruct: String? = null,
    ): TtsTestRunRecord {
        val trimmedUrl = wsUrl.trim()
        val trimmedText = text.trim()
        require(trimmedUrl.isNotEmpty()) { "WebSocket URL must not be empty" }
        require(trimmedText.isNotEmpty()) { "Test text must not be empty" }

        recordedPlayer.stop()
        cancelledFlag.set(false)
        timingSink.interrupt()
        timingSink.resetTiming(deliveryMode)
        playbackStartNs.set(-1L)

        _state.value = _state.value.copy(
            wsUrl = trimmedUrl,
            deliveryMode = deliveryMode,
            isBusy = true,
            statusMessage = "接続中: $trimmedUrl (${deliveryMode.shortLabel})...",
        )

        var engineLabel = "unknown"
        var activeEngineId: String? = null
        var t0Ns = System.nanoTime()
        var metricsCollector: Job? = null
        var resourceCapture: RunResourceCaptureSession? = null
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
            activeEngineId = hello.activeEngine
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
                statusMessage = "音声生成中 [${deliveryMode.shortLabel}] ($engineLabel)...",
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

            resourceCapture = runCatching { resourceCaptureFactory?.invoke(uttId) }.getOrNull()
            t0Ns = System.nanoTime()
            client.speakText(
                text = trimmedText,
                uttId = uttId,
                language = language,
                voiceId = voiceId,
                styleInstruct = styleInstruct,
            )
            val capturedResource = resourceCapture?.finish(engineIdOverride = activeEngineId)
            resourceCapture = null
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
            val pcm = timingSink.snapshotRecordedPcm()
            val peaks = pcm?.let { WavCodec.extractWaveformPeaks(it) } ?: emptyList()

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
                resourceProfile = capturedResource,
                sampleRate = timingSink.currentSampleRate(),
                recordedPcm = pcm,
                waveformPeaks = peaks,
            )
            recordResult(
                record = record,
                status = if (wasCancelled) "キャンセル済み" else "完了 [${deliveryMode.shortLabel}] (再生開始 ${playStart ?: "-"}ms / 生成完了 ${genCompleteMs}ms)",
            )
        } catch (t: Throwable) {
            val capturedResource = resourceCapture?.finish(engineIdOverride = activeEngineId)
            resourceCapture = null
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
            val pcm = timingSink.snapshotRecordedPcm()
            val peaks = pcm?.let { WavCodec.extractWaveformPeaks(it) } ?: emptyList()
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
                resourceProfile = capturedResource,
                sampleRate = timingSink.currentSampleRate(),
                recordedPcm = pcm,
                waveformPeaks = peaks,
            )
            recordResult(
                record = record,
                status = if (wasCancelled) "キャンセル済み" else "エラー: ${record.error}",
            )
        } finally {
            runCatching { resourceCapture?.finish(engineIdOverride = activeEngineId) }
            metricsCollector?.cancel()
        }
    }

    fun playRun(
        runId: Long,
        startFraction: Float = 0f,
        queueIds: List<Long> = emptyList(),
    ): Job? {
        val record = _state.value.history.firstOrNull { it.runId == runId } ?: return null
        val loaded = loadPcm(record) ?: return null
        if (queueIds.isNotEmpty()) {
            activeQueueIds = queueIds
        } else if (activeQueueIds.isEmpty() || !activeQueueIds.contains(runId)) {
            activeQueueIds = _state.value.history.filter { it.hasAudio }.map { it.runId }
        }
        val (pcm, sampleRate) = loaded
        return recordedPlayer.play(
            runId = runId,
            pcm = pcm,
            sampleRate = sampleRate,
            startFraction = startFraction,
            onCompleted = { finishedId ->
                if (recordedPlayer.state.value.continuousPlay) {
                    playAdjacentFrom(finishedId, delta = 1)
                }
            },
        )
    }

    fun replayRunAsync(runId: Long): Job? = playRun(runId)

    suspend fun replayRun(runId: Long): Boolean {
        val job = playRun(runId) ?: return false
        job.join()
        return true
    }

    fun togglePlayPause() {
        val activeId = recordedPlayer.state.value.activeRunId
        if (activeId == null) {
            val firstPlayable = _state.value.history.firstOrNull { it.hasAudio } ?: return
            playRun(firstPlayable.runId)
        } else {
            recordedPlayer.togglePlayPause()
        }
    }

    fun seekTo(fraction: Float) {
        recordedPlayer.seekTo(fraction)
    }

    fun setPlaybackSpeed(speed: Float) {
        recordedPlayer.setSpeed(speed)
    }

    fun setContinuousPlay(enabled: Boolean) {
        recordedPlayer.setContinuousPlay(enabled)
    }

    fun playNext(): Job? {
        val currentId = recordedPlayer.state.value.activeRunId ?: return null
        return playAdjacentFrom(currentId, delta = 1)
    }

    fun playPrevious(): Job? {
        val currentId = recordedPlayer.state.value.activeRunId ?: return null
        return playAdjacentFrom(currentId, delta = -1)
    }

    private fun playAdjacentFrom(currentId: Long, delta: Int): Job? {
        val queue = activeQueueIds.ifEmpty {
            _state.value.history.filter { it.hasAudio }.map { it.runId }
        }
        val idx = queue.indexOf(currentId)
        if (idx < 0) return null
        val nextIdx = idx + delta
        if (nextIdx !in queue.indices) return null
        return playRun(queue[nextIdx], startFraction = 0f, queueIds = queue)
    }

    fun stopReplayAsync() {
        recordedPlayer.stop()
    }

    fun toggleFavorite(runId: Long) {
        val current = _state.value.history.firstOrNull { it.runId == runId } ?: return
        val nextFav = !current.isFavorite
        historyStore?.updateAnnotations(runId, isFavorite = nextFav)
        updateHistoryItem(runId) { it.copy(isFavorite = nextFav) }
    }

    fun setQualityRating(runId: Long, rating: QualityRating) {
        val current = _state.value.history.firstOrNull { it.runId == runId } ?: return
        val next = if (current.qualityRating == rating) QualityRating.NONE else rating
        historyStore?.updateAnnotations(runId, qualityRating = next)
        updateHistoryItem(runId) { it.copy(qualityRating = next) }
    }

    fun updateMemo(runId: Long, memo: String) {
        val trimmed = memo.trim()
        historyStore?.updateAnnotations(runId, memo = trimmed)
        updateHistoryItem(runId) { it.copy(memo = trimmed) }
    }

    fun deleteRun(runId: Long) {
        if (recordedPlayer.state.value.activeRunId == runId) {
            recordedPlayer.stop()
        }
        historyStore?.deleteRun(runId)
        val remaining = _state.value.history.filterNot { it.runId == runId }
        _state.value = _state.value.copy(
            history = remaining,
            latestRun = remaining.firstOrNull(),
        )
    }

    fun ensureWavFile(runId: Long, fallbackDir: java.io.File): java.io.File? {
        val rec = _state.value.history.firstOrNull { it.runId == runId } ?: return null
        historyStore?.ensureWavFile(rec)?.let { return it }
        rec.wavFilePath?.let { java.io.File(it) }?.takeIf { it.exists() }?.let { return it }
        val pcm = rec.recordedPcm?.takeIf { it.isNotEmpty() } ?: return null
        if (!fallbackDir.exists()) fallbackDir.mkdirs()
        val out = java.io.File(fallbackDir, "clip_${rec.runId}.wav")
        out.writeBytes(WavCodec.encodePcm16MonoToWav(pcm, rec.sampleRate))
        return out
    }

    fun cancelPlaybackAsync() {
        cancelledFlag.set(true)
        recordedPlayer.stop()
        scope.launch {
            runCatching { client.cancelCurrentSpeech("ui_barge_in") }
            timingSink.interrupt()
            _state.value = _state.value.copy(
                isBusy = false,
                statusMessage = "キャンセル済み",
            )
        }
    }

    fun clearHistory(keepFavorites: Boolean = false) {
        recordedPlayer.stop()
        historyStore?.clearAll(keepFavorites = keepFavorites)
        val remaining = if (keepFavorites) _state.value.history.filter { it.isFavorite } else emptyList()
        _state.value = _state.value.copy(
            latestRun = remaining.firstOrNull(),
            history = remaining,
        )
    }

    fun release() {
        recordedPlayer.stop()
        activeJob?.cancel()
        runCatching { client.close() }
        scope.cancel()
    }

    private fun loadPcm(record: TtsTestRunRecord): Pair<ByteArray, Int>? {
        val inMem = record.recordedPcm
        if (inMem != null && inMem.isNotEmpty()) return inMem to record.sampleRate
        historyStore?.loadPcmForRun(record)?.let { return it }
        val path = record.wavFilePath ?: return null
        val file = java.io.File(path)
        if (!file.exists()) return null
        return runCatching { WavCodec.decodeWavToPcm16Mono(file.readBytes()) }.getOrNull()
    }

    private fun updateHistoryItem(runId: Long, transform: (TtsTestRunRecord) -> TtsTestRunRecord) {
        val updated = _state.value.history.map { if (it.runId == runId) transform(it) else it }
        val latest = _state.value.latestRun?.let { if (it.runId == runId) transform(it) else it }
        _state.value = _state.value.copy(
            history = updated,
            latestRun = latest,
        )
    }

    private fun recordResult(record: TtsTestRunRecord, status: String): TtsTestRunRecord {
        val saved = historyStore?.saveNewRun(record) ?: record
        val merged = (listOf(saved) + _state.value.history.filterNot { it.runId == saved.runId }).toMutableList()
        while (merged.size > maxHistory) {
            val victimIdx = merged.indexOfLast { !it.isFavorite }
            if (victimIdx < 0) break
            merged.removeAt(victimIdx)
        }
        _state.value = _state.value.copy(
            isBusy = false,
            statusMessage = status,
            latestRun = saved,
            history = merged,
        )
        return saved
    }

    companion object {
        const val MAX_HISTORY_SIZE = AudioHistoryStore.DEFAULT_MAX_PERSISTED_ITEMS

        fun defaultLoopbackUrl(port: Int): String =
            "ws://127.0.0.1:$port${TtsProtocolConstants.WS_STREAM_PATH}"

        val PRESET_UTTERANCES: List<TtsPresetUtterance> = listOf(
            TtsPresetUtterance(
                label = "短文",
                text = "あ、わかりました。確認しますね。",
            ),
            TtsPresetUtterance(
                label = "難読漢字",
                text = "今日は一月一日、一日の始まりです。昨日は大晦日、明日は二日、さらに四日や八日、十日、二十日と予定が続きます。" +
                    "二十歳のころ、辛い修行を終えたあとで辛い麻婆豆腐を食べに、日本橋から御徒町や日暮里、東雲を通って神楽坂の老舗へ行って、" +
                    "三行の案内文を確認してから儀式を行ったのを思い出します。" +
                    "普段は人気の名店なのに、その朝は人気がなく、お腹が空いたころにようやく戸が開いて、新しい道が開けた気がしました。" +
                    "丘の上の風車の下で子どもが風車を回す横を通り、築地の市場で選んだ生物は世界の市場でも評判で、生物の講義のあとに生ビールと生蕎麦で味わいました。" +
                    "秋刀魚や河豚、鮪、烏賊、蛸、海老、帆立、海月、心太に加え、小豆や無花果、林檎、葡萄、檸檬と熱い珈琲まで並び、流石に圧巻でした。" +
                    "午後一時の電車は一時ひどく混み合い、大人になっても大人しい性格で舞台の下手から上手へ歩く所作は上手でも歌は下手なあの方と、" +
                    "東の方の角を曲がった鹿の角の建物の前で少しの間だけ間が悪くなりました。" +
                    "仮名で綴った手紙には仮名の差出人が記され、建立から幾星霜を経て願望が成就した寺の境内では、" +
                    "梅雨の五月雨や時雨に濡れた紫陽花、向日葵、蒲公英、百日紅、彼岸花が咲き、銀杏の並木で銀杏を拾いながら、紅葉の紅葉が微風に戦ぎ、陽炎の向こうで微睡むうちに欠伸が出ました。" +
                    "我孫子や太宰府、大阪の放出・枚方・十三、北海道の長万部や倶知安まで一人・二人・三人・四人と旅を重ね、一匹・三匹・六匹の子猫や一本・三本・六本の傘を数えました。" +
                    "生憎の雪崩や吹雪で計画に齟齬や瑕疵が生じ、稟議や出納、為替の手続きが重複して煩雑になり、一時は月極の契約や代替案の貼付を躊躇いましたが、" +
                    "声色を変えずに軋轢を払拭し、杜撰な進捗を慮って労い合いながら早急に相殺して一段落つきました。" +
                    "凡そ強ち所詮と諦めず、就中いわゆる脆弱な箇所を網羅して白羽の矢が立つほど邁進すれば、どんな難題も捗るはずです。",
            ),
            TtsPresetUtterance(
                label = "英日混在",
                text = "Galaxy S26 Ultra の USB-C で WebSocket 経由の 48kHz Raw PCM をストリーミングしています。",
            ),
            TtsPresetUtterance(
                label = "長文",
                text = "今の構成だと、カメラとマイクの処理を端末エーに任せて、音声合成だけを端末ビーに逃がす形になります。なので、展示会みたいに電波が混んでいる場所でも途切れにくいんですよ。",
                language = "ja",
            ),
            TtsPresetUtterance(
                label = "英語",
                text = "Hello! I am testing the local multilingual speech synthesis server on this device. Everything is running completely offline.",
                language = "en",
            ),
            TtsPresetUtterance(
                label = "スペイン語",
                text = "¡Hola! Estoy probando el servidor local de síntesis de voz en español. Todo funciona completamente sin conexión.",
                language = "es",
            ),
        )
    }
}
