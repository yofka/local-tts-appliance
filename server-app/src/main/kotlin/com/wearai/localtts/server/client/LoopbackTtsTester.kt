package com.wearai.localtts.server.client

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

data class TtsPresetUtterance(
    val label: String,
    val text: String,
    val language: String = "ja",
)

data class TtsTestRunRecord(
    val runId: Long,
    val wsUrl: String,
    val engineLabel: String,
    val text: String,
    val playbackStartMs: Long?,
    val generationCompleteMs: Long,
    val firstAudioRxMs: Long?,
    val totalAudioMs: Long,
    val rtf: Double,
    val cancelled: Boolean = false,
    val error: String? = null,
)

data class LoopbackTesterUiState(
    val wsUrl: String = LoopbackTtsTester.defaultLoopbackUrl(TtsProtocolConstants.DEFAULT_PORT),
    val isBusy: Boolean = false,
    val connectedEngine: String? = null,
    val statusMessage: String = "Idle",
    val latestRun: TtsTestRunRecord? = null,
    val history: List<TtsTestRunRecord> = emptyList(),
)

/**
 * Wraps a [PcmAudioSink] to timestamp the first received PCM frame (`firstAudioRxNs`)
 * and total received PCM duration while delegating actual playback.
 */
class TimingPcmAudioSink(
    private val delegate: PcmAudioSink,
) : PcmAudioSink {
    @Volatile
    private var sampleRate: Int = TtsProtocolConstants.DEFAULT_SAMPLE_RATE

    private val firstAudioRxNs = AtomicLong(-1L)
    private val totalPcmBytes = AtomicLong(0L)

    fun resetTiming() {
        firstAudioRxNs.set(-1L)
        totalPcmBytes.set(0L)
    }

    fun firstAudioRxTimeNs(): Long = firstAudioRxNs.get()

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
            firstAudioRxNs.compareAndSet(-1L, System.nanoTime())
            totalPcmBytes.addAndGet(pcmBytes.size.toLong())
        }
        delegate.writePcm(pcmBytes)
    }

    override fun onStreamComplete() {
        delegate.onStreamComplete()
    }

    override fun interrupt() {
        delegate.interrupt()
    }

    override fun release() {
        delegate.release()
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
    audioSinkFactory: (onPlaybackStarted: () -> Unit) -> PcmAudioSink = { onStart ->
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

    fun generateAndPlayAsync(
        wsUrl: String,
        text: String,
        language: String = "ja",
        modeHint: String = "",
    ): Job {
        activeJob?.cancel()
        val job = scope.launch {
            generateAndPlay(wsUrl = wsUrl, text = text, language = language, modeHint = modeHint)
        }
        activeJob = job
        return job
    }

    suspend fun generateAndPlay(
        wsUrl: String,
        text: String,
        language: String = "ja",
        modeHint: String = "",
    ): TtsTestRunRecord {
        val trimmedUrl = wsUrl.trim()
        val trimmedText = text.trim()
        require(trimmedUrl.isNotEmpty()) { "WebSocket URL must not be empty" }
        require(trimmedText.isNotEmpty()) { "Test text must not be empty" }

        cancelledFlag.set(false)
        timingSink.interrupt()
        timingSink.resetTiming()
        playbackStartNs.set(-1L)

        _state.value = _state.value.copy(
            wsUrl = trimmedUrl,
            isBusy = true,
            statusMessage = "Connecting to $trimmedUrl...",
        )

        var engineLabel = "unknown"
        var t0Ns = System.nanoTime()
        var metricsCollector: Job? = null
        var serverTotalAudioMs = 0L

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
                statusMessage = "Synthesizing via $engineLabel...",
            )

            val uttId = "loopback-${UUID.randomUUID()}"
            metricsCollector = scope.launch {
                client.segmentMetrics.collect { seg ->
                    if (seg.uttId == uttId) {
                        serverTotalAudioMs += seg.serverMetrics.totalAudioMs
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
            val audioMs = maxOf(serverTotalAudioMs, timingSink.receivedAudioMs())
            val rtf = if (audioMs > 0L) genCompleteMs.toDouble() / audioMs.toDouble() else 0.0
            val wasCancelled = cancelledFlag.get()

            val record = TtsTestRunRecord(
                runId = runCounter.incrementAndGet(),
                wsUrl = trimmedUrl,
                engineLabel = engineLabel,
                text = trimmedText,
                playbackStartMs = playStart,
                generationCompleteMs = genCompleteMs,
                firstAudioRxMs = firstRx,
                totalAudioMs = audioMs,
                rtf = rtf,
                cancelled = wasCancelled,
            )
            recordResult(
                record = record,
                status = if (wasCancelled) "Cancelled" else "Done (再生開始 ${playStart ?: "-"}ms / 生成完了 ${genCompleteMs}ms)",
            )
            record
        } catch (t: Throwable) {
            val elapsedMs = ((System.nanoTime() - t0Ns) / 1_000_000L).coerceAtLeast(0L)
            val wasCancelled = cancelledFlag.get()
            val record = TtsTestRunRecord(
                runId = runCounter.incrementAndGet(),
                wsUrl = trimmedUrl,
                engineLabel = engineLabel,
                text = trimmedText,
                playbackStartMs = playbackStartNs.get().takeIf { it >= 0L }?.let { ((it - t0Ns) / 1_000_000L).coerceAtLeast(0L) },
                generationCompleteMs = elapsedMs,
                firstAudioRxMs = timingSink.firstAudioRxTimeNs().takeIf { it >= 0L }?.let { ((it - t0Ns) / 1_000_000L).coerceAtLeast(0L) },
                totalAudioMs = timingSink.receivedAudioMs(),
                rtf = 0.0,
                cancelled = wasCancelled,
                error = if (wasCancelled) null else (t.message ?: t::class.simpleName),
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

    fun cancelPlaybackAsync() {
        cancelledFlag.set(true)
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
        _state.value = _state.value.copy(
            latestRun = null,
            history = emptyList(),
        )
    }

    fun release() {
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
