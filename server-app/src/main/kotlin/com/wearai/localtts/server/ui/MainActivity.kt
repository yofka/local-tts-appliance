package com.wearai.localtts.server.ui

import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.lifecycleScope
import com.wearai.localtts.server.client.AudioHistoryStore
import com.wearai.localtts.server.client.LoopbackTtsTester
import com.wearai.localtts.server.client.PlaybackDeliveryMode
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.service.ThermalMemoryWatchdog
import com.wearai.localtts.server.service.TtsForegroundService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : ComponentActivity() {

    private lateinit var watchdog: ThermalMemoryWatchdog
    private lateinit var loopbackTester: LoopbackTtsTester
    private var selfTestLog by mutableStateOf("")
    private var exportNotice by mutableStateOf("")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        watchdog = ThermalMemoryWatchdog(this)
        val historyStore = AudioHistoryStore(File(filesDir, "tts_history"))
        loopbackTester = LoopbackTtsTester(historyStore = historyStore)

        setContent {
            MaterialTheme {
                val state by TtsForegroundService.state.collectAsState()
                val testerState by loopbackTester.state.collectAsState()
                ServerDashboardScreen(
                    state = state,
                    testerState = testerState,
                    batteryOptIgnored = watchdog.isIgnoringBatteryOptimizations(),
                    onStartServer = { engineId, backend, irodoriVariant, preferDistilled, streamingDecode, vcEnabled, vcPreserveF0 ->
                        val intent = Intent(this, TtsForegroundService::class.java).apply {
                            action = TtsForegroundService.ACTION_START
                            putExtra(TtsForegroundService.EXTRA_ENGINE_ID, engineId)
                            putExtra(TtsForegroundService.EXTRA_BACKEND, backend.name)
                            putExtra(TtsForegroundService.EXTRA_IRODORI_VARIANT, irodoriVariant)
                            putExtra(TtsForegroundService.EXTRA_PREFER_DISTILLED_DECODER, preferDistilled)
                            putExtra(TtsForegroundService.EXTRA_STREAMING_DECODE, streamingDecode)
                            putExtra(TtsForegroundService.EXTRA_VC_ENABLED, vcEnabled)
                            putExtra(TtsForegroundService.EXTRA_VC_PRESERVE_F0, vcPreserveF0)
                        }
                        startForegroundService(intent)
                    },
                    onStopServer = {
                        val intent = Intent(this, TtsForegroundService::class.java).apply {
                            action = TtsForegroundService.ACTION_STOP
                        }
                        startService(intent)
                    },
                    onRunLoopbackTest = { wsUrl, text, deliveryMode ->
                        val modeHint = buildString {
                            append(state.activeBackend.name)
                            if (state.activeEngineId == "irodori-tts-onnx") {
                                append("/")
                                append(state.irodoriVariantId)
                                if (state.preferDistilledDecoder) append("/24k")
                            } else if (state.activeEngineId == "google-tts-vc") {
                                append(if (state.vcFilterEnabled) "/VC" else "/RAW")
                            }
                        }
                        loopbackTester.generateAndPlayAsync(
                            wsUrl = wsUrl,
                            text = text,
                            language = "ja",
                            modeHint = modeHint,
                            deliveryMode = deliveryMode,
                        )
                    },
                    onCancelLoopbackTest = { loopbackTester.cancelPlaybackAsync() },
                    onClearLoopbackHistory = { keepFavorites -> loopbackTester.clearHistory(keepFavorites) },
                    onReplayRun = { runId -> loopbackTester.replayRunAsync(runId) },
                    onPlayRun = { runId, startFraction, queueIds ->
                        loopbackTester.playRun(runId, startFraction, queueIds)
                    },
                    onTogglePlayPause = { loopbackTester.togglePlayPause() },
                    onSeekTo = { frac -> loopbackTester.seekTo(frac) },
                    onSetSpeed = { spd -> loopbackTester.setPlaybackSpeed(spd) },
                    onSetContinuousPlay = { enabled -> loopbackTester.setContinuousPlay(enabled) },
                    onPlayNext = { loopbackTester.playNext() },
                    onPlayPrevious = { loopbackTester.playPrevious() },
                    onStopReplay = { loopbackTester.stopReplayAsync() },
                    onToggleFavorite = { runId -> loopbackTester.toggleFavorite(runId) },
                    onSetQualityRating = { runId, rating -> loopbackTester.setQualityRating(runId, rating) },
                    onUpdateMemo = { runId, memo -> loopbackTester.updateMemo(runId, memo) },
                    onDeleteRun = { runId -> loopbackTester.deleteRun(runId) },
                    onShareWav = { runId ->
                        val rec = testerState.history.firstOrNull { it.runId == runId }
                        val wavFile = loopbackTester.ensureWavFile(runId, File(cacheDir, "tts_export"))
                        if (rec != null && wavFile != null) {
                            WavExportHelper.shareWav(this, rec, wavFile)
                                .onFailure { exportNotice = "共有エラー: ${it.message}" }
                        } else {
                            exportNotice = "共有できる WAV が見つかりませんでした"
                        }
                    },
                    onSaveWav = { runId ->
                        val rec = testerState.history.firstOrNull { it.runId == runId }
                        val wavFile = loopbackTester.ensureWavFile(runId, File(cacheDir, "tts_export"))
                        if (rec != null && wavFile != null) {
                            WavExportHelper.saveWavToDownloads(this, rec, wavFile)
                                .onSuccess { savedPath -> exportNotice = "保存完了: $savedPath" }
                                .onFailure { exportNotice = "保存エラー: ${it.message}" }
                        } else {
                            exportNotice = "保存できる WAV が見つかりませんでした"
                        }
                    },
                    exportNotice = exportNotice,
                    onRequestBatteryExemption = {
                        val intent = Intent(
                            Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                            Uri.parse("package:$packageName"),
                        )
                        startActivity(intent)
                    },
                    onRunLocalSelfTest = { runLocalPlaybackSelfTest() },
                    selfTestLog = selfTestLog,
                )
            }
        }
    }

    override fun onDestroy() {
        if (::loopbackTester.isInitialized) {
            loopbackTester.release()
        }
        super.onDestroy()
    }

    private fun runLocalPlaybackSelfTest() {
        lifecycleScope.launch(Dispatchers.IO) {
            val liveEngine = TtsForegroundService.currentLiveEngine()?.takeIf { it.isReady }
            val ownsEngine = liveEngine == null
            val engine = liveEngine ?: MockPcmTtsEngine().also {
                it.initialize(null, EngineRuntimeConfig())
            }
            selfTestLog = "Synthesizing local self-test via ${engine.id}..."

            var track: AudioTrack? = null
            var activeSr = -1
            var chunks = 0
            var totalBytes = 0
            val t0 = System.nanoTime()
            var ttfa = -1L

            try {
                engine.synthesizeStream(
                    EngineSynthesisRequest(
                        uttId = "self-test-${System.currentTimeMillis()}",
                        segIndex = 0,
                        text = "今日は一月一日です。Galaxy S26 Ultra のローカル音声合成をテストしています。",
                        language = "ja",
                    ),
                    AtomicBoolean(false),
                ).collect { chunk ->
                    if (chunk.pcmBytes.isEmpty()) return@collect
                    if (ttfa < 0L) ttfa = (System.nanoTime() - t0) / 1_000_000L
                    if (track == null || activeSr != chunk.sampleRate) {
                        runCatching { track?.stop(); track?.release() }
                        activeSr = chunk.sampleRate
                        val minBuf = AudioTrack.getMinBufferSize(
                            activeSr,
                            AudioFormat.CHANNEL_OUT_MONO,
                            AudioFormat.ENCODING_PCM_16BIT,
                        ).coerceAtLeast(activeSr / 5)
                        track = AudioTrack.Builder()
                            .setAudioAttributes(
                                AudioAttributes.Builder()
                                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
                                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                                    .build(),
                            )
                            .setAudioFormat(
                                AudioFormat.Builder()
                                    .setSampleRate(activeSr)
                                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                                    .build(),
                            )
                            .setBufferSizeInBytes(minBuf * 2)
                            .setTransferMode(AudioTrack.MODE_STREAM)
                            .build()
                            .also { it.play() }
                    }
                    track?.write(chunk.pcmBytes, 0, chunk.pcmBytes.size)
                    totalBytes += chunk.pcmBytes.size
                    chunks++
                }
                val totalMs = (System.nanoTime() - t0) / 1_000_000L
                selfTestLog = "Self-test OK [${engine.id}]: TTFA=${ttfa}ms, total=${totalMs}ms, chunks=$chunks (${activeSr}Hz, ${totalBytes}B)"
            } catch (t: Throwable) {
                selfTestLog = "Self-test error [${engine.id}]: ${t.message}"
            } finally {
                runCatching { track?.stop() }
                runCatching { track?.release() }
                if (ownsEngine) {
                    runCatching { engine.release() }
                }
            }
        }
    }
}
