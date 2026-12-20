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
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.service.ThermalMemoryWatchdog
import com.wearai.localtts.server.service.TtsForegroundService
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : ComponentActivity() {

    private lateinit var watchdog: ThermalMemoryWatchdog
    private lateinit var loopbackTester: LoopbackTtsTester
    private lateinit var modelStorageManager: ModelStorageManager
    private var selfTestLog by mutableStateOf("")
    private var exportNotice by mutableStateOf("")
    private var modelCopyNotice by mutableStateOf("")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        watchdog = ThermalMemoryWatchdog(this)
        val historyStore = AudioHistoryStore(File(filesDir, "tts_history"))
        loopbackTester = LoopbackTtsTester(historyStore = historyStore)
        val modelsRoot = getExternalFilesDir(null)?.let { File(it, "models") } ?: File(filesDir, "models")
        modelsRoot.mkdirs()
        val prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        modelStorageManager = ModelStorageManager(
            modelsRootDir = modelsRoot,
            loadPersistedHfToken = { prefs.getString(KEY_HF_TOKEN, "").orEmpty() },
            persistHfToken = { token ->
                prefs.edit().apply {
                    if (token.isEmpty()) remove(KEY_HF_TOKEN) else putString(KEY_HF_TOKEN, token)
                }.apply()
            },
        )

        setContent {
            MaterialTheme {
                val state by TtsForegroundService.state.collectAsState()
                val testerState by loopbackTester.state.collectAsState()
                val modelManagerState by modelStorageManager.state.collectAsState()
                ServerDashboardScreen(
                    state = state,
                    testerState = testerState,
                    modelManagerState = modelManagerState,
                    batteryOptIgnored = watchdog.isIgnoringBatteryOptimizations(),
                    onStartServer = { launchParams ->
                        if (TtsForegroundService.tryBeginStarting(launchParams.engineId, launchParams.backend)) {
                            val intent = Intent(this, TtsForegroundService::class.java).apply {
                                action = TtsForegroundService.ACTION_START
                                putExtra(
                                    TtsForegroundService.EXTRA_LAUNCH_PARAMS_JSON,
                                    TtsForegroundService.encodeLaunchParams(launchParams),
                                )
                            }
                            runCatching { startForegroundService(intent) }
                                .onFailure { err ->
                                    TtsForegroundService.clearPendingOnLaunchError("エラー: サーバー起動失敗 (${err.message})")
                                }
                        }
                    },
                    onStopServer = {
                        if (TtsForegroundService.tryBeginStopping()) {
                            val intent = Intent(this, TtsForegroundService::class.java).apply {
                                action = TtsForegroundService.ACTION_STOP
                            }
                            runCatching { startService(intent) }
                                .onFailure { err ->
                                    TtsForegroundService.clearPendingOnLaunchError("エラー: サーバー停止失敗 (${err.message})")
                                }
                        }
                    },
                    onRunLoopbackTest = { wsUrl, text, deliveryMode ->
                        loopbackTester.generateAndPlayAsync(
                            wsUrl = wsUrl,
                            text = text,
                            language = "ja",
                            modeHint = state.launchParams.compactTag(),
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
                    onRefreshModels = { modelStorageManager.refreshAll() },
                    onStartModelDownload = { engineId, sourceUrl, hfToken ->
                        modelStorageManager.startDownload(engineId, sourceUrl, hfToken)
                    },
                    onCancelModelDownload = { engineId ->
                        modelStorageManager.cancelDownload(engineId)
                    },
                    onDeleteModelFile = { engineId, relPath ->
                        modelStorageManager.deleteFile(engineId, relPath)
                    },
                    onDeleteAllModelFiles = { engineId ->
                        modelStorageManager.deleteAllModelFiles(engineId)
                    },
                    onCopyModelPath = { path ->
                        val cm = getSystemService(android.content.ClipboardManager::class.java)
                        cm?.setPrimaryClip(android.content.ClipData.newPlainText("Model Path", path))
                        modelCopyNotice = "パスをコピーしました: $path"
                    },
                    onUpdateHfToken = { token ->
                        modelStorageManager.updateHfToken(token)
                    },
                    onVerifyHfToken = { token ->
                        modelStorageManager.verifyHfToken(hfToken = token)
                    },
                    onOpenExternalUrl = { url ->
                        runCatching {
                            startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
                        }.onFailure {
                            modelCopyNotice = "ブラウザを開けませんでした: ${it.message}"
                        }
                    },
                    modelCopyNotice = modelCopyNotice,
                    onRequestBatteryExemption = {
                        val intent = Intent(
                            Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                            Uri.parse("package:$packageName"),
                        )
                        startActivity(intent)
                    },
                    onRunLocalSelfTest = { runLocalPlaybackSelfTest() },
                    onCopyDiagnosticLogs = { copyDiagnosticLogsToClipboard() },
                    selfTestLog = selfTestLog,
                )
            }
        }
    }

    private fun copyDiagnosticLogsToClipboard() {
        lifecycleScope.launch(Dispatchers.IO) {
            val result = runCatching {
                val pid = android.os.Process.myPid()
                val proc = ProcessBuilder("logcat", "-d", "-t", "250", "--pid=$pid")
                    .redirectErrorStream(true)
                    .start()
                val text = proc.inputStream.bufferedReader().use { it.readText() }
                proc.waitFor()
                val header = buildString {
                    appendLine("=== Local TTS Diagnostics ===")
                    appendLine("Status: ${TtsForegroundService.state.value.statusMessage}")
                    appendLine("ActiveEngine: ${TtsForegroundService.state.value.activeEngineId}")
                    appendLine("ExternalModelsDir: ${getExternalFilesDir(null)?.let { File(it, "models").absolutePath }}")
                    appendLine("=============================")
                }
                header + text
            }
            val payload = result.getOrElse { "ログ取得エラー: ${it.message}" }
            runOnUiThread {
                val cm = getSystemService(android.content.ClipboardManager::class.java)
                cm?.setPrimaryClip(android.content.ClipData.newPlainText("LocalTTS Logcat", payload))
                selfTestLog = "診断ログ (${payload.lines().size}行) をクリップボードにコピーしました。チャットへそのまま貼り付けできます。"
            }
        }
    }

    override fun onDestroy() {
        if (::modelStorageManager.isInitialized) {
            modelStorageManager.release()
        }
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
            selfTestLog = "ローカル音声セルフテスト生成中 (${engine.id})..."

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
                selfTestLog = "セルフテスト完了 [${engine.id}]: 初回遅延=${ttfa}ms / 合計=${totalMs}ms / チャンク=${chunks} (${activeSr}Hz, ${totalBytes}B)"
            } catch (t: Throwable) {
                selfTestLog = "セルフテストエラー [${engine.id}]: ${t.message}"
            } finally {
                runCatching { track?.stop() }
                runCatching { track?.release() }
                if (ownsEngine) {
                    runCatching { engine.release() }
                }
            }
        }
    }

    companion object {
        private const val PREFS_NAME = "local_tts_server_prefs"
        private const val KEY_HF_TOKEN = "hf_access_token"
    }
}
