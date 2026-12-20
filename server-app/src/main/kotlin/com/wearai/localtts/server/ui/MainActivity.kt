package com.wearai.localtts.server.ui

import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.lifecycleScope
import com.wearai.localtts.server.client.AudioHistoryStore
import com.wearai.localtts.server.client.LoopbackTtsTester
import com.wearai.localtts.server.client.PlaybackDeliveryMode
import com.wearai.localtts.server.engine.AndroidSystemTtsSource
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.service.ThermalMemoryWatchdog
import com.wearai.localtts.server.service.TtsForegroundService
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceCatalogManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : ComponentActivity() {

    private lateinit var watchdog: ThermalMemoryWatchdog
    private lateinit var loopbackTester: LoopbackTtsTester
    private lateinit var modelStorageManager: ModelStorageManager
    private lateinit var voiceCatalogManager: VoiceCatalogManager
    private var selfTestLog by mutableStateOf("")
    private var exportNotice by mutableStateOf("")
    private var modelCopyNotice by mutableStateOf("")

    private val importWavLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri != null) {
            importReferenceWavFromUri(uri)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        watchdog = ThermalMemoryWatchdog(this)
        val historyStore = AudioHistoryStore(File(filesDir, "tts_history"))
        loopbackTester = LoopbackTtsTester(historyStore = historyStore)
        val internalModelsRoot = File(filesDir, "models").apply { mkdirs() }
        val externalModelsRoot = getExternalFilesDir(null)?.let { File(it, "models").apply { mkdirs() } }
        val modelsRoot = externalModelsRoot ?: internalModelsRoot
        val internalVoicesDir = File(filesDir, "voices").apply { mkdirs() }
        val externalVoicesDir = getExternalFilesDir(null)?.let { File(it, "voices").apply { mkdirs() } }
        val prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        val prefsJson = Json { ignoreUnknownKeys = true }
        modelStorageManager = ModelStorageManager(
            modelsRootDir = modelsRoot,
            loadPersistedHfToken = { prefs.getString(KEY_HF_TOKEN, "").orEmpty() },
            persistHfToken = { token ->
                prefs.edit().apply {
                    if (token.isEmpty()) remove(KEY_HF_TOKEN) else putString(KEY_HF_TOKEN, token)
                }.apply()
            },
        )
        voiceCatalogManager = VoiceCatalogManager(
            modelsRootDirs = listOfNotNull(externalModelsRoot, internalModelsRoot).distinctBy { it.absolutePath },
            voiceDirs = listOfNotNull(internalVoicesDir, externalVoicesDir).distinctBy { it.absolutePath },
            primaryVoicesDir = internalVoicesDir,
            loadPersistedSelections = {
                val raw = prefs.getString(KEY_SELECTED_VOICES_JSON, "").orEmpty()
                if (raw.isBlank()) {
                    emptyMap()
                } else {
                    runCatching { prefsJson.decodeFromString<Map<String, String>>(raw) }.getOrDefault(emptyMap())
                }
            },
            persistSelections = { map ->
                prefs.edit().putString(KEY_SELECTED_VOICES_JSON, prefsJson.encodeToString(map)).apply()
            },
            loadPersistedIrodoriCaption = { prefs.getString(KEY_IRODORI_CAPTION, "").orEmpty() },
            persistIrodoriCaption = { caption ->
                prefs.edit().putString(KEY_IRODORI_CAPTION, caption).apply()
            },
            loadPersistedSeedVcRef = { prefs.getString(KEY_SEED_VC_REF_VOICE, "").orEmpty() },
            persistSeedVcRef = { refId ->
                prefs.edit().putString(KEY_SEED_VC_REF_VOICE, refId).apply()
            },
            hfTokenProvider = { modelStorageManager.state.value.savedHfToken },
        )
        refreshSystemTtsVoicesAsync()

        setContent {
            MaterialTheme {
                val state by TtsForegroundService.state.collectAsState()
                val testerState by loopbackTester.state.collectAsState()
                val modelManagerState by modelStorageManager.state.collectAsState()
                val voiceCatalogState by voiceCatalogManager.state.collectAsState()
                ServerDashboardScreen(
                    state = state,
                    testerState = testerState,
                    modelManagerState = modelManagerState,
                    voiceCatalogState = voiceCatalogState,
                    batteryOptIgnored = watchdog.isIgnoringBatteryOptimizations(),
                    onStartServer = { launchParams ->
                        val resolvedVoice = voiceCatalogManager.state.value.resolveSelection(launchParams.engineId)
                        val enrichedParams = launchParams.copy(
                            selectedVoiceId = resolvedVoice.voiceId,
                            customVoicePrompt = voiceCatalogManager.state.value.irodoriCustomCaption,
                            vcReferenceVoiceId = resolvedVoice.vcReferenceVoiceId,
                        )
                        if (TtsForegroundService.tryBeginStarting(enrichedParams.engineId, enrichedParams.backend)) {
                            val intent = Intent(this, TtsForegroundService::class.java).apply {
                                action = TtsForegroundService.ACTION_START
                                putExtra(
                                    TtsForegroundService.EXTRA_LAUNCH_PARAMS_JSON,
                                    TtsForegroundService.encodeLaunchParams(enrichedParams),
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
                    onSelectVoice = { engineId, option ->
                        if (engineId == PhononTtsEngine.ENGINE_ID && !option.isInstalled) {
                            voiceCatalogManager.downloadPhononVoiceAsync(
                                voice = option,
                                selectOnSuccess = true,
                            ) { installed ->
                                TtsForegroundService.applyLiveVoice(
                                    engineId = engineId,
                                    voiceId = installed.id,
                                    voiceFilePath = installed.filePath,
                                )
                            }
                        } else {
                            voiceCatalogManager.selectVoice(engineId, option.id)
                            val resolved = voiceCatalogManager.state.value.resolveSelection(engineId)
                            TtsForegroundService.applyLiveVoice(
                                engineId = engineId,
                                voiceId = resolved.voiceId,
                                styleInstruct = resolved.styleInstruct,
                                vcReferenceVoiceId = if (engineId == GoogleTtsSeedVcEngine.ENGINE_ID) {
                                    resolved.vcReferenceVoiceId
                                } else {
                                    null
                                },
                                voiceFilePath = option.filePath,
                            )
                        }
                    },
                    onUpdateIrodoriCustomCaption = { caption ->
                        voiceCatalogManager.updateIrodoriCustomCaption(caption)
                        TtsForegroundService.applyLiveVoice(
                            engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
                            voiceId = EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID,
                            styleInstruct = caption,
                        )
                    },
                    onSelectSeedVcRefVoice = { refId ->
                        voiceCatalogManager.selectSeedVcReferenceVoice(refId)
                        val guideVoiceId = voiceCatalogManager.state.value.selectedVoiceIdFor(
                            GoogleTtsSeedVcEngine.ENGINE_ID,
                        )
                        TtsForegroundService.applyLiveVoice(
                            engineId = GoogleTtsSeedVcEngine.ENGINE_ID,
                            voiceId = guideVoiceId,
                            vcReferenceVoiceId = refId,
                        )
                    },
                    onDownloadAllJaPhononVoices = {
                        voiceCatalogManager.downloadAllJapanesePhononVoicesAsync()
                    },
                    onFetchFullPhononCatalog = {
                        voiceCatalogManager.fetchFullPhononCatalogAsync()
                    },
                    onImportReferenceWav = {
                        importWavLauncher.launch(arrayOf("audio/wav", "audio/x-wav", "audio/*"))
                    },
                    onRefreshVoices = {
                        voiceCatalogManager.refreshAll()
                        refreshSystemTtsVoicesAsync()
                    },
                    onRunLoopbackTest = { wsUrl, text, deliveryMode ->
                        val activeEngine = state.activeEngineId
                        val resolvedVoice = voiceCatalogManager.state.value.resolveSelection(activeEngine)
                        val voiceTag = resolvedVoice.displayLabel.take(24)
                        val modeHint = buildString {
                            append(state.launchParams.compactTag())
                            if (voiceTag.isNotBlank()) {
                                append("/")
                                append(voiceTag)
                            }
                        }
                        loopbackTester.generateAndPlayAsync(
                            wsUrl = wsUrl,
                            text = text,
                            language = "ja",
                            modeHint = modeHint,
                            deliveryMode = deliveryMode,
                            voiceId = resolvedVoice.voiceId,
                            styleInstruct = resolvedVoice.styleInstruct,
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
                    onRefreshModels = {
                        modelStorageManager.refreshAll()
                        voiceCatalogManager.refreshAll()
                    },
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
        if (::voiceCatalogManager.isInitialized) {
            voiceCatalogManager.release()
        }
        if (::modelStorageManager.isInitialized) {
            modelStorageManager.release()
        }
        if (::loopbackTester.isInitialized) {
            loopbackTester.release()
        }
        super.onDestroy()
    }

    private fun refreshSystemTtsVoicesAsync() {
        lifecycleScope.launch {
            val voices = AndroidSystemTtsSource.enumerateSystemVoices(applicationContext)
            if (::voiceCatalogManager.isInitialized) {
                voiceCatalogManager.updateSystemTtsVoices(voices)
            }
        }
    }

    private fun importReferenceWavFromUri(uri: Uri) {
        lifecycleScope.launch(Dispatchers.IO) {
            val displayName = runCatching {
                contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
                    if (c.moveToFirst()) c.getString(0) else null
                }
            }.getOrNull() ?: uri.lastPathSegment ?: "reference_voice.wav"
            val bytes = runCatching {
                contentResolver.openInputStream(uri)?.use { it.readBytes() }
            }.getOrNull()
            if (bytes == null) {
                voiceCatalogManager.refreshAll(statusNotice = "エラー: WAVファイルを読み込めませんでした")
                return@launch
            }
            voiceCatalogManager.importReferenceWav(displayName, bytes).onSuccess { imported ->
                val activeId = TtsForegroundService.state.value.activeEngineId
                if (activeId == GoogleTtsSeedVcEngine.ENGINE_ID) {
                    voiceCatalogManager.selectSeedVcReferenceVoice(imported.id)
                    val guideVoiceId = voiceCatalogManager.state.value.selectedVoiceIdFor(activeId)
                    TtsForegroundService.applyLiveVoice(
                        engineId = activeId,
                        voiceId = guideVoiceId,
                        vcReferenceVoiceId = imported.id,
                    )
                }
            }.onFailure { err ->
                voiceCatalogManager.refreshAll(statusNotice = "エラー: 参照WAVの追加失敗 (${err.message})")
            }
        }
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
                val resolvedVoice = if (::voiceCatalogManager.isInitialized) {
                    voiceCatalogManager.state.value.resolveSelection(engine.id)
                } else {
                    null
                }
                engine.synthesizeStream(
                    EngineSynthesisRequest(
                        uttId = "self-test-${System.currentTimeMillis()}",
                        segIndex = 0,
                        text = "今日は一月一日です。Galaxy S26 Ultra のローカル音声合成をテストしています。",
                        language = "ja",
                        voiceId = resolvedVoice?.voiceId ?: "default",
                        styleInstruct = resolvedVoice?.styleInstruct,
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
        private const val KEY_SELECTED_VOICES_JSON = "selected_voices_by_engine"
        private const val KEY_IRODORI_CAPTION = "irodori_custom_caption"
        private const val KEY_SEED_VC_REF_VOICE = "seed_vc_reference_voice_id"
    }
}
