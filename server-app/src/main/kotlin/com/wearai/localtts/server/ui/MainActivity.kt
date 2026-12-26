package com.wearai.localtts.server.ui

import android.content.Intent
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.provider.Settings
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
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
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.service.ResourceMonitor
import com.wearai.localtts.server.service.ThermalMemoryWatchdog
import com.wearai.localtts.server.service.TtsForegroundService
import com.wearai.localtts.server.systemtts.SharedTtsEngineHost
import com.wearai.localtts.server.systemtts.SystemTtsPreferences
import com.wearai.localtts.server.systemtts.SystemTtsSettingsHelper
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceCatalogManager
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

class MainActivity : ComponentActivity() {

    private lateinit var watchdog: ThermalMemoryWatchdog
    private lateinit var resourceMonitor: ResourceMonitor
    private lateinit var loopbackTester: LoopbackTtsTester
    private lateinit var modelStorageManager: ModelStorageManager
    private lateinit var voiceCatalogManager: VoiceCatalogManager
    private lateinit var systemTtsPrefs: SystemTtsPreferences
    private lateinit var sharedEngineHost: SharedTtsEngineHost
    private var selfTestLog by mutableStateOf("")
    private var systemTtsTestLog by mutableStateOf("")
    private var exportNotice by mutableStateOf("")
    private var modelCopyNotice by mutableStateOf("")
    private var isPreferredTtsEngine by mutableStateOf(false)
    private var preferredTtsEnginePackage by mutableStateOf("")
    private var openedFromSystemTtsSettings by mutableStateOf(false)
    private var initialTabRequest by mutableStateOf<String?>(null)
    private var initialDraftParams by mutableStateOf(EngineLaunchParams())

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
        resourceMonitor = ResourceMonitor.getInstance(applicationContext)
        val historyStore = AudioHistoryStore(File(filesDir, "tts_history"))
        loopbackTester = LoopbackTtsTester(
            historyStore = historyStore,
            resourceCaptureFactory = { uttId -> resourceMonitor.beginRunCapture(uttId) },
        )
        val internalModelsRoot = File(filesDir, "models").apply { mkdirs() }
        val externalModelsRoot = getExternalFilesDir(null)?.let { File(it, "models").apply { mkdirs() } }
        val modelsRoot = externalModelsRoot ?: internalModelsRoot
        val internalVoicesDir = File(filesDir, "voices").apply { mkdirs() }
        val externalVoicesDir = getExternalFilesDir(null)?.let { File(it, "voices").apply { mkdirs() } }
        val prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE)
        val prefsJson = Json { ignoreUnknownKeys = true }
        systemTtsPrefs = SystemTtsPreferences(applicationContext)
        sharedEngineHost = SharedTtsEngineHost.getInstance(applicationContext)
        handleLaunchIntent(intent)
        refreshPreferredTtsEngineStatus()
        initialDraftParams = systemTtsPrefs.resolveEffectiveConfig()?.launchParams
            ?: EngineLaunchParams()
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
                val resourceState by resourceMonitor.state.collectAsState()
                val modelManagerState by modelStorageManager.state.collectAsState()
                val voiceCatalogState by voiceCatalogManager.state.collectAsState()
                val systemTtsState by sharedEngineHost.state.collectAsState()
                ServerDashboardScreen(
                    state = state,
                    testerState = testerState,
                    resourceState = resourceState,
                    modelManagerState = modelManagerState,
                    voiceCatalogState = voiceCatalogState,
                    systemTtsState = systemTtsState,
                    initialDraftParams = initialDraftParams,
                    isPreferredTtsEngine = isPreferredTtsEngine,
                    preferredTtsEnginePackage = preferredTtsEnginePackage,
                    openedFromSystemTtsSettings = openedFromSystemTtsSettings,
                    initialTabRequest = initialTabRequest,
                    systemTtsTestLog = systemTtsTestLog,
                    onConsumeInitialTabRequest = { initialTabRequest = null },
                    onDismissSystemTtsSettingsBanner = { openedFromSystemTtsSettings = false },
                    onOpenAndroidTtsSettings = {
                        SystemTtsSettingsHelper.openAndroidTtsSettings(this)
                            .onFailure { err ->
                                systemTtsTestLog = "エラー: ${err.message}"
                            }
                    },
                    onApplySystemTtsConfig = { draftParams ->
                        val resolvedVoice = voiceCatalogManager.state.value.resolveSelection(draftParams.engineId)
                        val enriched = draftParams.copy(
                            selectedVoiceId = resolvedVoice.voiceId,
                            customVoicePrompt = voiceCatalogManager.state.value.irodoriCustomCaption,
                            vcReferenceVoiceId = resolvedVoice.vcReferenceVoiceId,
                        )
                        systemTtsPrefs.saveLaunchParams(enriched, markExplicit = true)
                        initialDraftParams = enriched
                        sharedEngineHost.onConfigChanged("システムTTS設定を保存しました: ${enriched.engineId} (${enriched.compactTag()})")
                    },
                    onResetSystemTtsAutoDetect = {
                        systemTtsPrefs.clearExplicitConfig()
                        val detected = systemTtsPrefs.resolveEffectiveConfig()
                        if (detected != null) {
                            initialDraftParams = detected.launchParams
                        }
                        sharedEngineHost.onConfigChanged("自動検出モードに戻しました")
                    },
                    onSelectIdleUnloadTimeout = { timeoutMs ->
                        systemTtsPrefs.saveIdleUnloadTimeoutMs(timeoutMs)
                        sharedEngineHost.onConfigChanged()
                    },
                    onReleaseSystemTtsEngine = {
                        sharedEngineHost.releaseOnDemandEngineAsync("手動でメモリを解放しました")
                    },
                    onRunSystemTtsApiTest = { runSystemTtsApiSelfTest() },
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
                                sharedEngineHost.applyLiveVoiceIfLoaded(
                                    engineId = engineId,
                                    voiceId = installed.id,
                                    voiceFilePath = installed.filePath,
                                )
                            }
                        } else {
                            voiceCatalogManager.selectVoice(engineId, option.id)
                            val resolved = voiceCatalogManager.state.value.resolveSelection(engineId)
                            val vcRef = if (engineId == GoogleTtsSeedVcEngine.ENGINE_ID) {
                                resolved.vcReferenceVoiceId
                            } else {
                                null
                            }
                            TtsForegroundService.applyLiveVoice(
                                engineId = engineId,
                                voiceId = resolved.voiceId,
                                styleInstruct = resolved.styleInstruct,
                                vcReferenceVoiceId = vcRef,
                                voiceFilePath = option.filePath,
                            )
                            sharedEngineHost.applyLiveVoiceIfLoaded(
                                engineId = engineId,
                                voiceId = resolved.voiceId,
                                styleInstruct = resolved.styleInstruct,
                                vcReferenceVoiceId = vcRef,
                                voiceFilePath = option.filePath,
                            )
                        }
                    },
                    onUpdateIrodoriCustomCaption = { caption ->
                        voiceCatalogManager.updateIrodoriCustomCaption(caption)
                        listOf(
                            IrodoriTtsOnnxEngine.ENGINE_ID,
                            IrodoriCpuNativeEngine.ENGINE_ID,
                            RemoteIrodoriServerEngine.ENGINE_ID,
                        ).forEach { eid ->
                            TtsForegroundService.applyLiveVoice(
                                engineId = eid,
                                voiceId = EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID,
                                styleInstruct = caption,
                            )
                            sharedEngineHost.applyLiveVoiceIfLoaded(
                                engineId = eid,
                                voiceId = EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID,
                                styleInstruct = caption,
                            )
                        }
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
                        sharedEngineHost.applyLiveVoiceIfLoaded(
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
                    onUpdateRoutingVoices = { enVoiceId, esVoiceId ->
                        TtsForegroundService.applyLiveRoutingVoices(
                            enVoiceId = enVoiceId,
                            esVoiceId = esVoiceId,
                        )
                        sharedEngineHost.applyLiveRoutingVoicesIfLoaded(
                            enVoiceId = enVoiceId,
                            esVoiceId = esVoiceId,
                        )
                    },
                    onRunLoopbackTest = { wsUrl, text, language, deliveryMode ->
                        val activeEngine = state.activeEngineId
                        val resolvedVoice = voiceCatalogManager.state.value.resolveSelection(activeEngine)
                        val voiceTag = resolvedVoice.displayLabel.take(24)
                        val modeHint = buildString {
                            append(state.launchParams.compactTag())
                            append("/lang:").append(language)
                            if (voiceTag.isNotBlank()) {
                                append("/")
                                append(voiceTag)
                            }
                        }
                        val effectiveVoiceId = if (
                            state.launchParams.multilingualRoutingEnabled &&
                            (language == "en" || language == "es")
                        ) {
                            "default"
                        } else {
                            resolvedVoice.voiceId
                        }
                        loopbackTester.generateAndPlayAsync(
                            wsUrl = wsUrl,
                            text = text,
                            language = language,
                            modeHint = modeHint,
                            deliveryMode = deliveryMode,
                            voiceId = effectiveVoiceId,
                            styleInstruct = if (effectiveVoiceId == "default") null else resolvedVoice.styleInstruct,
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
                        sharedEngineHost.refreshConfiguredState()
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
                    onOpenManual = { anchor ->
                        val cur = TtsForegroundService.state.value
                        ManualLauncher.openInAppManual(
                            context = this,
                            anchor = anchor,
                            serverPort = cur.port,
                            isServerRunning = cur.isRunning,
                        )
                    },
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

    override fun onResume() {
        super.onResume()
        refreshPreferredTtsEngineStatus()
        if (::sharedEngineHost.isInitialized) {
            sharedEngineHost.refreshConfiguredState()
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleLaunchIntent(intent)
        refreshPreferredTtsEngineStatus()
    }

    private fun handleLaunchIntent(intent: Intent?) {
        if (intent == null) return
        if (intent.getBooleanExtra(EXTRA_FROM_SYSTEM_TTS_SETTINGS, false)) {
            openedFromSystemTtsSettings = true
        }
        val tab = intent.getStringExtra(EXTRA_INITIAL_TAB)
        if (!tab.isNullOrBlank()) {
            initialTabRequest = tab
        }
    }

    private fun refreshPreferredTtsEngineStatus() {
        preferredTtsEnginePackage = SystemTtsSettingsHelper.getCurrentPreferredTtsEngine(this)
        isPreferredTtsEngine = preferredTtsEnginePackage == packageName
    }

    private fun runSystemTtsApiSelfTest() {
        lifecycleScope.launch {
            systemTtsTestLog = "Android標準TTS API (Binder IPC) 経由で接続中..."
            val initDeferred = CompletableDeferred<Int>()
            val speakDeferred = CompletableDeferred<String>()
            val t0 = System.nanoTime()
            var startMs = -1L

            val instance = withContext(Dispatchers.Main.immediate) {
                TextToSpeech(
                    applicationContext,
                    { status -> initDeferred.complete(status) },
                    packageName,
                )
            }

            try {
                val initStatus = initDeferred.await()
                if (initStatus != TextToSpeech.SUCCESS) {
                    systemTtsTestLog = "標準TTS初期化失敗 (status=$initStatus)"
                    return@launch
                }
                val uttId = "sys-self-test-${System.currentTimeMillis()}"
                instance.setOnUtteranceProgressListener(
                    object : UtteranceProgressListener() {
                        override fun onStart(utteranceId: String?) {
                            if (utteranceId == uttId) {
                                startMs = (System.nanoTime() - t0) / 1_000_000L
                            }
                        }

                        override fun onDone(utteranceId: String?) {
                            if (utteranceId == uttId) {
                                val totalMs = (System.nanoTime() - t0) / 1_000_000L
                                speakDeferred.complete("標準TTS API再生完了: 開始=${if (startMs >= 0) "${startMs}ms" else "-"} / 合計=${totalMs}ms")
                            }
                        }

                        @Deprecated("Deprecated in Android SDK")
                        override fun onError(utteranceId: String?) {
                            if (utteranceId == uttId) {
                                speakDeferred.complete("標準TTS API再生エラー")
                            }
                        }

                        override fun onError(utteranceId: String?, errorCode: Int) {
                            if (utteranceId == uttId) {
                                val reason = when (errorCode) {
                                    TextToSpeech.ERROR_NOT_INSTALLED_YET -> "モデル未配置 (ERROR_NOT_INSTALLED_YET)"
                                    else -> "errorCode=$errorCode"
                                }
                                speakDeferred.complete("標準TTS API再生エラー: $reason")
                            }
                        }
                    },
                )
                withContext(Dispatchers.Main.immediate) {
                    instance.language = Locale.JAPAN
                    val rc = instance.speak(
                        "Android標準TTSエンジン経由の読み上げテストです。",
                        TextToSpeech.QUEUE_FLUSH,
                        null,
                        uttId,
                    )
                    if (rc != TextToSpeech.SUCCESS) {
                        speakDeferred.complete("標準TTS speak() 失敗 (rc=$rc)")
                    }
                }
                systemTtsTestLog = speakDeferred.await()
            } catch (t: Throwable) {
                systemTtsTestLog = "標準TTSテスト例外: ${t.message}"
            } finally {
                withContext(Dispatchers.Main.immediate) {
                    runCatching { instance.stop() }
                    runCatching { instance.shutdown() }
                }
            }
        }
    }

    companion object {
        const val EXTRA_FROM_SYSTEM_TTS_SETTINGS = "from_system_tts_settings"
        const val EXTRA_INITIAL_TAB = "initial_tab"
        const val TAB_MODELS = "models"

        private const val PREFS_NAME = "local_tts_server_prefs"
        private const val KEY_HF_TOKEN = "hf_access_token"
        private const val KEY_SELECTED_VOICES_JSON = "selected_voices_by_engine"
        private const val KEY_IRODORI_CAPTION = "irodori_custom_caption"
        private const val KEY_SEED_VC_REF_VOICE = "seed_vc_reference_voice_id"
    }
}
