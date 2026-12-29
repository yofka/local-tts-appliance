package com.wearai.localtts.server.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import androidx.core.app.NotificationCompat
import com.wearai.localtts.protocol.SynthesisMetrics
import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.protocol.VoiceInfo
import com.wearai.localtts.server.engine.AndroidJsEngineChibiBackend
import com.wearai.localtts.server.engine.AndroidJsEngineJapaneseReadingConverter
import com.wearai.localtts.server.engine.AndroidSystemTtsSource
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriModelVariant
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.LanguageRoutingTtsEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.engine.NativeLlamaCppTtsRuntimeBackend
import com.wearai.localtts.server.engine.NativeNeuTtsRuntimeBackend
import com.wearai.localtts.server.engine.NativePhononRuntimeBackend
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import com.wearai.localtts.server.engine.TtsEngine
import com.wearai.localtts.server.engine.VoiceProfile
import com.wearai.localtts.server.net.DeviceTelemetrySnapshot
import com.wearai.localtts.server.net.TtsWebSocketServer
import com.wearai.localtts.server.systemtts.SharedTtsEngineHost
import com.wearai.localtts.server.systemtts.SystemTtsPreferences
import com.wearai.localtts.server.ui.ManualLauncher
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

enum class ServerPendingAction {
    NONE,
    STARTING,
    STOPPING,
}

data class ServerUiState(
    val isRunning: Boolean = false,
    val pendingAction: ServerPendingAction = ServerPendingAction.NONE,
    val port: Int = TtsProtocolConstants.DEFAULT_PORT,
    val activeEngineId: String = "mock-pcm",
    val activeBackend: EngineBackend = EngineBackend.QNN_HTP,
    val irodoriVariantId: String = IrodoriModelVariant.V41_MF.id,
    val preferDistilledDecoder: Boolean = true,
    val streamingDecodeEnabled: Boolean = false,
    val vcFilterEnabled: Boolean = true,
    val vcPreserveF0: Boolean = false,
    val launchParams: EngineLaunchParams = EngineLaunchParams(),
    val activeVoiceId: String = VoiceProfileStore.DEFAULT_MOCK_VOICE_ID,
    val availableEngines: List<String> = listOf(
        "mock-pcm",
        GoogleTtsSeedVcEngine.ENGINE_ID,
        IrodoriTtsOnnxEngine.ENGINE_ID,
        IrodoriCpuNativeEngine.ENGINE_ID,
        RemoteIrodoriServerEngine.ENGINE_ID,
        PhononTtsEngine.ENGINE_ID,
        NeuTtsMiniEngine.ENGINE_ID,
        PokkaTtsEngine.ENGINE_ID,
        Lfm3AudioGgufEngine.ENGINE_ID,
        ChibiTtsEngine.ENGINE_ID,
        SerifuTtsEngine.ENGINE_ID,
        "qwen3-tts-mnn",
        "longtail-tts-mnn",
        "zonos3-mini-ggml",
        "cosyvoice3-mnn",
    ),
    val connectionCount: Int = 0,
    val telemetry: DeviceTelemetrySnapshot = DeviceTelemetrySnapshot(),
    val lastMetrics: SynthesisMetrics? = null,
    val runtimeDiagnostics: String = "",
    val startupLogs: List<String> = emptyList(),
    val statusMessage: String = "停止中",
) {
    val isBusy: Boolean get() = pendingAction != ServerPendingAction.NONE
    val isStarting: Boolean get() = pendingAction == ServerPendingAction.STARTING
    val isStopping: Boolean get() = pendingAction == ServerPendingAction.STOPPING
}

/**
 * Dedicated Foreground Service keeping Galaxy S26 Ultra (Terminal B) awake as an
 * always-warm local TTS appliance with Partial WakeLock and live USB/Wi-Fi telemetry.
 */
class TtsForegroundService : Service() {

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val lifecycleMutex = Mutex()
    private lateinit var watchdog: ThermalMemoryWatchdog
    private lateinit var resourceMonitor: ResourceMonitor
    private lateinit var voiceStore: VoiceProfileStore
    private lateinit var engineRegistry: EngineRegistry
    private lateinit var sharedEngineHost: SharedTtsEngineHost
    private lateinit var systemTtsPrefs: SystemTtsPreferences

    private var wakeLock: PowerManager.WakeLock? = null
    private var activeEngine: TtsEngine? = null
    private var webSocketServer: TtsWebSocketServer? = null
    private var telemetryJob: Job? = null
    private var lifecycleJob: Job? = null

    override fun onCreate() {
        super.onCreate()
        activeServiceRef = this
        watchdog = ThermalMemoryWatchdog(this)
        resourceMonitor = ResourceMonitor.getInstance(applicationContext)
        val internalVoices = File(filesDir, "voices").apply { mkdirs() }
        val externalVoices = getExternalFilesDir(null)?.let { File(it, "voices").apply { mkdirs() } }
        voiceStore = VoiceProfileStore(
            voicesDir = internalVoices,
            extraVoicesDirs = listOfNotNull(externalVoices),
        )
        com.wearai.localtts.server.engine.IrodoriV5TokenSplits.ensureLoaded(applicationContext)
        engineRegistry = EngineRegistry(
            guideTtsFactory = { AndroidSystemTtsSource(applicationContext) },
            phononBackendFactory = { NativePhononRuntimeBackend(applicationContext) },
            neuTtsBackendFactory = { NativeNeuTtsRuntimeBackend(applicationContext) },
            llamaCppBackendFactory = { NativeLlamaCppTtsRuntimeBackend(applicationContext) },
            chibiBackendFactory = { AndroidJsEngineChibiBackend(applicationContext) },
            qwen3ReadingConverterFactory = { AndroidJsEngineJapaneseReadingConverter(applicationContext) },
        )
        sharedEngineHost = SharedTtsEngineHost.getInstance(applicationContext)
        systemTtsPrefs = SystemTtsPreferences(applicationContext)
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopAppliance(stopSelfWhenDone = true)
                return START_NOT_STICKY
            }
            else -> {
                val paramsJson = intent?.getStringExtra(EXTRA_LAUNCH_PARAMS_JSON)
                val parsedParams = paramsJson?.let { raw ->
                    runCatching { paramsCodec.decodeFromString<EngineLaunchParams>(raw) }.getOrNull()
                }
                val launchParams = parsedParams ?: run {
                    val engineId = intent?.getStringExtra(EXTRA_ENGINE_ID) ?: "mock-pcm"
                    val backendName = intent?.getStringExtra(EXTRA_BACKEND) ?: EngineBackend.QNN_HTP.name
                    val backend = runCatching { EngineBackend.valueOf(backendName) }.getOrDefault(EngineBackend.QNN_HTP)
                    val irodoriVariant = intent?.getStringExtra(EXTRA_IRODORI_VARIANT)
                        ?: IrodoriModelVariant.V41_MF.id
                    val variantEnum = IrodoriModelVariant.fromId(irodoriVariant)
                    val preferDistilled = intent?.getBooleanExtra(EXTRA_PREFER_DISTILLED_DECODER, true) ?: true
                    val streamingDecode = intent?.getBooleanExtra(EXTRA_STREAMING_DECODE, false) ?: false
                    val vcEnabled = intent?.getBooleanExtra(EXTRA_VC_ENABLED, true) ?: true
                    val vcPreserveF0 = intent?.getBooleanExtra(EXTRA_VC_PRESERVE_F0, false) ?: false
                    EngineLaunchParams(
                        engineId = engineId,
                        backend = backend,
                        irodoriVariantId = variantEnum.id,
                        irodoriSteps = variantEnum.defaultSteps,
                        preferDistilledDecoder = preferDistilled,
                        streamingDecodeEnabled = streamingDecode,
                        vcFilterEnabled = vcEnabled,
                        vcPreserveF0 = vcPreserveF0,
                    )
                }
                val port = intent?.getIntExtra(EXTRA_PORT, TtsProtocolConstants.DEFAULT_PORT)
                    ?: TtsProtocolConstants.DEFAULT_PORT
                startForegroundWithNotification("ローカルTTSサーバー起動中 (${launchParams.engineId} / ${launchParams.backend.name})...")
                startAppliance(launchParams = launchParams, port = port)
                return START_STICKY
            }
        }
    }

    override fun onTimeout(startId: Int, fgsType: Int) {
        stopAppliance(stopSelfWhenDone = true)
    }

    override fun onDestroy() {
        if (activeServiceRef === this) {
            activeServiceRef = null
        }
        lifecycleJob?.cancel()
        telemetryJob?.cancel()
        telemetryJob = null
        runCatching { webSocketServer?.stop() }
        webSocketServer = null
        val dyingEngine = activeEngine
        if (::sharedEngineHost.isInitialized) {
            sharedEngineHost.detachServerEngine(dyingEngine)
        }
        if (::resourceMonitor.isInitialized) {
            resourceMonitor.onServerStopped()
        }
        liveEngineRef = null
        activeEngine = null
        releaseWakeLock()
        _state.value = _state.value.copy(
            isRunning = false,
            pendingAction = ServerPendingAction.NONE,
            connectionCount = 0,
        )
        serviceScope.cancel()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun startAppliance(
        launchParams: EngineLaunchParams,
        port: Int,
    ) {
        _state.value = _state.value.copy(
            pendingAction = ServerPendingAction.STARTING,
            statusMessage = "初期化中: ${launchParams.engineId} (${launchParams.backend.name})...",
        )
        lifecycleJob?.cancel()
        lifecycleJob = serviceScope.launch {
            lifecycleMutex.withLock {
                ensureActive()
                stopApplianceInternal()
                acquireWakeLock()

                val variantEnum = IrodoriModelVariant.fromId(launchParams.irodoriVariantId)
                val normalizedParams = launchParams.copy(irodoriVariantId = variantEnum.id)
                _state.value = _state.value.copy(
                    isRunning = false,
                    pendingAction = ServerPendingAction.STARTING,
                    activeEngineId = normalizedParams.engineId,
                    activeBackend = normalizedParams.backend,
                    irodoriVariantId = variantEnum.id,
                    preferDistilledDecoder = normalizedParams.preferDistilledDecoder,
                    streamingDecodeEnabled = normalizedParams.streamingDecodeEnabled,
                    vcFilterEnabled = normalizedParams.vcFilterEnabled,
                    vcPreserveF0 = normalizedParams.vcPreserveF0,
                    launchParams = normalizedParams,
                    port = port,
                    runtimeDiagnostics = "",
                    statusMessage = "初期化中: ${normalizedParams.engineId} (${normalizedParams.backend.name})...",
                )

                var candidateEngine: TtsEngine? = null
                try {
                    val resolvedModelDir = resolveModelDirForEngine(normalizedParams.engineId)
                    val engine: TtsEngine = if (normalizedParams.multilingualRoutingEnabled) {
                        LanguageRoutingTtsEngine(
                            jaEngineId = normalizedParams.engineId,
                            nonJaEngineId = normalizedParams.nonJaEngineId,
                            engineFactory = { id -> engineRegistry.create(id) },
                            modelDirResolver = { id -> resolveModelDirForEngine(id) },
                            onSubEngineInitialized = { subEngine, _, isJaPrimary ->
                                voiceStore.scanDirectory()
                                if (isJaPrimary) {
                                    applyInitialVoiceToEngine(subEngine, normalizedParams)
                                } else {
                                    applyInitialNonJaVoiceToEngine(subEngine, normalizedParams)
                                }
                            },
                        )
                    } else {
                        engineRegistry.create(normalizedParams.engineId)
                    }
                    candidateEngine = engine
                    val cacheDir = File(filesDir, "runtime_cache").apply { mkdirs() }
                    resourceMonitor.onServerStarting(normalizedParams)
                    val routeHint = if (normalizedParams.multilingualRoutingEnabled) {
                        " + EN/ES:${normalizedParams.nonJaEngineId}(${normalizedParams.routingLoadPolicy.tag}/${normalizedParams.languageDetectionMode.tag})"
                    } else {
                        ""
                    }
                    appendStartupLog("初期化開始: ${normalizedParams.engineId} (${normalizedParams.backend.name})$routeHint / モデル: ${resolvedModelDir?.name ?: "なし"}")

                    engine.initialize(
                        modelDir = resolvedModelDir,
                        config = normalizedParams.toRuntimeConfig(gpuCacheDir = cacheDir),
                    )
                    ensureActive()
                    appendStartupLog("エンジン初期化完了: ${engine.id}$routeHint")
                    if (engine !is LanguageRoutingTtsEngine) {
                        voiceStore.scanDirectory()
                        applyInitialVoiceToEngine(engine, normalizedParams)
                    }
                    ensureActive()

                    val resolvedActiveVoiceId = normalizedParams.selectedVoiceId
                        .ifBlank { EngineVoiceCatalog.defaultVoiceIdFor(engine.id) }
                        .ifBlank { voiceStore.activeVoiceId }

                    val server = TtsWebSocketServer(
                        port = port,
                        engineProvider = { engine },
                        voiceStore = voiceStore,
                        telemetryProvider = { buildCurrentTelemetrySnapshot() },
                        voicesProvider = { buildLiveVoiceInfos(engine, resolvedModelDir) },
                        activeVoiceIdProvider = { _state.value.activeVoiceId },
                        launchParamsTagProvider = { normalizedParams.compactTag() },
                        inferenceMutex = sharedEngineHost.inferenceMutex,
                        onSynthesisStateChanged = { active, engId, uttId ->
                            resourceMonitor.setSynthesisActive(
                                source = SynthesisSource.WEBSOCKET,
                                active = active,
                                engineId = engId,
                                uttId = uttId,
                            )
                        },
                        diagnosticsResourceProvider = { resourceMonitor.state.value.toDiagnosticsSnapshot() },
                        manualHtmlProvider = { ManualLauncher.readAssetHtml(applicationContext) },
                    )
                    server.start(wait = false)

                    activeEngine = engine
                    candidateEngine = null
                    liveEngineRef = engine
                    webSocketServer = server
                    val persistedParams = normalizedParams.copy(
                        engineId = engine.id,
                        selectedVoiceId = resolvedActiveVoiceId,
                    )
                    systemTtsPrefs.saveLaunchParams(persistedParams, markExplicit = true)
                    sharedEngineHost.attachServerEngine(engine, persistedParams)

                    val diagnostics = extractDiagnosticsFromEngine(engine)
                    resourceMonitor.onServerRunning(
                        engineId = engine.id,
                        params = persistedParams,
                        diagnostics = diagnostics,
                    )
                    val snap = buildCurrentTelemetrySnapshot()
                    appendStartupLog("稼働開始 :$port (${normalizedParams.compactTag()})")
                    if (diagnostics.isNotBlank()) {
                        appendStartupLog(diagnostics)
                    }
                    _state.value = _state.value.copy(
                        isRunning = true,
                        pendingAction = ServerPendingAction.NONE,
                        activeEngineId = engine.id,
                        activeBackend = normalizedParams.backend,
                        irodoriVariantId = variantEnum.id,
                        preferDistilledDecoder = normalizedParams.preferDistilledDecoder,
                        streamingDecodeEnabled = normalizedParams.streamingDecodeEnabled,
                        vcFilterEnabled = normalizedParams.vcFilterEnabled,
                        vcPreserveF0 = normalizedParams.vcPreserveF0,
                        launchParams = normalizedParams.copy(engineId = engine.id),
                        activeVoiceId = resolvedActiveVoiceId,
                        telemetry = snap,
                        runtimeDiagnostics = diagnostics,
                        statusMessage = "稼働中 :$port (${normalizedParams.compactTag()})",
                    )
                    val endpointSummary = buildEndpointSummary(snap.localAddresses, port)
                    updateNotification(
                        ResourceFormatters.formatNotificationContent(
                            endpointSummary = endpointSummary,
                            state = resourceMonitor.state.value,
                        ),
                    )

                    telemetryJob = serviceScope.launch {
                        var lastLoggedDiag = diagnostics
                        var lastNotifMs = System.currentTimeMillis()
                        var lastNotifSynth = resourceMonitor.state.value.isSynthesizing
                        var lastNotifThermal = resourceMonitor.state.value.current.thermalState
                        while (isActive) {
                            val currentSnap = buildCurrentTelemetrySnapshot()
                            val latestDiag = activeEngine?.let { extractDiagnosticsFromEngine(it) }
                                ?.ifBlank { _state.value.runtimeDiagnostics }
                                ?: _state.value.runtimeDiagnostics
                            if (latestDiag.isNotBlank() && latestDiag != lastLoggedDiag) {
                                lastLoggedDiag = latestDiag
                                appendStartupLog(latestDiag)
                                resourceMonitor.updateServerDiagnostics(latestDiag)
                            }
                            _state.value = _state.value.copy(
                                telemetry = currentSnap,
                                connectionCount = server.connectionCount.value,
                                lastMetrics = server.lastMetrics.value,
                                runtimeDiagnostics = latestDiag,
                            )
                            val resState = resourceMonitor.state.value
                            val now = System.currentTimeMillis()
                            val stateChanged = resState.isSynthesizing != lastNotifSynth ||
                                resState.current.thermalState != lastNotifThermal
                            if (stateChanged || (now - lastNotifMs) >= NOTIFICATION_UPDATE_INTERVAL_MS) {
                                lastNotifMs = now
                                lastNotifSynth = resState.isSynthesizing
                                lastNotifThermal = resState.current.thermalState
                                val ep = buildEndpointSummary(currentSnap.localAddresses, port)
                                updateNotification(
                                    ResourceFormatters.formatNotificationContent(
                                        endpointSummary = ep,
                                        state = resState,
                                    ),
                                )
                            }
                            delay(1_000L)
                        }
                    }
                } catch (ce: CancellationException) {
                    runCatching { candidateEngine?.release() }
                    throw ce
                } catch (t: Throwable) {
                    runCatching { candidateEngine?.release() }
                    val extHint = getExternalFilesDir(null)?.let {
                        File(it, "models/${normalizedParams.engineId}").absolutePath
                    } ?: File(filesDir, "models/${normalizedParams.engineId}").absolutePath
                    val rawMsg = t.message ?: t::class.simpleName.orEmpty()
                    val friendly = when {
                        rawMsg.contains("modelDir is required", ignoreCase = true) ->
                            "モデル未配置: $extHint にモデルファイルを配置してください"
                        rawMsg.contains("is not packaged", ignoreCase = true) || rawMsg.contains("JNI", ignoreCase = true) ->
                            "ネイティブライブラリ未同梱: このAPKは純Kotlin/ONNX版です ($rawMsg)"
                        else -> rawMsg
                    }
                    appendStartupLog("エラー: $friendly")
                    _state.value = _state.value.copy(
                        isRunning = false,
                        pendingAction = ServerPendingAction.NONE,
                        statusMessage = "エラー: $friendly",
                    )
                    stopApplianceInternal()
                    runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
                }
            }
        }
    }

    private fun stopAppliance(stopSelfWhenDone: Boolean = false) {
        _state.value = _state.value.copy(
            pendingAction = ServerPendingAction.STOPPING,
            statusMessage = "停止処理中...",
        )
        lifecycleJob?.cancel()
        lifecycleJob = serviceScope.launch {
            lifecycleMutex.withLock {
                stopApplianceInternal()
                _state.value = _state.value.copy(
                    isRunning = false,
                    pendingAction = ServerPendingAction.NONE,
                    connectionCount = 0,
                    statusMessage = "停止中",
                )
                if (stopSelfWhenDone) {
                    runCatching { stopForeground(STOP_FOREGROUND_REMOVE) }
                    stopSelf()
                }
            }
        }
    }

    private fun resolveModelDirForEngine(engineId: String): File? {
        val internalModelDir = File(filesDir, "models/$engineId")
        val externalModelDir = getExternalFilesDir(null)?.let {
            File(it, "models/$engineId")
        }
        return when {
            internalModelDir.isDirectory && (internalModelDir.list()?.isNotEmpty() == true) -> internalModelDir
            externalModelDir != null && externalModelDir.isDirectory && (externalModelDir.list()?.isNotEmpty() == true) -> externalModelDir
            internalModelDir.isDirectory -> internalModelDir
            externalModelDir != null && externalModelDir.isDirectory -> externalModelDir
            else -> null
        }
    }

    private fun extractDiagnosticsFromEngine(engine: TtsEngine): String = when (engine) {
        is LanguageRoutingTtsEngine -> engine.runtimeDiagnostics
        is IrodoriTtsOnnxEngine -> engine.runtimeDiagnostics
        is IrodoriCpuNativeEngine -> engine.runtimeDiagnostics
        is RemoteIrodoriServerEngine -> engine.runtimeDiagnostics
        is GoogleTtsSeedVcEngine -> engine.runtimeDiagnostics
        is PhononTtsEngine -> engine.runtimeDiagnostics
        is NeuTtsMiniEngine -> engine.runtimeDiagnostics
        is PokkaTtsEngine -> engine.runtimeDiagnostics
        is Lfm3AudioGgufEngine -> engine.runtimeDiagnostics
        is ChibiTtsEngine -> engine.runtimeDiagnostics
        is SerifuTtsEngine -> engine.runtimeDiagnostics
        else -> ""
    }

    private suspend fun applyInitialNonJaVoiceToEngine(
        engine: TtsEngine,
        params: EngineLaunchParams,
    ) {
        val initialEn = params.routingEnVoiceId.ifBlank {
            LanguageRoutingTtsEngine.defaultVoiceFor(engine.id, "en")
        }
        when (engine) {
            is GoogleTtsSeedVcEngine -> {
                engine.setGuideVoice(EngineVoiceCatalog.AUTO_VOICE_ID)
                val refId = params.vcReferenceVoiceId.trim()
                val refProfile = if (refId.isNotEmpty()) voiceStore.findOrNull(refId) else null
                if (refProfile != null) {
                    engine.loadVoiceProfile(refProfile)
                }
            }
            is NeuTtsMiniEngine -> {
                engine.setActiveVoice(initialEn)
            }
            is Lfm3AudioGgufEngine -> {
                engine.setActiveVoice(initialEn)
            }
            else -> {
                val voiceProfile = voiceStore.findOrNull(initialEn) ?: voiceStore.get("default")
                if (!engine.capabilities.requiresReferenceAudio || voiceProfile.referenceWavPath != null) {
                    engine.loadVoiceProfile(voiceProfile)
                }
            }
        }
    }

    private suspend fun applyInitialVoiceToEngine(
        engine: TtsEngine,
        params: EngineLaunchParams,
    ) {
        when (engine) {
            is GoogleTtsSeedVcEngine -> {
                engine.setGuideVoice(params.selectedVoiceId)
                val refId = params.vcReferenceVoiceId.trim()
                val refProfile = if (refId.isNotEmpty()) voiceStore.findOrNull(refId) else null
                if (refProfile != null) {
                    engine.loadVoiceProfile(refProfile)
                }
            }
            is PhononTtsEngine -> {
                if (params.selectedVoiceId.isNotBlank()) {
                    engine.setActiveVoice(params.selectedVoiceId)
                }
            }
            is NeuTtsMiniEngine -> {
                if (params.selectedVoiceId.isNotBlank()) {
                    engine.setActiveVoice(params.selectedVoiceId)
                }
            }
            is PokkaTtsEngine -> {
                if (params.selectedVoiceId.isNotBlank()) {
                    val refFile = voiceStore.findOrNull(params.selectedVoiceId)
                        ?.referenceWavPath
                        ?.takeIf { it.isFile }
                    engine.setActiveVoice(params.selectedVoiceId, refFile)
                }
            }
            is Lfm3AudioGgufEngine -> {
                if (params.selectedVoiceId.isNotBlank()) {
                    engine.setActiveVoice(params.selectedVoiceId)
                }
            }
            is ChibiTtsEngine -> {
                if (params.selectedVoiceId.isNotBlank()) {
                    engine.setActiveVoice(params.selectedVoiceId)
                }
            }
            is SerifuTtsEngine -> {
                if (params.selectedVoiceId.isNotBlank()) {
                    engine.setActiveVoice(params.selectedVoiceId)
                }
            }
            is IrodoriTtsOnnxEngine -> {
                val caption = EngineVoiceCatalog.resolveIrodoriCaption(
                    params.selectedVoiceId,
                    params.customVoicePrompt,
                )
                engine.setActiveVoiceAndStyle(params.selectedVoiceId, caption)
            }
            is IrodoriCpuNativeEngine -> {
                val caption = EngineVoiceCatalog.resolveIrodoriCaption(
                    params.selectedVoiceId,
                    params.customVoicePrompt,
                )
                engine.setActiveVoiceAndStyle(params.selectedVoiceId, caption)
            }
            is RemoteIrodoriServerEngine -> {
                val caption = EngineVoiceCatalog.resolveIrodoriCaption(
                    params.selectedVoiceId,
                    params.customVoicePrompt,
                )
                engine.setActiveVoiceAndStyle(params.selectedVoiceId, caption)
            }
            is MockPcmTtsEngine -> {
                if (params.selectedVoiceId.isNotBlank()) {
                    engine.setActiveVoice(params.selectedVoiceId)
                }
            }
            else -> {
                val voiceProfile = params.selectedVoiceId.takeIf { it.isNotBlank() }
                    ?.let { voiceStore.findOrNull(it) }
                    ?: voiceStore.get("default")
                if (!engine.capabilities.requiresReferenceAudio || voiceProfile.referenceWavPath != null) {
                    engine.loadVoiceProfile(voiceProfile)
                }
            }
        }
    }

    private fun buildLiveVoiceInfos(engine: TtsEngine, modelDir: File?): List<VoiceInfo> {
        if (engine is LanguageRoutingTtsEngine) {
            val primary = engine.currentJaEngine
            return if (primary != null) buildLiveVoiceInfos(primary, modelDir) else voiceStore.listVoiceInfos()
        }
        return when (engine) {
            is GoogleTtsSeedVcEngine ->
                EngineVoiceCatalog.buildGoogleTtsVoices(engine.availableGuideVoices()).map { it.toVoiceInfo() }
            is PhononTtsEngine ->
                EngineVoiceCatalog.buildPhononVoices(modelDir).map { it.toVoiceInfo() }
            is NeuTtsMiniEngine ->
                EngineVoiceCatalog.buildNeuTtsVoices(modelDir).map { it.toVoiceInfo() }
            is PokkaTtsEngine ->
                EngineVoiceCatalog.buildPokkaVoices(modelDir).map { it.toVoiceInfo() }
            is Lfm3AudioGgufEngine ->
                EngineVoiceCatalog.buildLfm3Voices().map { it.toVoiceInfo() }
            is ChibiTtsEngine ->
                EngineVoiceCatalog.buildChibiVoices(engine.availableVoiceIds()).map { it.toVoiceInfo() }
            is SerifuTtsEngine ->
                EngineVoiceCatalog.SERIFU_VOICES.map { it.toVoiceInfo() }
            is IrodoriTtsOnnxEngine ->
                EngineVoiceCatalog.IRODORI_CAPTION_VOICES.map { it.toVoiceInfo() }
            is IrodoriCpuNativeEngine ->
                EngineVoiceCatalog.IRODORI_CAPTION_VOICES.map { it.toVoiceInfo() }
            is RemoteIrodoriServerEngine ->
                engine.availableRemoteVoices().ifEmpty {
                    EngineVoiceCatalog.IRODORI_CAPTION_VOICES.map { it.toVoiceInfo() }
                }
            is MockPcmTtsEngine ->
                EngineVoiceCatalog.MOCK_VOICES.map { it.toVoiceInfo() }
            else -> voiceStore.listVoiceInfos()
        }
    }

    private fun applyLiveRoutingVoicesInternal(
        enVoiceId: String?,
        esVoiceId: String?,
    ) {
        serviceScope.launch {
            val engine = activeEngine as? LanguageRoutingTtsEngine ?: return@launch
            if (!engine.isReady) return@launch
            engine.updateNonJaVoices(enVoice = enVoiceId, esVoice = esVoiceId)
            _state.value = _state.value.copy(
                runtimeDiagnostics = engine.runtimeDiagnostics,
            )
        }
    }

    private fun applyLiveVoiceInternal(
        engineId: String,
        voiceId: String,
        styleInstruct: String?,
        vcReferenceVoiceId: String?,
        voiceFilePath: String?,
    ) {
        serviceScope.launch {
            val rootEngine = activeEngine ?: return@launch
            if (!rootEngine.isReady) return@launch
            val targetEngine = when {
                rootEngine is LanguageRoutingTtsEngine && rootEngine.currentJaEngine?.id == engineId ->
                    rootEngine.currentJaEngine
                rootEngine is LanguageRoutingTtsEngine && rootEngine.currentNonJaEngine?.id == engineId ->
                    rootEngine.currentNonJaEngine
                rootEngine.id == engineId -> rootEngine
                else -> null
            } ?: return@launch
            runCatching {
                voiceStore.scanDirectory()
                when (targetEngine) {
                    is GoogleTtsSeedVcEngine -> {
                        targetEngine.setGuideVoice(voiceId)
                        if (vcReferenceVoiceId != null) {
                            val refProfile = if (vcReferenceVoiceId.isBlank()) {
                                VoiceProfile(
                                    id = "self",
                                    displayName = "Self",
                                    language = "ja",
                                    referenceWavPath = null,
                                )
                            } else {
                                voiceStore.findOrNull(vcReferenceVoiceId)
                            }
                            if (refProfile != null) {
                                targetEngine.loadVoiceProfile(refProfile)
                            }
                        }
                    }
                    is PhononTtsEngine -> {
                        val file = voiceFilePath?.let { File(it) }?.takeIf { it.isFile }
                        targetEngine.setActiveVoice(voiceId, file)
                    }
                    is NeuTtsMiniEngine -> {
                        val file = voiceFilePath?.let { File(it) }?.takeIf { it.isFile }
                        targetEngine.setActiveVoice(voiceId, file)
                    }
                    is PokkaTtsEngine -> {
                        val file = voiceFilePath?.let { File(it) }?.takeIf { it.isFile }
                            ?: voiceStore.findOrNull(voiceId)?.referenceWavPath?.takeIf { it.isFile }
                        targetEngine.setActiveVoice(voiceId, file)
                    }
                    is Lfm3AudioGgufEngine -> {
                        targetEngine.setActiveVoice(voiceId)
                    }
                    is ChibiTtsEngine -> {
                        targetEngine.setActiveVoice(voiceId)
                    }
                    is SerifuTtsEngine -> {
                        targetEngine.setActiveVoice(voiceId)
                    }
                    is IrodoriTtsOnnxEngine -> {
                        targetEngine.setActiveVoiceAndStyle(voiceId, styleInstruct)
                    }
                    is IrodoriCpuNativeEngine -> {
                        targetEngine.setActiveVoiceAndStyle(voiceId, styleInstruct)
                    }
                    is RemoteIrodoriServerEngine -> {
                        targetEngine.setActiveVoiceAndStyle(voiceId, styleInstruct)
                    }
                    is MockPcmTtsEngine -> {
                        targetEngine.setActiveVoice(voiceId)
                    }
                    else -> {
                        val profile = voiceStore.findOrNull(voiceId)
                        if (profile != null) {
                            targetEngine.loadVoiceProfile(profile)
                        }
                    }
                }
                val latestDiag = extractDiagnosticsFromEngine(rootEngine).ifBlank {
                    _state.value.runtimeDiagnostics
                }
                _state.value = _state.value.copy(
                    activeVoiceId = if (rootEngine.id == engineId) {
                        voiceId.ifBlank { EngineVoiceCatalog.defaultVoiceIdFor(rootEngine.id) }
                    } else {
                        _state.value.activeVoiceId
                    },
                    runtimeDiagnostics = latestDiag,
                )
            }
        }
    }

    private suspend fun stopApplianceInternal() {
        telemetryJob?.cancel()
        telemetryJob = null
        webSocketServer?.stop()
        webSocketServer = null
        val oldEngine = activeEngine
        if (::sharedEngineHost.isInitialized) {
            sharedEngineHost.detachServerEngine(oldEngine)
            sharedEngineHost.inferenceMutex.withLock {
                liveEngineRef = null
                oldEngine?.release()
                activeEngine = null
            }
        } else {
            liveEngineRef = null
            oldEngine?.release()
            activeEngine = null
        }
        if (::resourceMonitor.isInitialized) {
            resourceMonitor.onServerStopped()
        }
        System.gc()
        releaseWakeLock()
    }

    private fun buildCurrentTelemetrySnapshot(): DeviceTelemetrySnapshot {
        val sample = if (::resourceMonitor.isInitialized && resourceMonitor.state.value.current.timestampMs > 0L) {
            resourceMonitor.state.value.current
        } else {
            watchdog.sample(isSynthesizing = false)
        }
        return DeviceTelemetrySnapshot(
            thermalState = sample.thermalState,
            memoryPssMb = sample.memoryPssMb,
            localAddresses = ThermalMemoryWatchdog.discoverLocalIpv4Addresses(),
            resourceSample = sample,
        )
    }

    private fun acquireWakeLock() {
        if (wakeLock?.isHeld == true) return
        val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "LocalTtsAppliance::ServerWakeLock").apply {
            setReferenceCounted(false)
            acquire()
        }
    }

    private fun releaseWakeLock() {
        runCatching {
            if (wakeLock?.isHeld == true) wakeLock?.release()
        }
        wakeLock = null
    }

    private fun createNotificationChannel() {
        val nm = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            "ローカルTTSサーバー",
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = "USB / Wi-Fi 経由の低遅延音声合成サーバーを常駐稼働させます"
        }
        nm.createNotificationChannel(channel)
    }

    private fun buildNotification(content: String): Notification {
        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setContentTitle("ローカルTTSサーバー")
            .setContentText(content)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setOngoing(true)
            .build()
    }

    private fun startForegroundWithNotification(content: String) {
        val notification = buildNotification(content)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun updateNotification(content: String) {
        val nm = getSystemService(NotificationManager::class.java)
        nm.notify(NOTIFICATION_ID, buildNotification(content))
    }

    companion object {
        const val CHANNEL_ID = "local_tts_server_channel"
        const val NOTIFICATION_ID = 8765
        const val ACTION_START = "com.wearai.localtts.server.START"
        const val ACTION_STOP = "com.wearai.localtts.server.STOP"
        const val EXTRA_ENGINE_ID = "engine_id"
        const val EXTRA_BACKEND = "backend"
        const val EXTRA_IRODORI_VARIANT = "irodori_variant"
        const val EXTRA_PREFER_DISTILLED_DECODER = "prefer_distilled_decoder"
        const val EXTRA_STREAMING_DECODE = "streaming_decode"
        const val EXTRA_VC_ENABLED = "vc_enabled"
        const val EXTRA_VC_PRESERVE_F0 = "vc_preserve_f0"
        const val EXTRA_LAUNCH_PARAMS_JSON = "launch_params_json"
        const val EXTRA_PORT = "port"

        private val paramsCodec = Json {
            ignoreUnknownKeys = true
            encodeDefaults = true
        }

        fun encodeLaunchParams(params: EngineLaunchParams): String = paramsCodec.encodeToString(params)

        @Volatile
        private var liveEngineRef: TtsEngine? = null

        @Volatile
        private var activeServiceRef: TtsForegroundService? = null

        fun currentLiveEngine(): TtsEngine? = liveEngineRef

        /**
         * Updates the active voice on a currently running engine without restarting the server.
         */
        fun applyLiveVoice(
            engineId: String,
            voiceId: String,
            styleInstruct: String? = null,
            vcReferenceVoiceId: String? = null,
            voiceFilePath: String? = null,
        ) {
            activeServiceRef?.applyLiveVoiceInternal(
                engineId = engineId,
                voiceId = voiceId,
                styleInstruct = styleInstruct,
                vcReferenceVoiceId = vcReferenceVoiceId,
                voiceFilePath = voiceFilePath,
            )
        }

        fun applyLiveRoutingVoices(
            enVoiceId: String? = null,
            esVoiceId: String? = null,
        ) {
            activeServiceRef?.applyLiveRoutingVoicesInternal(
                enVoiceId = enVoiceId,
                esVoiceId = esVoiceId,
            )
        }

        private val _state = MutableStateFlow(ServerUiState())
        val state: StateFlow<ServerUiState> = _state.asStateFlow()

        private const val MAX_STARTUP_LOG_ENTRIES = 50
        private const val NOTIFICATION_UPDATE_INTERVAL_MS = 3_000L

        private fun formatStartupLogLine(message: String): String {
            val ts = SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(Date())
            return "[$ts] ${message.trim()}"
        }

        internal fun appendStartupLog(message: String) {
            val cleaned = message.trim()
            if (cleaned.isEmpty()) return
            while (true) {
                val cur = _state.value
                val lastBody = cur.startupLogs.lastOrNull()?.substringAfter("] ", "")
                if (lastBody == cleaned) return
                val updated = (cur.startupLogs + formatStartupLogLine(cleaned)).takeLast(MAX_STARTUP_LOG_ENTRIES)
                if (_state.compareAndSet(cur, cur.copy(startupLogs = updated))) return
            }
        }

        /**
         * Atomically transitions state from [ServerPendingAction.NONE] to [ServerPendingAction.STARTING].
         * Returns `false` if a start or stop transition is already in flight, preventing double-taps.
         */
        fun tryBeginStarting(engineId: String, backend: EngineBackend): Boolean {
            while (true) {
                val cur = _state.value
                if (cur.pendingAction != ServerPendingAction.NONE) return false
                val msg = "初期化中: $engineId (${backend.name})..."
                val updatedLogs = (cur.startupLogs + formatStartupLogLine(msg)).takeLast(MAX_STARTUP_LOG_ENTRIES)
                val next = cur.copy(
                    pendingAction = ServerPendingAction.STARTING,
                    startupLogs = updatedLogs,
                    statusMessage = msg,
                )
                if (_state.compareAndSet(cur, next)) return true
            }
        }

        /**
         * Atomically transitions state from [ServerPendingAction.NONE] to [ServerPendingAction.STOPPING].
         * Returns `false` if a start or stop transition is already in flight, preventing double-taps.
         */
        fun tryBeginStopping(): Boolean {
            while (true) {
                val cur = _state.value
                if (cur.pendingAction != ServerPendingAction.NONE) return false
                val msg = "停止処理中..."
                val updatedLogs = (cur.startupLogs + formatStartupLogLine(msg)).takeLast(MAX_STARTUP_LOG_ENTRIES)
                val next = cur.copy(
                    pendingAction = ServerPendingAction.STOPPING,
                    startupLogs = updatedLogs,
                    statusMessage = msg,
                )
                if (_state.compareAndSet(cur, next)) return true
            }
        }

        fun clearPendingOnLaunchError(errorMessage: String) {
            appendStartupLog(errorMessage)
            _state.value = _state.value.copy(
                pendingAction = ServerPendingAction.NONE,
                statusMessage = errorMessage,
            )
        }

        internal fun resetStateForTests() {
            _state.value = ServerUiState()
        }

        fun buildEndpointSummary(addresses: List<String>, port: Int): String {
            val primary = addresses.firstOrNull()?.substringAfter(":") ?: "0.0.0.0"
            return "ws://$primary:$port${TtsProtocolConstants.WS_STREAM_PATH}"
        }
    }
}
