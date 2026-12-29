package com.wearai.localtts.server.systemtts

import android.content.ComponentCallbacks2
import android.content.Context
import com.wearai.localtts.server.engine.AndroidJsEngineChibiBackend
import com.wearai.localtts.server.engine.AndroidJsEngineJapaneseReadingConverter
import com.wearai.localtts.server.engine.AndroidSystemTtsSource
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.LanguageRoutingTtsEngine
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.engine.NativeLlamaCppTtsRuntimeBackend
import com.wearai.localtts.server.engine.NativeNeuTtsRuntimeBackend
import com.wearai.localtts.server.engine.NativePhononRuntimeBackend
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PcmAudioChunk
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import com.wearai.localtts.server.engine.TtsEngine
import com.wearai.localtts.server.engine.VoiceProfile
import com.wearai.localtts.server.service.ResourceMonitor
import com.wearai.localtts.server.service.SystemTtsResourceListener
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.channelFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

enum class SystemTtsRuntimeStatus(val label: String) {
    IDLE("待機中 (未ロード)"),
    LOADING("エンジン読み込み中..."),
    READY_SHARED("準備完了 (サーバー共有中)"),
    READY_ONDEMAND("準備完了 (常駐ウォーム)"),
    ERROR("エラー"),
}

data class SystemTtsRuntimeState(
    val status: SystemTtsRuntimeStatus = SystemTtsRuntimeStatus.IDLE,
    val activeEngineId: String = "",
    val activeVoiceId: String = "",
    val compactTag: String = "",
    val isAutoDetected: Boolean = true,
    val hasExplicitConfig: Boolean = false,
    val idleUnloadTimeoutMs: Long = IdleUnloadOption.NEVER.timeoutMs,
    val hasOnDemandLoadedEngine: Boolean = false,
    val lastErrorMessage: String = "",
    val lastNote: String = "",
    val utteranceCount: Long = 0L,
    val lastTtfaMs: Long? = null,
    val lastSynthesizedAtMs: Long = 0L,
)

class SystemTtsModelMissingException(message: String) : IllegalStateException(message)

/**
 * Coordinates engine ownership and inference serialization between:
 *  - [com.wearai.localtts.server.service.TtsForegroundService] (WebSocket server)
 *  - [LocalTtsSystemService] (Android system `TextToSpeechService`)
 *
 * Guarantees:
 *  - If the WebSocket server is already running with the same engine & parameters,
 *    System TTS reuses that live engine with zero extra RAM or reload delay.
 *  - Concurrent inference between WebSocket and System TTS is serialized via [inferenceMutex].
 *  - If the WebSocket server is stopped (or running a different engine), System TTS lazy-loads
 *    its configured engine on demand and keeps it warm (releasing on Android memory pressure
 *    via [onTrimMemory], optional idle timeout, or manual release).
 */
class SharedTtsEngineHost(
    private val engineRegistry: EngineRegistry,
    private val modelDirResolver: (engineId: String) -> File?,
    private val gpuCacheDirProvider: () -> File?,
    private val voiceStoreProvider: () -> VoiceProfileStore,
    private val configResolver: () -> ResolvedSystemTtsConfig?,
    private val hasExplicitConfigProvider: () -> Boolean,
    private val idleTimeoutProvider: () -> Long,
    private val scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.IO),
    private val resourceListener: SystemTtsResourceListener? = null,
) {
    /**
     * Shared across [com.wearai.localtts.server.net.SynthesisScheduler] and [LocalTtsSystemService]
     * so non-reentrant ONNX/native/V8 sessions never execute two utterances concurrently.
     */
    val inferenceMutex: Mutex = Mutex()

    private val lifecycleMutex: Mutex = Mutex()

    @Volatile
    private var serverEngine: TtsEngine? = null

    @Volatile
    private var serverParams: EngineLaunchParams? = null

    @Volatile
    private var onDemandEngine: TtsEngine? = null

    @Volatile
    private var onDemandParams: EngineLaunchParams? = null

    private var idleUnloadJob: Job? = null

    private val _state = MutableStateFlow(SystemTtsRuntimeState())
    val state: StateFlow<SystemTtsRuntimeState> = _state.asStateFlow()

    init {
        refreshConfiguredState()
    }

    /**
     * Refreshes UI-visible metadata from persisted/auto-detected configuration without
     * triggering any model load.
     */
    fun refreshConfiguredState() {
        val resolved = runCatching { configResolver() }.getOrNull()
        val explicit = runCatching { hasExplicitConfigProvider() }.getOrDefault(false)
        val idleMs = runCatching { idleTimeoutProvider() }.getOrDefault(IdleUnloadOption.NEVER.timeoutMs)
        val cur = _state.value

        val srv = serverEngine
        val srvParams = serverParams
        val od = onDemandEngine
        val odParams = onDemandParams

        val resolvedNoVoice = resolved?.launchParams?.withoutVoiceSelection()
        val status = when {
            cur.status == SystemTtsRuntimeStatus.LOADING -> SystemTtsRuntimeStatus.LOADING
            srv != null && srv.isReady && srvParams?.withoutVoiceSelection() == resolvedNoVoice ->
                SystemTtsRuntimeStatus.READY_SHARED
            od != null && od.isReady && odParams?.withoutVoiceSelection() == resolvedNoVoice ->
                SystemTtsRuntimeStatus.READY_ONDEMAND
            cur.status == SystemTtsRuntimeStatus.ERROR && cur.activeEngineId == resolved?.launchParams?.engineId ->
                SystemTtsRuntimeStatus.ERROR
            else -> SystemTtsRuntimeStatus.IDLE
        }

        _state.value = cur.copy(
            status = status,
            activeEngineId = resolved?.launchParams?.engineId.orEmpty(),
            activeVoiceId = resolved?.launchParams?.selectedVoiceId.orEmpty(),
            compactTag = resolved?.launchParams?.compactTag().orEmpty(),
            isAutoDetected = resolved?.isAutoDetected ?: !explicit,
            hasExplicitConfig = explicit,
            idleUnloadTimeoutMs = idleMs,
            hasOnDemandLoadedEngine = od != null && od.isReady,
        )
    }

    /**
     * Called by [com.wearai.localtts.server.service.TtsForegroundService] when its live engine starts.
     * If an identical on-demand engine was previously loaded, releases the duplicate to reclaim RAM.
     */
    fun attachServerEngine(engine: TtsEngine, params: EngineLaunchParams) {
        scope.launch {
            lifecycleMutex.withLock {
                serverEngine = engine
                serverParams = params
                if (onDemandEngine != null && onDemandParams?.withoutVoiceSelection() == params.withoutVoiceSelection()) {
                    releaseOnDemandLocked("WebSocket サーバーの稼働中エンジンへ統合しました")
                }
                refreshConfiguredState()
            }
        }
    }

    fun detachServerEngine(engine: TtsEngine? = null) {
        scope.launch {
            lifecycleMutex.withLock {
                if (engine == null || serverEngine === engine) {
                    serverEngine = null
                    serverParams = null
                }
                refreshConfiguredState()
            }
        }
    }

    /**
     * Notifies the host that persisted System TTS parameters or idle timeout changed from the UI.
     * If the loaded on-demand engine no longer matches, releases it so the next utterance loads
     * the new engine/parameters cleanly.
     */
    fun onConfigChanged(note: String = "") {
        scope.launch {
            lifecycleMutex.withLock {
                val resolved = runCatching { configResolver() }.getOrNull()
                val od = onDemandEngine
                val odParams = onDemandParams
                if (od != null && odParams?.withoutVoiceSelection() != resolved?.launchParams?.withoutVoiceSelection()) {
                    releaseOnDemandLocked("設定変更に伴い旧エンジンを解放しました")
                } else if (od != null && resolved != null) {
                    rescheduleIdleUnloadLocked()
                }
                _state.value = _state.value.copy(
                    lastErrorMessage = "",
                    lastNote = note.ifBlank { _state.value.lastNote },
                    status = if (_state.value.status == SystemTtsRuntimeStatus.ERROR) {
                        SystemTtsRuntimeStatus.IDLE
                    } else {
                        _state.value.status
                    },
                )
                refreshConfiguredState()
            }
        }
    }

    /**
     * Live-switches EN/ES routing voices on a currently loaded on-demand routing engine.
     */
    fun applyLiveRoutingVoicesIfLoaded(
        enVoiceId: String? = null,
        esVoiceId: String? = null,
    ) {
        scope.launch {
            lifecycleMutex.withLock {
                val engine = onDemandEngine as? LanguageRoutingTtsEngine
                if (engine != null && engine.isReady) {
                    inferenceMutex.withLock {
                        engine.updateNonJaVoices(enVoice = enVoiceId, esVoice = esVoiceId)
                    }
                }
                refreshConfiguredState()
            }
        }
    }

    /**
     * Live-switches voice on a currently loaded on-demand engine without reloading model weights.
     */
    fun applyLiveVoiceIfLoaded(
        engineId: String,
        voiceId: String,
        styleInstruct: String? = null,
        vcReferenceVoiceId: String? = null,
        voiceFilePath: String? = null,
    ) {
        scope.launch {
            lifecycleMutex.withLock {
                val rootEngine = onDemandEngine
                val targetEngine = when {
                    rootEngine == null || !rootEngine.isReady -> null
                    rootEngine is LanguageRoutingTtsEngine && rootEngine.currentJaEngine?.id == engineId ->
                        rootEngine.currentJaEngine
                    rootEngine is LanguageRoutingTtsEngine && rootEngine.currentNonJaEngine?.id == engineId ->
                        rootEngine.currentNonJaEngine
                    rootEngine.id == engineId -> rootEngine
                    else -> null
                }
                if (targetEngine != null) {
                    inferenceMutex.withLock {
                        runCatching {
                            applyVoiceToEngine(
                                engine = targetEngine,
                                voiceId = voiceId,
                                styleInstruct = styleInstruct,
                                vcReferenceVoiceId = vcReferenceVoiceId,
                                voiceFilePath = voiceFilePath,
                                voiceStore = voiceStoreProvider(),
                            )
                        }
                    }
                }
                refreshConfiguredState()
            }
        }
    }

    /**
     * Manually or automatically releases the on-demand engine (never touches the WebSocket
     * server's engine owned by `TtsForegroundService`).
     */
    fun releaseOnDemandEngineAsync(reason: String = "手動でメモリを解放しました"): Job =
        scope.launch {
            releaseOnDemandEngine(reason)
        }

    suspend fun releaseOnDemandEngine(reason: String = "メモリを解放しました") {
        lifecycleMutex.withLock {
            inferenceMutex.withLock {
                releaseOnDemandLocked(reason)
            }
            refreshConfiguredState()
        }
    }

    /**
     * Handles Android [ComponentCallbacks2.onTrimMemory] notifications.
     * Deliberately ignores [ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN] (20) so switching
     * from our UI to another app keeps the TTS engine warm, and releases the on-demand
     * engine only under genuine system memory pressure.
     */
    fun onTrimMemory(level: Int) {
        if (!shouldReleaseOnTrimMemory(level)) return
        if (onDemandEngine == null) return
        releaseOnDemandEngineAsync("OSメモリ逼迫通知 (level=$level) により自動解放しました")
    }

    /**
     * Streams PCM16LE audio chunks for a single System TTS utterance/segment.
     * Automatically shares the running server engine if compatible, otherwise lazy-loads
     * the configured engine on demand.
     */
    fun synthesize(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = channelFlow {
        val resolved = configResolver()
            ?: run {
                val msg = "利用可能なTTSモデルが見つかりません。モデル管理画面からダウンロードしてください（自動検出順: ${AutoDetectEngineSelector.AUTO_DETECT_PRIORITY_LABEL}）。"
                recordError(engineId = "", message = msg)
                throw SystemTtsModelMissingException(msg)
            }

        val targetParams = resolved.launchParams
        val t0 = System.nanoTime()
        var ttfaRecorded = false

        val (engine, isShared) = acquireEngineFor(resolved, cancelFlag)
        if (cancelFlag.get()) return@channelFlow

        var effectiveRequest = request
        val resolvedVoiceId = request.voiceId.trim().takeIf {
            it.isNotEmpty() && !it.equals("default", ignoreCase = true)
        } ?: targetParams.selectedVoiceId.ifBlank { EngineVoiceCatalog.defaultVoiceIdFor(engine.id) }

        val resolvedStyle = request.styleInstruct?.takeIf { it.isNotBlank() } ?: when (engine.id) {
            IrodoriTtsOnnxEngine.ENGINE_ID,
            IrodoriCpuNativeEngine.ENGINE_ID,
            RemoteIrodoriServerEngine.ENGINE_ID,
            -> EngineVoiceCatalog.resolveIrodoriCaption(resolvedVoiceId, targetParams.customVoicePrompt)
            else -> null
        }

        effectiveRequest = request.copy(
            voiceId = resolvedVoiceId,
            styleInstruct = resolvedStyle,
        )

        var usedOnDemand = !isShared
        inferenceMutex.withLock {
            cancelIdleUnloadTimer()
            if (cancelFlag.get()) return@withLock
            if (!engine.isReady) {
                val msg = "TTSエンジン '${engine.id}' が未準備状態です"
                recordError(engine.id, msg)
                throw IllegalStateException(msg)
            }
            resourceListener?.onSystemTtsSynthesisStateChanged(
                active = true,
                engineId = engine.id,
                uttId = effectiveRequest.uttId,
            )
            try {
                engine.synthesizeStream(effectiveRequest, cancelFlag).collect { chunk ->
                    if (cancelFlag.get()) return@collect
                    if (!ttfaRecorded && chunk.pcmBytes.isNotEmpty()) {
                        ttfaRecorded = true
                        val ttfaMs = ((System.nanoTime() - t0) / 1_000_000L).coerceAtLeast(0L)
                        _state.value = _state.value.copy(
                            lastTtfaMs = ttfaMs,
                            lastSynthesizedAtMs = System.currentTimeMillis(),
                            utteranceCount = _state.value.utteranceCount + 1L,
                            lastErrorMessage = "",
                        )
                    }
                    send(chunk)
                }
            } catch (t: Throwable) {
                if (!cancelFlag.get()) {
                    val msg = formatFriendlyError(engine.id, t)
                    recordError(engine.id, msg)
                    throw t
                }
            } finally {
                resourceListener?.onSystemTtsSynthesisStateChanged(
                    active = false,
                    engineId = engine.id,
                    uttId = effectiveRequest.uttId,
                )
                if (usedOnDemand) {
                    lifecycleMutex.withLock {
                        rescheduleIdleUnloadLocked()
                    }
                }
            }
        }
    }

    private suspend fun acquireEngineFor(
        resolved: ResolvedSystemTtsConfig,
        cancelFlag: AtomicBoolean,
    ): Pair<TtsEngine, Boolean> = lifecycleMutex.withLock {
        val targetParams = resolved.launchParams
        val targetNoVoice = targetParams.withoutVoiceSelection()

        // 1. Reuse live WebSocket server engine if running with matching config
        val srv = serverEngine
        if (srv != null && srv.isReady && serverParams?.withoutVoiceSelection() == targetNoVoice) {
            _state.value = _state.value.copy(
                status = SystemTtsRuntimeStatus.READY_SHARED,
                activeEngineId = srv.id,
                activeVoiceId = targetParams.selectedVoiceId,
                compactTag = targetParams.compactTag(),
                isAutoDetected = resolved.isAutoDetected,
                hasExplicitConfig = hasExplicitConfigProvider(),
                idleUnloadTimeoutMs = idleTimeoutProvider(),
                hasOnDemandLoadedEngine = onDemandEngine?.isReady == true,
                lastErrorMessage = "",
            )
            return@withLock srv to true
        }

        // 2. Reuse already-warm on-demand engine if matching config
        val od = onDemandEngine
        if (od != null && od.isReady && onDemandParams?.withoutVoiceSelection() == targetNoVoice) {
            cancelIdleUnloadTimer()
            _state.value = _state.value.copy(
                status = SystemTtsRuntimeStatus.READY_ONDEMAND,
                activeEngineId = od.id,
                activeVoiceId = targetParams.selectedVoiceId,
                compactTag = targetParams.compactTag(),
                isAutoDetected = resolved.isAutoDetected,
                hasExplicitConfig = hasExplicitConfigProvider(),
                idleUnloadTimeoutMs = idleTimeoutProvider(),
                hasOnDemandLoadedEngine = true,
                lastErrorMessage = "",
            )
            return@withLock od to false
        }

        if (cancelFlag.get()) {
            throw kotlinx.coroutines.CancellationException("Cancelled before engine init")
        }

        // 3. Lazy-load on-demand engine (strictly using the configured engine; never silent fallback)
        inferenceMutex.withLock {
            releaseOnDemandLocked("エンジン切替のため旧インスタンスを解放しました")
            resourceListener?.onSystemTtsLoading(targetParams)
            _state.value = _state.value.copy(
                status = SystemTtsRuntimeStatus.LOADING,
                activeEngineId = targetParams.engineId,
                activeVoiceId = targetParams.selectedVoiceId,
                compactTag = targetParams.compactTag(),
                isAutoDetected = resolved.isAutoDetected,
                hasExplicitConfig = hasExplicitConfigProvider(),
                idleUnloadTimeoutMs = idleTimeoutProvider(),
                lastErrorMessage = "",
                lastNote = "オンデマンド初期化中: ${targetParams.engineId}...",
            )

            var candidate: TtsEngine? = null
            try {
                val voiceStore = voiceStoreProvider().apply { scanDirectory() }
                val engine: TtsEngine = if (targetParams.multilingualRoutingEnabled) {
                    LanguageRoutingTtsEngine(
                        jaEngineId = targetParams.engineId,
                        nonJaEngineId = targetParams.nonJaEngineId,
                        engineFactory = { id -> engineRegistry.create(id) },
                        modelDirResolver = { id -> modelDirResolver(id) },
                        onSubEngineInitialized = { subEngine, _, isJaPrimary ->
                            if (isJaPrimary) {
                                applyInitialVoice(subEngine, targetParams, voiceStore)
                            } else {
                                applyInitialNonJaVoice(subEngine, targetParams, voiceStore)
                            }
                        },
                    )
                } else {
                    engineRegistry.create(targetParams.engineId)
                }
                candidate = engine
                val modelDir = modelDirResolver(targetParams.engineId)
                val cacheDir = gpuCacheDirProvider()?.apply { mkdirs() }
                engine.initialize(
                    modelDir = modelDir,
                    config = targetParams.toRuntimeConfig(gpuCacheDir = cacheDir),
                )
                if (engine !is LanguageRoutingTtsEngine) {
                    applyInitialVoice(engine, targetParams, voiceStore)
                }

                onDemandEngine = engine
                onDemandParams = targetParams
                candidate = null

                resourceListener?.onSystemTtsReadyOnDemand(
                    engineId = engine.id,
                    params = targetParams,
                    diagnostics = extractEngineDiagnostics(engine),
                )

                _state.value = _state.value.copy(
                    status = SystemTtsRuntimeStatus.READY_ONDEMAND,
                    activeEngineId = engine.id,
                    activeVoiceId = targetParams.selectedVoiceId,
                    compactTag = targetParams.compactTag(),
                    isAutoDetected = resolved.isAutoDetected,
                    hasExplicitConfig = hasExplicitConfigProvider(),
                    idleUnloadTimeoutMs = idleTimeoutProvider(),
                    hasOnDemandLoadedEngine = true,
                    lastErrorMessage = "",
                    lastNote = "オンデマンド起動完了 (${targetParams.compactTag()})",
                )
                return@withLock engine to false
            } catch (t: Throwable) {
                runCatching { candidate?.release() }
                resourceListener?.onSystemTtsReleased()
                val friendly = formatFriendlyError(targetParams.engineId, t)
                recordError(targetParams.engineId, friendly)
                if (isModelMissingError(t)) {
                    throw SystemTtsModelMissingException(friendly)
                }
                throw t
            }
        }
    }

    private suspend fun releaseOnDemandLocked(reason: String) {
        cancelIdleUnloadTimer()
        val old = onDemandEngine
        onDemandEngine = null
        onDemandParams = null
        if (old != null) {
            runCatching { old.release() }
            System.gc()
            resourceListener?.onSystemTtsReleased()
            _state.value = _state.value.copy(
                hasOnDemandLoadedEngine = false,
                lastNote = reason,
            )
        }
    }

    private fun cancelIdleUnloadTimer() {
        idleUnloadJob?.cancel()
        idleUnloadJob = null
    }

    private fun rescheduleIdleUnloadLocked() {
        cancelIdleUnloadTimer()
        val timeoutMs = runCatching { idleTimeoutProvider() }.getOrDefault(0L)
        if (timeoutMs <= 0L || onDemandEngine == null) return
        idleUnloadJob = scope.launch {
            delay(timeoutMs)
            releaseOnDemandEngine("アイドル時間 (${timeoutMs / 60_000L}分) 経過により自動解放しました")
        }
    }

    private fun recordError(engineId: String, message: String) {
        _state.value = _state.value.copy(
            status = SystemTtsRuntimeStatus.ERROR,
            activeEngineId = engineId.ifBlank { _state.value.activeEngineId },
            lastErrorMessage = message,
            lastNote = message,
        )
    }

    private fun formatFriendlyError(engineId: String, t: Throwable): String {
        val raw = t.message ?: t::class.simpleName.orEmpty()
        return when {
            raw.contains("modelDir is required", ignoreCase = true) ||
                raw.contains("見つかりません") ||
                raw.contains("No .gguf", ignoreCase = true) ->
                "モデル未配置 ($engineId): $raw"
            raw.contains("is not packaged", ignoreCase = true) ||
                raw.contains("JNI", ignoreCase = true) ->
                "ネイティブライブラリ未同梱 ($engineId): $raw"
            else -> "$engineId エラー: $raw"
        }
    }

    private fun isModelMissingError(t: Throwable): Boolean {
        if (t is SystemTtsModelMissingException) return true
        val raw = t.message.orEmpty()
        return raw.contains("modelDir is required", ignoreCase = true) ||
            raw.contains("見つかりません") ||
            raw.contains("No .gguf", ignoreCase = true)
    }

    fun close() {
        cancelIdleUnloadTimer()
        scope.cancel()
    }

    companion object {
        @Volatile
        private var singleton: SharedTtsEngineHost? = null

        /**
         * Returns `true` only for genuine memory pressure trim levels, excluding
         * [ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN] (20) so normal app switching keeps
         * the TTS engine warm in memory.
         */
        @Suppress("DEPRECATION")
        fun shouldReleaseOnTrimMemory(level: Int): Boolean =
            level == ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
                level >= ComponentCallbacks2.TRIM_MEMORY_MODERATE

        fun getInstance(context: Context): SharedTtsEngineHost {
            val existing = singleton
            if (existing != null) return existing
            return synchronized(this) {
                singleton ?: createDefaultHost(context.applicationContext).also { singleton = it }
            }
        }

        private fun createDefaultHost(appContext: Context): SharedTtsEngineHost {
            com.wearai.localtts.server.engine.IrodoriV5TokenSplits.ensureLoaded(appContext)
            val prefs = SystemTtsPreferences(appContext)
            val registry = EngineRegistry(
                guideTtsFactory = { AndroidSystemTtsSource(appContext) },
                phononBackendFactory = { NativePhononRuntimeBackend(appContext) },
                neuTtsBackendFactory = { NativeNeuTtsRuntimeBackend(appContext) },
                llamaCppBackendFactory = { NativeLlamaCppTtsRuntimeBackend(appContext) },
                chibiBackendFactory = { AndroidJsEngineChibiBackend(appContext) },
                qwen3ReadingConverterFactory = { AndroidJsEngineJapaneseReadingConverter(appContext) },
            )
            return SharedTtsEngineHost(
                engineRegistry = registry,
                modelDirResolver = { engineId ->
                    val internalDir = File(appContext.filesDir, "models/$engineId")
                    val externalDir = appContext.getExternalFilesDir(null)?.let { File(it, "models/$engineId") }
                    when {
                        internalDir.isDirectory && (internalDir.list()?.isNotEmpty() == true) -> internalDir
                        externalDir != null && externalDir.isDirectory && (externalDir.list()?.isNotEmpty() == true) -> externalDir
                        internalDir.isDirectory -> internalDir
                        externalDir != null && externalDir.isDirectory -> externalDir
                        else -> null
                    }
                },
                gpuCacheDirProvider = { File(appContext.filesDir, "runtime_cache") },
                voiceStoreProvider = {
                    val internalVoices = File(appContext.filesDir, "voices").apply { mkdirs() }
                    val externalVoices = appContext.getExternalFilesDir(null)?.let { File(it, "voices").apply { mkdirs() } }
                    VoiceProfileStore(
                        voicesDir = internalVoices,
                        extraVoicesDirs = listOfNotNull(externalVoices),
                    )
                },
                configResolver = { prefs.resolveEffectiveConfig() },
                hasExplicitConfigProvider = { prefs.hasExplicitConfig() },
                idleTimeoutProvider = { prefs.loadIdleUnloadTimeoutMs() },
                resourceListener = ResourceMonitor.getInstance(appContext),
            )
        }

        private fun extractEngineDiagnostics(engine: TtsEngine): String = when (engine) {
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

        internal suspend fun applyInitialNonJaVoice(
            engine: TtsEngine,
            params: EngineLaunchParams,
            voiceStore: VoiceProfileStore,
        ) {
            val initialEn = params.routingEnVoiceId.ifBlank {
                LanguageRoutingTtsEngine.defaultVoiceFor(engine.id, "en")
            }
            applyVoiceToEngine(
                engine = engine,
                voiceId = if (engine is GoogleTtsSeedVcEngine) EngineVoiceCatalog.AUTO_VOICE_ID else initialEn,
                styleInstruct = null,
                vcReferenceVoiceId = if (engine is GoogleTtsSeedVcEngine) params.vcReferenceVoiceId else null,
                voiceFilePath = null,
                voiceStore = voiceStore,
            )
        }

        internal suspend fun applyInitialVoice(
            engine: TtsEngine,
            params: EngineLaunchParams,
            voiceStore: VoiceProfileStore,
        ) {
            val styleInstruct = when (engine) {
                is IrodoriTtsOnnxEngine,
                is IrodoriCpuNativeEngine,
                is RemoteIrodoriServerEngine,
                -> EngineVoiceCatalog.resolveIrodoriCaption(params.selectedVoiceId, params.customVoicePrompt)
                else -> null
            }
            applyVoiceToEngine(
                engine = engine,
                voiceId = params.selectedVoiceId,
                styleInstruct = styleInstruct,
                vcReferenceVoiceId = if (engine is GoogleTtsSeedVcEngine) params.vcReferenceVoiceId else null,
                voiceFilePath = null,
                voiceStore = voiceStore,
            )
        }

        internal suspend fun applyVoiceToEngine(
            engine: TtsEngine,
            voiceId: String,
            styleInstruct: String?,
            vcReferenceVoiceId: String?,
            voiceFilePath: String?,
            voiceStore: VoiceProfileStore,
        ) {
            when (engine) {
                is GoogleTtsSeedVcEngine -> {
                    engine.setGuideVoice(voiceId)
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
                            engine.loadVoiceProfile(refProfile)
                        }
                    }
                }
                is PhononTtsEngine -> {
                    if (voiceId.isNotBlank()) {
                        val file = voiceFilePath?.let { File(it) }?.takeIf { it.isFile }
                        engine.setActiveVoice(voiceId, file)
                    }
                }
                is NeuTtsMiniEngine -> {
                    if (voiceId.isNotBlank()) {
                        val file = voiceFilePath?.let { File(it) }?.takeIf { it.isFile }
                        engine.setActiveVoice(voiceId, file)
                    }
                }
                is PokkaTtsEngine -> {
                    if (voiceId.isNotBlank()) {
                        val file = voiceFilePath?.let { File(it) }?.takeIf { it.isFile }
                            ?: voiceStore.findOrNull(voiceId)?.referenceWavPath?.takeIf { it.isFile }
                        engine.setActiveVoice(voiceId, file)
                    }
                }
                is Lfm3AudioGgufEngine -> {
                    if (voiceId.isNotBlank()) {
                        engine.setActiveVoice(voiceId)
                    }
                }
                is ChibiTtsEngine -> {
                    if (voiceId.isNotBlank()) {
                        engine.setActiveVoice(voiceId)
                    }
                }
                is SerifuTtsEngine -> {
                    if (voiceId.isNotBlank()) {
                        engine.setActiveVoice(voiceId)
                    }
                }
                is IrodoriTtsOnnxEngine -> {
                    engine.setActiveVoiceAndStyle(voiceId, styleInstruct)
                }
                is IrodoriCpuNativeEngine -> {
                    engine.setActiveVoiceAndStyle(voiceId, styleInstruct)
                }
                is RemoteIrodoriServerEngine -> {
                    engine.setActiveVoiceAndStyle(voiceId, styleInstruct)
                }
                is MockPcmTtsEngine -> {
                    if (voiceId.isNotBlank()) {
                        engine.setActiveVoice(voiceId)
                    }
                }
                else -> {
                    val voiceProfile = voiceId.takeIf { it.isNotBlank() }
                        ?.let { voiceStore.findOrNull(it) }
                        ?: voiceStore.get("default")
                    if (!engine.capabilities.requiresReferenceAudio || voiceProfile.referenceWavPath != null) {
                        engine.loadVoiceProfile(voiceProfile)
                    }
                }
            }
        }
    }
}
