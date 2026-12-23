package com.wearai.localtts.chibi

import android.content.ComponentCallbacks2
import android.content.Context
import android.os.Debug
import androidx.javascriptengine.IsolateStartupParameters
import androidx.javascriptengine.JavaScriptIsolate
import androidx.javascriptengine.JavaScriptSandbox
import com.google.common.util.concurrent.ListenableFuture
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.Base64
import java.util.Locale
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

data class ChibiAudioSegment(
    val sampleRate: Int,
    val pcm16Le: ByteArray,
    val readerMs: Double = 0.0,
    val ttsMs: Double = 0.0,
)

interface ChibiRuntimeBackend {
    val isLoaded: Boolean
    val availableVoices: List<String>
    val diagnostics: String

    suspend fun initialize(models: ChibiResolvedModels)
    suspend fun splitSentences(text: String): List<String>
    suspend fun synthesizeSentence(sentence: String, voiceId: String, speed: Float): ChibiAudioSegment
    suspend fun close()
}

@Serializable
private data class JsTtsInitResp(
    val voices: List<String> = emptyList(),
    val sampleRate: Int = 24_000,
    val wasmMemoryMb: Double = 0.0,
)

@Serializable
private data class JsReaderInitResp(
    val wordsCount: Int = 0,
    val wasmMemoryMb: Double = 0.0,
)

@Serializable
private data class JsSynthResp(
    val sampleRate: Int = 24_000,
    val pcmBase64: String = "",
    val readerMs: Double = 0.0,
    val ttsMs: Double = 0.0,
)

class V8ChibiWasmBackend(
    private val context: Context,
    private val readerMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
) : ChibiRuntimeBackend {

    private val json = Json { ignoreUnknownKeys = true }
    private val mutex = Mutex()

    @Volatile
    private var sandbox: JavaScriptSandbox? = null

    @Volatile
    private var isolate: JavaScriptIsolate? = null

    @Volatile
    private var _voices: List<String> = ChibiConfig.BUILTIN_VOICES
    override val availableVoices: List<String> get() = _voices

    @Volatile
    private var _diagnostics: String = "待機中 (V8解放済み)"
    override val diagnostics: String get() = _diagnostics

    override val isLoaded: Boolean get() = isolate != null && sandbox != null

    override suspend fun initialize(models: ChibiResolvedModels) = withContext(Dispatchers.IO) {
        mutex.withLock {
            closeInternal()
            if (!JavaScriptSandbox.isSupported()) {
                throw IllegalStateException("Android JavaScriptSandbox (WebView V8) が未対応です。Android System WebView を更新してください。")
            }
            val sb = JavaScriptSandbox.createConnectedInstanceAsync(context.applicationContext).awaitSuspend()
            sandbox = sb
            try {
                if (!sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_PROVIDE_CONSUME_ARRAY_BUFFER) ||
                    !sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_PROMISE_RETURN)
                ) {
                    throw IllegalStateException("Android System WebView が必要な Wasm 転送機能に対応していません。")
                }

                val params = IsolateStartupParameters().apply {
                    if (sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_ISOLATE_MAX_HEAP_SIZE)) {
                        val maxHeap = if (readerMode == ChibiReaderMode.MECARI) {
                            V8_MECARI_MAX_HEAP_BYTES
                        } else {
                            V8_YOMI_MAX_HEAP_BYTES
                        }
                        setMaxHeapSizeBytes(maxHeap)
                    }
                    if (sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_EVALUATE_WITHOUT_TRANSACTION_LIMIT)) {
                        setMaxEvaluationReturnSizeBytes(32 * 1024 * 1024)
                    }
                }
                val iso = sb.createIsolate(params)
                isolate = iso

                iso.evaluateJavaScriptAsync(readAssetText("chibi/chibi_bridge.js")).awaitSuspend()
                iso.evaluateJavaScriptAsync(readAssetText("chibi/frontend.js")).awaitSuspend()
                iso.evaluateJavaScriptAsync(readAssetText("chibi/chibi_tts.js")).awaitSuspend()

                val relaxedSimd = iso.evaluateJavaScriptAsync("__chibiDetectRelaxedSimd()").awaitSuspend() == "true"
                val ttsWasm = if (relaxedSimd) "chibi/chibi_tts_relaxed.wasm" else "chibi/chibi_tts_simd.wasm"
                provideRequiredData(iso, "tts_wasm", readAssetBytes(ttsWasm))
                provideRequiredData(iso, "tts_model", models.ttsFile.readBytes())
                val ttsInit = json.decodeFromString<JsTtsInitResp>(
                    iso.evaluateJavaScriptAsync("__chibiInitTts('tts_wasm', 'tts_model')").awaitSuspend(),
                )

                val readerInit = when (readerMode) {
                    ChibiReaderMode.CHIBI_YOMI -> {
                        val yomiFile = requireNotNull(models.yomiFile) { "chibi-yomi モデルが見つかりません" }
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/chibi_yomi.js")).awaitSuspend()
                        val yomiWasm = if (relaxedSimd) "chibi/chibi_yomi_relaxed.wasm" else "chibi/chibi_yomi_simd.wasm"
                        provideRequiredData(iso, "yomi_wasm", readAssetBytes(yomiWasm))
                        provideRequiredData(iso, "yomi_model", yomiFile.readBytes())
                        val wordsKey = if (models.wordsFile != null && models.wordsFile.isFile && models.wordsFile.canRead()) {
                            provideRequiredData(iso, "yomi_words", models.wordsFile.readBytes())
                            "'yomi_words'"
                        } else {
                            "''"
                        }
                        json.decodeFromString<JsReaderInitResp>(
                            iso.evaluateJavaScriptAsync("__chibiInitYomi('yomi_wasm', 'yomi_model', $wordsKey)").awaitSuspend(),
                        )
                    }

                    ChibiReaderMode.MECARI -> {
                        val mecariFile = requireNotNull(models.mecariFile) { "Google Mecari 辞書 (mecari_prons_pitch.bin.xz) が見つかりません" }
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/layer1.js")).awaitSuspend()
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/mecari_wasm_wrapper.js")).awaitSuspend()
                        provideRequiredData(iso, "mecari_wasm", readAssetBytes("chibi/mecari_wasm_wrapper.wasm"))
                        val keys = provideFileInChunks(iso, "mecari_model", mecariFile, CHUNK_BYTES)
                        val keysJson = json.encodeToString(keys)
                        json.decodeFromString<JsReaderInitResp>(
                            iso.evaluateJavaScriptAsync("__chibiInitMecari('mecari_wasm', ${json.encodeToString(keysJson)})").awaitSuspend(),
                        )
                    }
                }

                _voices = ttsInit.voices.ifEmpty { ChibiConfig.BUILTIN_VOICES }
                val simdTag = if (relaxedSimd) "relaxed-simd" else "simd"
                _diagnostics = "稼働中 (V8/$simdTag | ${readerMode.id}) | ${models.ttsFile.name} | Wasm=${"%.1f".format(ttsInit.wasmMemoryMb + readerInit.wasmMemoryMb)}MB"
            } catch (t: Throwable) {
                closeInternal()
                _diagnostics = "初期化エラー (V8/${readerMode.id}): ${t::class.simpleName}: ${t.message}"
                throw t
            }
        }
    }

    override suspend fun splitSentences(text: String): List<String> = withContext(Dispatchers.IO) {
        mutex.withLock {
            val iso = isolate ?: throw IllegalStateException("Chibi Wasm runtime not loaded")
            val raw = iso.evaluateJavaScriptAsync("__chibiSplitSentences(${json.encodeToString(text)})").awaitSuspend()
            json.decodeFromString<List<String>>(raw)
        }
    }

    override suspend fun synthesizeSentence(
        sentence: String,
        voiceId: String,
        speed: Float,
    ): ChibiAudioSegment = withContext(Dispatchers.IO) {
        mutex.withLock {
            val iso = isolate ?: throw IllegalStateException("Chibi Wasm runtime not loaded")
            val spd = String.format(Locale.US, "%.4f", speed.coerceIn(0.5f, 1.8f))
            val raw = iso.evaluateJavaScriptAsync(
                "__chibiSynthesizeSentence(${json.encodeToString(sentence)}, ${json.encodeToString(voiceId)}, $spd)",
            ).awaitSuspend()
            val resp = json.decodeFromString<JsSynthResp>(raw)
            val pcm = if (resp.pcmBase64.isNotEmpty()) Base64.getDecoder().decode(resp.pcmBase64) else ByteArray(0)
            ChibiAudioSegment(
                sampleRate = resp.sampleRate.takeIf { it > 0 } ?: 24_000,
                pcm16Le = pcm,
                readerMs = resp.readerMs,
                ttsMs = resp.ttsMs,
            )
        }
    }

    override suspend fun close() = withContext(Dispatchers.IO) {
        mutex.withLock {
            closeInternal()
        }
    }

    private fun closeInternal() {
        isolate?.let { runCatching { it.close() } }
        isolate = null
        sandbox?.let { runCatching { it.close() } }
        sandbox = null
        _diagnostics = "待機中 (V8解放済み)"
    }

    private fun provideRequiredData(iso: JavaScriptIsolate, name: String, bytes: ByteArray) {
        try {
            iso.provideNamedData(name, bytes)
        } catch (t: Throwable) {
            throw IllegalStateException("V8 へのデータ転送に失敗しました: $name (${bytes.size} bytes): ${t.message}", t)
        }
    }

    private fun provideFileInChunks(iso: JavaScriptIsolate, prefix: String, file: File, chunkSize: Int): List<String> {
        val keys = ArrayList<String>()
        val buf = ByteArray(chunkSize)
        var idx = 0
        file.inputStream().buffered().use { input ->
            while (true) {
                var filled = 0
                while (filled < chunkSize) {
                    val n = input.read(buf, filled, chunkSize - filled)
                    if (n <= 0) break
                    filled += n
                }
                if (filled <= 0) break
                val key = "${prefix}_$idx"
                provideRequiredData(iso, key, if (filled == chunkSize) buf.copyOf() else buf.copyOf(filled))
                keys.add(key)
                idx++
            }
        }
        return keys
    }

    private fun readAssetText(path: String): String =
        context.assets.open(path).bufferedReader(Charsets.UTF_8).use { it.readText() }

    private fun readAssetBytes(path: String): ByteArray =
        context.assets.open(path).use { it.readBytes() }

    companion object {
        internal const val V8_YOMI_MAX_HEAP_BYTES = 96L * 1024L * 1024L
        internal const val V8_MECARI_MAX_HEAP_BYTES = 512L * 1024L * 1024L
        private const val CHUNK_BYTES = 4 * 1024 * 1024
        private val DIRECT_EXECUTOR = Executor { it.run() }

        private suspend fun <T> ListenableFuture<T>.awaitSuspend(): T =
            suspendCancellableCoroutine { cont ->
                addListener(
                    {
                        try {
                            cont.resume(get())
                        } catch (e: ExecutionException) {
                            cont.resumeWithException(e.cause ?: e)
                        } catch (t: Throwable) {
                            cont.resumeWithException(t)
                        }
                    },
                    DIRECT_EXECUTOR,
                )
                cont.invokeOnCancellation { cancel(true) }
            }
    }
}

class ChibiModelMissingException(message: String) : IllegalStateException(message)

/**
 * Service-process host managing the Chibi-TTS runtime across all 3 selectable chips:
 *  - [ChibiBackendMode.NATIVE_YOMI]: Rust ARM64 JNI (`0 MB V8`, ~48 MB active PSS)
 *  - [ChibiBackendMode.MECARI_V8]: Google Mecari high-accuracy dictionary (V8 + 15s auto-unload)
 *  - [ChibiBackendMode.WASM_YOMI]: V8 Wasm `chibi-yomi` fallback/compatibility mode
 */
class ChibiEngineHost(
    private val context: Context,
    private val backendFactory: (ChibiBackendMode) -> ChibiRuntimeBackend = { mode ->
        when (mode) {
            ChibiBackendMode.NATIVE_YOMI -> if (ChibiNativeBridge.isAvailable()) {
                NativeChibiBackend()
            } else {
                V8ChibiWasmBackend(context, ChibiReaderMode.CHIBI_YOMI)
            }
            ChibiBackendMode.MECARI_V8 -> V8ChibiWasmBackend(context, ChibiReaderMode.MECARI)
            ChibiBackendMode.WASM_YOMI -> V8ChibiWasmBackend(context, ChibiReaderMode.CHIBI_YOMI)
        }
    },
    private val prefs: ChibiPrefs = ChibiPrefs(context),
) {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val synthMutex = Mutex()
    private var activeBackend: ChibiRuntimeBackend? = null
    private var loadedBackendMode: ChibiBackendMode? = null
    private var loadedTtsFilePath: String? = null
    private var fallbackNote: String? = null
    private var idleUnloadJob: Job? = null

    @Volatile
    var lastError: String? = null
        private set

    @Volatile
    var lastSynthSummary: String? = null
        private set

    val isLoaded: Boolean get() = activeBackend?.isLoaded == true
    val diagnostics: String
        get() = buildString {
            append(activeBackend?.diagnostics ?: "待機中 (未ロード)")
            fallbackNote?.let { append(" | ").append(it) }
            lastSynthSummary?.let { append("\n直近合成: ").append(it) }
            lastError?.let { append("\n直近エラー: ").append(it) }
        }
    val availableVoices: List<String> get() = activeBackend?.availableVoices ?: ChibiConfig.BUILTIN_VOICES

    fun recordError(t: Throwable) {
        lastError = "${t::class.simpleName}: ${t.message ?: "(no message)"}"
        publishStatus()
    }

    suspend fun synthesize(
        text: String,
        voiceOverride: String?,
        rateMultiplier: Float,
        config: ChibiConfig,
        cancelFlag: AtomicBoolean,
        onSegment: suspend (ChibiAudioSegment) -> Boolean,
    ) {
        idleUnloadJob?.cancel()
        lastError = null
        var totalPcmBytes = 0
        var totalReaderMs = 0.0
        var totalTtsMs = 0.0
        var sampleRate = 24_000
        try {
            synthMutex.withLock {
                if (cancelFlag.get()) return
                val backend = ensureLoaded(config.backendMode, config.preferredTtsFileName)
                if (cancelFlag.get()) return

                val voices = backend.availableVoices.ifEmpty { ChibiConfig.BUILTIN_VOICES }
                val effectiveVoice = resolveVoiceId(voiceOverride, config.voiceId, voices)
                val effectiveSpeed = (config.speechSpeed * rateMultiplier).coerceIn(0.5f, 1.8f)

                val rawSentences = runCatching { backend.splitSentences(text) }
                    .getOrDefault(listOf(text))
                    .map { it.trim() }
                    .filter { it.isNotEmpty() }
                val sentences = if (rawSentences.isEmpty()) listOf(text.trim()) else rawSentences

                for (sentence in sentences) {
                    if (cancelFlag.get()) break
                    val seg = backend.synthesizeSentence(sentence, effectiveVoice, effectiveSpeed)
                    if (cancelFlag.get()) break
                    if (seg.pcm16Le.isNotEmpty()) {
                        sampleRate = seg.sampleRate
                        totalPcmBytes += seg.pcm16Le.size
                        totalReaderMs += seg.readerMs
                        totalTtsMs += seg.ttsMs
                        val keepGoing = onSegment(seg)
                        if (!keepGoing) break
                    }
                }
            }
            val inferMs = totalReaderMs + totalTtsMs
            val audioSec = totalPcmBytes / (2.0 * sampleRate.coerceAtLeast(1))
            val rtf = if (audioSec > 0.001) (inferMs / 1000.0) / audioSec else 0.0
            lastSynthSummary = "推論 ${"%.0f".format(inferMs)}ms (reader=${"%.0f".format(totalReaderMs)}ms, tts=${"%.0f".format(totalTtsMs)}ms) / 音声 ${"%.2f".format(audioSec)}s (RTF=${"%.3f".format(rtf)})"
            publishStatus()
        } catch (t: Throwable) {
            recordError(t)
            throw t
        }
        scheduleIdleUnload(config.idleUnloadSec)
    }

    private suspend fun ensureLoaded(
        requestedMode: ChibiBackendMode,
        preferredTtsFileName: String,
    ): ChibiRuntimeBackend {
        val dirs = ChibiModelManager.candidateModelDirs(context)
        val directModels = ChibiModelManager.resolveModels(dirs, requestedMode.readerMode, preferredTtsFileName)
        val (effectiveMode, models, note) = if (directModels != null) {
            Triple(requestedMode, directModels, null)
        } else if (requestedMode == ChibiBackendMode.MECARI_V8) {
            val yomiFallback = ChibiModelManager.resolveModels(dirs, ChibiReaderMode.CHIBI_YOMI, preferredTtsFileName)
                ?: throw ChibiModelMissingException("Google Mecari 辞書 (25MB) および chibi-yomi (10MB) が未配置です")
            Triple(ChibiBackendMode.NATIVE_YOMI, yomiFallback, "Mecari未配置のためchibi-yomiへ自動フォールバック")
        } else {
            val mecariFallback = ChibiModelManager.resolveModels(dirs, ChibiReaderMode.MECARI, preferredTtsFileName)
                ?: throw ChibiModelMissingException("chibi-tts / chibi-yomi モデル (約10MB) が未配置です")
            Triple(ChibiBackendMode.MECARI_V8, mecariFallback, "chibi-yomi未配置のためMecariへ自動フォールバック")
        }

        fallbackNote = note
        val targetPath = models.ttsFile.absolutePath
        val existing = activeBackend
        if (existing != null && existing.isLoaded && loadedBackendMode == effectiveMode && loadedTtsFilePath == targetPath) {
            return existing
        }
        if (existing != null && loadedBackendMode != effectiveMode) {
            runCatching { existing.close() }
            activeBackend = null
        }
        val backend = activeBackend ?: backendFactory(effectiveMode).also { activeBackend = it }
        backend.initialize(models)
        loadedBackendMode = effectiveMode
        loadedTtsFilePath = targetPath
        publishStatus()
        return backend
    }

    private fun scheduleIdleUnload(idleSec: Int) {
        idleUnloadJob?.cancel()
        if (idleSec <= 0) return
        idleUnloadJob = scope.launch {
            delay(idleSec * 1_000L)
            synthMutex.withLock {
                activeBackend?.close()
                loadedTtsFilePath = null
                publishStatus()
            }
        }
    }

    fun unloadNowAsync() {
        idleUnloadJob?.cancel()
        scope.launch {
            synthMutex.withLock {
                activeBackend?.close()
                loadedTtsFilePath = null
                fallbackNote = null
                publishStatus()
            }
        }
    }

    fun onTrimMemory(level: Int) {
        if (level >= ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN) {
            unloadNowAsync()
        }
    }

    fun publishStatus() {
        val pssMb = runCatching {
            val mem = Debug.MemoryInfo().also { Debug.getMemoryInfo(it) }
            mem.totalPss / 1024.0
        }.getOrDefault(0.0)
        val backend = activeBackend
        val diagText = buildString {
            append(backend?.diagnostics ?: "待機中 (未ロード)")
            fallbackNote?.let { append(" | ").append(it) }
        }
        prefs.saveStatus(
            ChibiRuntimeStatus(
                diagnostics = diagText,
                loaded = backend?.isLoaded == true,
                availableVoices = backend?.availableVoices?.ifEmpty { ChibiConfig.BUILTIN_VOICES }
                    ?: ChibiConfig.BUILTIN_VOICES,
                servicePssMb = pssMb,
                lastSynthSummary = lastSynthSummary,
                lastError = lastError,
                updatedAtMs = System.currentTimeMillis(),
            ),
        )
    }

    companion object {
        @Volatile
        private var instance: ChibiEngineHost? = null

        fun getInstance(context: Context): ChibiEngineHost =
            instance ?: synchronized(this) {
                instance ?: ChibiEngineHost(context.applicationContext).also { instance = it }
            }

        internal fun resolveVoiceId(
            overrideVoice: String?,
            configuredVoice: String,
            available: List<String>,
        ): String {
            val cleaned = overrideVoice?.trim().orEmpty()
            if (cleaned.isNotEmpty() && cleaned in available) return cleaned
            if (configuredVoice in available) return configuredVoice
            return available.firstOrNull() ?: ChibiConfig.DEFAULT_VOICE_ID
        }
    }
}
