package com.wearai.localtts.server.engine

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * Available `bgub/pokka` quantized bundles.
 */
@Serializable
enum class PokkaModelVariant(
    val id: String,
    val displayName: String,
    val hfSubdir: String,
    val approxSizeLabel: String,
    val languageCount: Int,
    val supportsVoiceCloning: Boolean,
) {
    MINI_Q8(
        id = "pokka-mini-q8",
        displayName = "Pokka Mini 1.1 Q8 (91M・15言語)",
        hfSubdir = "pokka-mini-q8",
        approxSizeLabel = "約162MB",
        languageCount = 15,
        supportsVoiceCloning = true,
    ),
    FLAGSHIP_Q8(
        id = "pokka-q8",
        displayName = "Pokka 1.1 Q8 (421M・25言語)",
        hfSubdir = "pokka-q8",
        approxSizeLabel = "約497MB",
        languageCount = 25,
        supportsVoiceCloning = true,
    ),
    MINI_WEB(
        id = "pokka-mini-web",
        displayName = "Pokka Mini 1.1 Web (91M・省容量)",
        hfSubdir = "pokka-mini-web",
        approxSizeLabel = "約143MB",
        languageCount = 15,
        supportsVoiceCloning = false,
    );

    companion object {
        fun fromId(id: String): PokkaModelVariant =
            entries.firstOrNull { it.id.equals(id.trim(), ignoreCase = true) } ?: MINI_Q8
    }
}

data class PokkaVoiceSpec(
    val id: String,
    val displayName: String,
    val language: String,
    val locale: String,
    val variety: String = "",
    val gender: String = "",
    val description: String = "",
    val flagshipOnly: Boolean = false,
)

/**
 * Low-level JNI bridge to `liblocaltts_pokka_jni.so` (wrapping Rust `libpokka_ffi.so` /
 * `bgub/pokka` `pokka-core` ARM64 NEON + DotProd Q8 streaming runtime).
 */
internal object PokkaNativeBridge {
    @Volatile
    var isNativeLoaded: Boolean = false
        private set

    init {
        isNativeLoaded = try {
            System.loadLibrary("localtts_pokka_jni")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    fun interface FloatChunkCallback {
        /**
         * Invoked from native Rust thread for each trimmed 24 kHz mono float32 audio chunk.
         * Returning false immediately aborts generation (barge-in cancel).
         */
        fun onAudio(samples: FloatArray): Boolean
    }

    external fun nativeIsPokkaLinked(): Boolean
    external fun nativeVersion(): String
    external fun nativeInit(modelDir: String, cpuThreads: Int): Long
    external fun nativeLastError(handle: Long): String
    external fun nativeSampleRate(handle: Long): Int
    external fun nativeModelVersion(handle: Long): String
    external fun nativeHasMimiEncoder(handle: Long): Boolean
    external fun nativeVoicesJson(handle: Long): String
    external fun nativeAddVoiceSafetensors(handle: Long, voiceId: String, safetensorsPath: String): Boolean
    external fun nativeEncodeVoiceWav(
        handle: Long,
        voiceId: String,
        wavPath: String,
        outSafetensorsPath: String,
    ): Boolean
    external fun nativeSpeakStream(
        handle: Long,
        text: String,
        jaReading: String,
        lang: String,
        variety: String,
        voiceId: String,
        temp: Float,
        chunkFrames: Int,
        seed: Long,
        callback: FloatChunkCallback,
    ): Int
    external fun nativeRelease(handle: Long)
}

/**
 * Abstraction over the Pokka native runtime so [PokkaTtsEngine] can be unit-tested on JVM
 * without Android native libraries.
 */
interface PokkaRuntimeBackend {
    val sampleRate: Int
    val diagnostics: String
    val hasMimiEncoder: Boolean

    fun load(bundleDir: File, cpuThreads: Int)
    fun listVoices(): List<String> = emptyList()
    fun registerVoiceSafetensors(voiceId: String, safetensorsFile: File): Boolean
    fun encodeVoiceWav(voiceId: String, wavFile: File, outSafetensorsFile: File): Boolean
    fun speakStream(
        text: String,
        jaReading: String,
        language: String,
        variety: String,
        voiceId: String,
        temperature: Float,
        chunkFrames: Int,
        seed: Long,
        onFloatChunk: (FloatArray) -> Boolean,
    )
    fun close()
}

/**
 * Production Pokka ARM64 CPU (NEON + DotProd `sdot`) runtime backed by `liblocaltts_pokka_jni.so`
 * and `libpokka_ffi.so`.
 */
class NativePokkaRuntimeBackend : PokkaRuntimeBackend {

    private val json = Json { ignoreUnknownKeys = true }

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var _sampleRate: Int = PokkaTtsEngine.NATIVE_SAMPLE_RATE
    override val sampleRate: Int get() = _sampleRate

    @Volatile
    private var _hasMimiEncoder: Boolean = false
    override val hasMimiEncoder: Boolean get() = _hasMimiEncoder

    @Volatile
    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    override fun load(bundleDir: File, cpuThreads: Int) {
        close()
        require(PokkaNativeBridge.isNativeLoaded && PokkaNativeBridge.nativeIsPokkaLinked()) {
            "Pokka native runtime is not linked in this APK. " +
                "Run server-app/scripts/build_pokka_android.sh (or .ps1) and rebuild with -PlocalTtsEnablePokka=true."
        }
        val threads = cpuThreads.coerceIn(1, 12)
        val handle = PokkaNativeBridge.nativeInit(bundleDir.absolutePath, threads)
        if (handle == 0L) {
            val err = PokkaNativeBridge.nativeLastError(0L)
            error("Failed to initialize Pokka runtime from ${bundleDir.absolutePath}: $err")
        }
        nativeHandle = handle
        _sampleRate = PokkaNativeBridge.nativeSampleRate(handle)
            .takeIf { it > 0 }
            ?: PokkaTtsEngine.NATIVE_SAMPLE_RATE
        _hasMimiEncoder = PokkaNativeBridge.nativeHasMimiEncoder(handle)
        val modelVer = PokkaNativeBridge.nativeModelVersion(handle).ifBlank { "pokka-1.1" }
        val runtimeVer = PokkaNativeBridge.nativeVersion().ifBlank { "1.2.0" }
        val mimiTag = if (_hasMimiEncoder) "Mimiクローン可" else "プリセット専用"
        _diagnostics = "$modelVer (Rust NEON+sdot v$runtimeVer, ${threads}T) | ${_sampleRate}Hz | $mimiTag"
    }

    override fun listVoices(): List<String> {
        val handle = nativeHandle
        if (handle == 0L || !PokkaNativeBridge.isNativeLoaded) return emptyList()
        val raw = PokkaNativeBridge.nativeVoicesJson(handle)
        return runCatching { json.decodeFromString<List<String>>(raw) }.getOrDefault(emptyList())
    }

    override fun registerVoiceSafetensors(voiceId: String, safetensorsFile: File): Boolean {
        val handle = nativeHandle
        if (handle == 0L || !PokkaNativeBridge.isNativeLoaded) return false
        return PokkaNativeBridge.nativeAddVoiceSafetensors(handle, voiceId, safetensorsFile.absolutePath)
    }

    override fun encodeVoiceWav(voiceId: String, wavFile: File, outSafetensorsFile: File): Boolean {
        val handle = nativeHandle
        if (handle == 0L || !PokkaNativeBridge.isNativeLoaded) return false
        return PokkaNativeBridge.nativeEncodeVoiceWav(
            handle,
            voiceId,
            wavFile.absolutePath,
            outSafetensorsFile.absolutePath,
        )
    }

    override fun speakStream(
        text: String,
        jaReading: String,
        language: String,
        variety: String,
        voiceId: String,
        temperature: Float,
        chunkFrames: Int,
        seed: Long,
        onFloatChunk: (FloatArray) -> Boolean,
    ) {
        val handle = nativeHandle
        require(handle != 0L) { "Pokka native runtime is not loaded." }
        val rc = PokkaNativeBridge.nativeSpeakStream(
            handle = handle,
            text = text,
            jaReading = jaReading,
            lang = language,
            variety = variety,
            voiceId = voiceId,
            temp = temperature,
            chunkFrames = chunkFrames,
            seed = seed,
            callback = PokkaNativeBridge.FloatChunkCallback { samples -> onFloatChunk(samples) },
        )
        if (rc != 0) {
            val err = PokkaNativeBridge.nativeLastError(handle)
            error("Pokka synthesis failed (rc=$rc): $err")
        }
    }

    override fun close() {
        val handle = nativeHandle
        nativeHandle = 0L
        _hasMimiEncoder = false
        if (handle != 0L && PokkaNativeBridge.isNativeLoaded) {
            PokkaNativeBridge.nativeRelease(handle)
        }
        _diagnostics = "Released"
    }
}

/**
 * On-device multilingual streaming TTS engine for **Pokka 1.0 / Pokka Mini** (`hf://bgub/pokka`).
 *
 *  - Pure-Rust `pokka-core` runtime with ARM64 NEON + DotProd (`sdot`) Q8 kernels and streaming
 *    Pokka Vocos vocoder (24 kHz mono, Apache-2.0, ungated, commercial-OK).
 *  - Supports 15 languages in `pokka-mini-q8` (~162 MB) and 25 languages in `pokka-q8` (~497 MB),
 *    including zero-shot 5-second voice cloning via the bundled FP16 Mimi encoder.
 *  - Bridges `local-tts-app`'s existing Google Mecari / `chibi-yomi` Japanese frontend into
 *    Pokka's `<ja:カタカナ>` + `<ja:↓>` + `<ja:/>` phonetic token vocabulary with zero GPL deps.
 */
class PokkaTtsEngine(
    private val backend: PokkaRuntimeBackend = NativePokkaRuntimeBackend(),
    private val readingConverter: JapaneseKanaReadingConverter? = null,
) : TtsEngine {

    override val id: String = ENGINE_ID

    override val capabilities: EngineCapabilities = EngineCapabilities(
        supportedLanguages = SUPPORTED_LANGUAGES,
        nativeSampleRate = NATIVE_SAMPLE_RATE,
        supportsStyleInstruct = false,
        supportsStreaming = true,
        requiresReferenceAudio = false,
    )

    @Volatile
    private var ready: Boolean = false
    override val isReady: Boolean get() = ready

    @Volatile
    private var activeVoiceId: String = DEFAULT_VOICE_ID

    @Volatile
    private var activeLanguage: String = "ja"

    @Volatile
    private var activeVariety: String = ""

    @Volatile
    private var activeTemperature: Float = DEFAULT_TEMPERATURE

    @Volatile
    private var activeChunkFrames: Int = DEFAULT_CHUNK_FRAMES

    @Volatile
    private var activeSeed: Long = 0L

    @Volatile
    private var enableJapaneseNormalization: Boolean = true

    @Volatile
    private var activeBundleDir: File? = null

    @Volatile
    private var activeVariantId: String = PokkaModelVariant.MINI_Q8.id

    @Volatile
    private var activeJaG2pLabel: String = "off"

    val runtimeDiagnostics: String
        get() {
            val base = backend.diagnostics
            return if (ready) {
                "$base | voice=$activeVoiceId | lang=$activeLanguage | jaG2P=$activeJaG2pLabel | chunk=${activeChunkFrames}f"
            } else {
                base
            }
        }

    fun availableVoiceIds(): List<String> = backend.listVoices()

    fun setActiveVoice(voiceId: String, voiceFile: File? = null) {
        val clean = voiceId.trim().ifBlank { DEFAULT_VOICE_ID }
        if (voiceFile != null && voiceFile.isFile && ready) {
            when (voiceFile.extension.lowercase(Locale.ROOT)) {
                "safetensors" -> backend.registerVoiceSafetensors(clean, voiceFile)
                "wav" -> {
                    val outDir = File(activeBundleDir ?: voiceFile.parentFile ?: File("."), "voices")
                    val cached = File(outDir, "cloned_${sanitizeVoiceFileStem(clean)}.safetensors")
                    if (cached.isFile) {
                        backend.registerVoiceSafetensors(clean, cached)
                    } else if (backend.hasMimiEncoder) {
                        backend.encodeVoiceWav(clean, voiceFile, cached)
                    }
                }
            }
        }
        activeVoiceId = clean
    }

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) = withContext(Dispatchers.IO) {
        val rootDir = requireNotNull(modelDir) {
            "modelDir is required for $ENGINE_ID. Download bgub/pokka (${PokkaModelVariant.MINI_Q8.id}) to models/$ENGINE_ID/."
        }
        val (resolvedDir, resolvedVariant) = resolveBundleDir(rootDir, config.pokkaVariantId)
            ?: error(
                "Pokka model bundle not found under ${rootDir.absolutePath}. " +
                    "Download bgub/pokka (pokka-mini-q8 or pokka-q8: config.json + model.safetensors + tokenizer-v5.json).",
            )

        activeBundleDir = resolvedDir
        activeVariantId = resolvedVariant
        activeLanguage = config.pokkaLanguage.trim().ifBlank { "ja" }
        activeVariety = config.pokkaVariety.trim()
        activeTemperature = config.pokkaTemperature.coerceIn(0.0f, 1.5f)
        activeChunkFrames = config.pokkaChunkFrames.coerceIn(1, 16)
        activeSeed = config.pokkaSeed.coerceAtLeast(0L)
        enableJapaneseNormalization = config.enableJapaneseNormalization

        val defaultVoice = config.defaultVoiceId.trim()
        if (defaultVoice.isNotEmpty()) {
            activeVoiceId = defaultVoice
        } else {
            activeVoiceId = defaultVoiceIdForLanguage(activeLanguage)
        }

        backend.load(resolvedDir, config.cpuThreads.coerceIn(1, 12))

        // Register any extra custom .safetensors files placed directly under models/pokka-tts/voices/
        val customVoicesDir = File(rootDir, "voices")
        if (customVoicesDir.isDirectory && customVoicesDir != File(resolvedDir, "voices")) {
            customVoicesDir.listFiles { f -> f.isFile && f.extension.equals("safetensors", ignoreCase = true) }
                ?.forEach { st ->
                    backend.registerVoiceSafetensors(st.nameWithoutExtension, st)
                }
        }

        // Initialize Japanese reading converter (Mecari / chibi-yomi) from sibling models/chibi-tts/ dir
        activeJaG2pLabel = "off"
        if (readingConverter != null && config.pokkaJaReadingMode != Qwen3JaReadingMode.OFF) {
            val chibiDir = File(rootDir.parentFile ?: rootDir, ChibiTtsEngine.ENGINE_ID)
            val ok = runCatching {
                readingConverter.initialize(chibiDir, config.pokkaJaReadingMode)
            }.getOrDefault(false)
            activeJaG2pLabel = if (ok) readingConverter.activeModeLabel else "off(chibi辞書未配置)"
        }

        ready = true
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) = withContext(Dispatchers.IO) {
        val voiceId = profile.id.trim().ifBlank { DEFAULT_VOICE_ID }
        val refFile = profile.referenceWavPath?.takeIf { it.isFile }
        setActiveVoice(voiceId, refFile)
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = callbackFlow {
        if (!ready) {
            error("PokkaTtsEngine is not initialized.")
        }
        val rawText = request.text.trim()
        if (rawText.isEmpty() || cancelFlag.get()) {
            close()
            return@callbackFlow
        }

        val effLang = resolveEffectiveLanguage(request.language, activeLanguage, rawText)
        val effVoice = resolveEffectiveVoice(request.voiceId, activeVoiceId, effLang)
        val effVariety = resolveEffectiveVariety(activeVariety, effLang, effVoice)

        var processedText = rawText
        if (effLang == "ja" && enableJapaneseNormalization) {
            processedText = JapaneseTextNormalizer.normalize(processedText)
        }

        var jaReading = ""
        if (effLang == "ja" && readingConverter?.isReady == true &&
            JapaneseKanaReadingFormatter.containsJapaneseScript(processedText)
        ) {
            val conv = runCatching {
                readingConverter.convertToAccentedReading(processedText)
            }.getOrNull()
            if (conv != null && conv.converted && conv.text.isNotBlank()) {
                jaReading = conv.text
            }
        }

        val sr = backend.sampleRate.takeIf { it > 0 } ?: NATIVE_SAMPLE_RATE
        var chunkIndex = 0
        var completedNormally = false

        withContext(Dispatchers.IO) {
            backend.speakStream(
                text = processedText,
                jaReading = jaReading,
                language = effLang,
                variety = effVariety,
                voiceId = effVoice,
                temperature = activeTemperature,
                chunkFrames = activeChunkFrames,
                seed = activeSeed,
            ) { samples ->
                if (cancelFlag.get()) {
                    return@speakStream false
                }
                if (samples.isEmpty()) {
                    return@speakStream true
                }
                val pcm16 = floatToPcm16Le(samples)
                val emitted = trySend(
                    PcmAudioChunk(
                        seqNo = chunkIndex++,
                        sampleRate = sr,
                        pcmBytes = pcm16,
                        isLast = false,
                    ),
                )
                emitted.isSuccess && !cancelFlag.get()
            }
        }

        if (!cancelFlag.get()) {
            trySend(
                PcmAudioChunk(
                    seqNo = chunkIndex,
                    sampleRate = sr,
                    pcmBytes = ByteArray(0),
                    isLast = true,
                ),
            )
            completedNormally = true
        }
        close()
        awaitClose {
            if (!completedNormally) {
                cancelFlag.set(true)
            }
        }
    }

    override suspend fun release() = withContext(Dispatchers.IO) {
        ready = false
        runCatching { readingConverter?.close() }
        backend.close()
        activeJaG2pLabel = "off"
    }

    companion object {
        const val ENGINE_ID = "pokka-tts"
        const val DEFAULT_REPO_ID = "bgub/pokka"
        const val NATIVE_SAMPLE_RATE = 24_000
        const val DEFAULT_VOICE_ID = "ja"
        const val DEFAULT_TEMPERATURE = 0.3f
        const val DEFAULT_CHUNK_FRAMES = 4

        val SUPPORTED_LANGUAGES: Set<String> = setOf(
            "auto",
            "ja", "en", "es", "fr", "de", "it", "pt", "ru", "uk", "cs", "ar", "fa", "hi", "ko", "zh",
            "bn", "id", "nl", "pl", "sv", "th", "tr", "ur", "vi", "yue",
        )

        val MINI_LANGUAGES: Set<String> = setOf(
            "auto",
            "ja", "en", "es", "fr", "de", "it", "pt", "ru", "uk", "cs", "ar", "fa", "hi", "ko", "zh",
        )

        val BUILTIN_VOICES: List<PokkaVoiceSpec> = listOf(
            PokkaVoiceSpec("ja", "Japanese Male (ja)", "ja", "ja-JP", gender = "male", description = "FLEURS-R 1615 標準男性 (CC-BY-4.0)"),
            PokkaVoiceSpec("ja-f", "Japanese Female (ja-f)", "ja", "ja-JP", gender = "female", description = "Lux 96kHz Studio 女性 (CC-BY-4.0)"),
            PokkaVoiceSpec("en-us-f", "English US Female (en-us-f)", "en", "en-US", variety = "en-US", gender = "female", description = "米国英語・標準女性"),
            PokkaVoiceSpec("en-us-f2", "English US Female 2 (en-us-f2)", "en", "en-US", variety = "en-US", gender = "female", description = "米国英語・高音質スタジオ女性"),
            PokkaVoiceSpec("en-us-m", "English US Male (en-us-m)", "en", "en-US", variety = "en-US", gender = "male", description = "米国英語・標準男性"),
            PokkaVoiceSpec("en-us-m2", "English US Male 2 (en-us-m2)", "en", "en-US", variety = "en-US", gender = "male", description = "米国英語・男性2"),
            PokkaVoiceSpec("en-gb-f", "English UK Female (en-gb-f)", "en", "en-GB", variety = "en-GB", gender = "female", description = "英国英語・女性"),
            PokkaVoiceSpec("en-gb-m", "English UK Male (en-gb-m)", "en", "en-GB", variety = "en-GB", gender = "male", description = "英国英語・男性"),
            PokkaVoiceSpec("en-gb-m2", "English UK Male 2 (en-gb-m2)", "en", "en-GB", variety = "en-GB", gender = "male", description = "英国英語・男性2"),
            PokkaVoiceSpec("en-gb-m3", "English UK Male 3 (en-gb-m3)", "en", "en-GB", variety = "en-GB", gender = "male", description = "英国英語・男性3"),
            PokkaVoiceSpec("en-au-m", "English AU Male (en-au-m)", "en", "en-AU", variety = "en-AU", gender = "male", description = "豪州英語・男性"),
            PokkaVoiceSpec("en-intl-f", "English Intl Female (en-intl-f)", "en", "en-US", variety = "en-US", gender = "female", description = "国際英語・女性"),
            PokkaVoiceSpec("en-intl-m", "English Intl Male (en-intl-m)", "en", "en-US", variety = "en-US", gender = "male", description = "国際英語・男性"),
            PokkaVoiceSpec("es", "Spanish Female (es)", "es", "es-ES", gender = "female", description = "スペイン語・標準女性"),
            PokkaVoiceSpec("es-m", "Spanish Male (es-m)", "es", "es-ES", gender = "male", description = "スペイン語・男性"),
            PokkaVoiceSpec("zh", "Mandarin Chinese (zh)", "zh", "zh-CN", gender = "female", description = "中国語（普通話）"),
            PokkaVoiceSpec("ko", "Korean Male (ko)", "ko", "ko-KR", gender = "male", description = "韓国語・男性"),
            PokkaVoiceSpec("ko-f", "Korean Female (ko-f)", "ko", "ko-KR", gender = "female", description = "韓国語・女性"),
            PokkaVoiceSpec("fr", "French (fr)", "fr", "fr-FR", gender = "female", description = "フランス語"),
            PokkaVoiceSpec("de", "German (de)", "de", "de-DE", gender = "female", description = "ドイツ語"),
            PokkaVoiceSpec("it", "Italian (it)", "it", "it-IT", gender = "female", description = "イタリア語"),
            PokkaVoiceSpec("pt", "Portuguese (pt)", "pt", "pt-BR", variety = "pt-BR", gender = "female", description = "ポルトガル語"),
            PokkaVoiceSpec("ru", "Russian Male (ru)", "ru", "ru-RU", gender = "male", description = "ロシア語・男性"),
            PokkaVoiceSpec("ru-f", "Russian Female (ru-f)", "ru", "ru-RU", gender = "female", description = "ロシア語・女性"),
            PokkaVoiceSpec("ar", "Arabic (ar)", "ar", "ar-SA", variety = "ar-MSA", gender = "male", description = "アラビア語 (MSA)"),
            PokkaVoiceSpec("hi", "Hindi Female (hi)", "hi", "hi-IN", gender = "female", description = "ヒンディー語・女性"),
            PokkaVoiceSpec("cs", "Czech (cs)", "cs", "cs-CZ", gender = "female", description = "チェコ語"),
            PokkaVoiceSpec("fa", "Persian (fa)", "fa", "fa-IR", gender = "female", description = "ペルシャ語"),
            PokkaVoiceSpec("uk", "Ukrainian (uk)", "uk", "uk-UA", gender = "female", description = "ウクライナ語"),
        )

        val BUILTIN_VOICES_BY_ID: Map<String, PokkaVoiceSpec> =
            BUILTIN_VOICES.associateBy { it.id.lowercase(Locale.ROOT) }

        fun defaultVoiceIdForLanguage(language: String): String = when (language.trim().lowercase(Locale.ROOT).substringBefore('-')) {
            "ja" -> "ja"
            "en" -> "en-us-f"
            "es" -> "es"
            "zh" -> "zh"
            "ko" -> "ko"
            "fr" -> "fr"
            "de" -> "de"
            "it" -> "it"
            "pt" -> "pt"
            "ru" -> "ru"
            "ar" -> "ar"
            "hi" -> "hi"
            "cs" -> "cs"
            "fa" -> "fa"
            "uk" -> "uk"
            else -> "ja"
        }

        fun isBundleReady(dir: File): Boolean =
            dir.isDirectory &&
                File(dir, "config.json").isFile &&
                File(dir, "model.safetensors").isFile &&
                File(dir, "tokenizer-v5.json").isFile

        /**
         * Resolves the concrete bundle directory for [requestedVariantId] inside [rootDir].
         * Supports both nested HF layout (`models/pokka-tts/pokka-mini-q8/`) and flat layout
         * (`models/pokka-tts/model.safetensors`).
         */
        fun resolveBundleDir(rootDir: File, requestedVariantId: String): Pair<File, String>? {
            if (!rootDir.isDirectory) return null
            val preferred = PokkaModelVariant.fromId(requestedVariantId)
            val ordered = buildList {
                add(preferred)
                PokkaModelVariant.entries.forEach { if (it != preferred) add(it) }
            }
            for (v in ordered) {
                val sub = File(rootDir, v.hfSubdir)
                if (isBundleReady(sub)) return sub to v.id
            }
            if (isBundleReady(rootDir)) {
                return rootDir to preferred.id
            }
            return null
        }

        fun listInstalledVariants(rootDir: File): List<PokkaModelVariant> {
            if (!rootDir.isDirectory) return emptyList()
            val found = PokkaModelVariant.entries.filter { isBundleReady(File(rootDir, it.hfSubdir)) }
            if (found.isNotEmpty()) return found
            return if (isBundleReady(rootDir)) listOf(PokkaModelVariant.MINI_Q8) else emptyList()
        }

        internal fun resolveEffectiveLanguage(
            requestLang: String,
            configuredLang: String,
            text: String,
        ): String {
            val req = requestLang.trim().lowercase(Locale.ROOT).substringBefore('-').substringBefore('_')
            if (req.isNotEmpty() && req != "auto" && req in SUPPORTED_LANGUAGES) {
                return req
            }
            val cfg = configuredLang.trim().lowercase(Locale.ROOT).substringBefore('-').substringBefore('_')
            if (cfg.isNotEmpty() && cfg != "auto" && cfg in SUPPORTED_LANGUAGES) {
                return cfg
            }
            return when {
                JapaneseKanaReadingFormatter.containsJapaneseKana(text) -> "ja"
                text.any { it in '\uAC00'..'\uD7A3' } -> "ko"
                JapaneseKanaReadingFormatter.containsKanji(text) -> "zh"
                else -> "en"
            }
        }

        internal fun resolveEffectiveVoice(
            requestVoiceId: String,
            configuredVoiceId: String,
            effectiveLang: String,
        ): String {
            val req = requestVoiceId.trim()
            if (req.isNotEmpty() && !req.equals("default", ignoreCase = true) &&
                !req.equals("auto", ignoreCase = true)
            ) {
                return req
            }
            val cfg = configuredVoiceId.trim()
            if (cfg.isNotEmpty() && !cfg.equals("default", ignoreCase = true)) {
                return cfg
            }
            return defaultVoiceIdForLanguage(effectiveLang)
        }

        internal fun resolveEffectiveVariety(
            configuredVariety: String,
            effectiveLang: String,
            effectiveVoiceId: String,
        ): String {
            if (configuredVariety.isNotBlank()) return configuredVariety
            val spec = BUILTIN_VOICES_BY_ID[effectiveVoiceId.lowercase(Locale.ROOT)]
            if (spec != null && spec.variety.isNotBlank() && spec.language == effectiveLang) {
                return spec.variety
            }
            return if (effectiveLang == "en") "en-US" else ""
        }

        internal fun sanitizeVoiceFileStem(id: String): String =
            id.lowercase(Locale.ROOT).replace(Regex("[^a-z0-9._-]"), "_").ifBlank { "custom" }

        internal fun floatToPcm16Le(samples: FloatArray): ByteArray {
            val buf = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            for (s in samples) {
                val clamped = s.coerceIn(-1.0f, 1.0f)
                val q = (clamped * 32767.0f).roundToInt().coerceIn(-32768, 32767).toShort()
                buf.putShort(q)
            }
            return buf.array()
        }
    }
}
