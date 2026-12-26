package com.wearai.localtts.server.engine

import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Shared low-level JNI bridge to `liblocaltts_llamacpp_jni.so` wrapping `ggml-org/llama.cpp`
 * (`libllama.so`, `libmtmd.so`, `libggml.so`, dynamically loaded `libggml-cpu.so` and
 * `libggml-opencl.so`). Designed to serve LFM3-Audio-2B TTS first while keeping the native
 * session handle reusable for other `llama-tts` models and future ASR / S2S features.
 */
internal object LlamaCppNativeBridge {
    @Volatile
    var isNativeLoaded: Boolean = false
        private set

    init {
        isNativeLoaded = try {
            System.loadLibrary("localtts_llamacpp_jni")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    fun interface FloatChunkCallback {
        /**
         * Invoked from the native C++ inference thread as 24 kHz mono float32 PCM chunks are
         * decoded by LiquidCodec. Returning `false` aborts synthesis immediately (barge-in).
         */
        fun onAudio(samples: FloatArray): Boolean
    }

    external fun nativeIsLinked(): Boolean
    external fun nativeLoadBackends(nativeLibDir: String): String
    external fun nativeHasOpenClBackend(): Boolean
    external fun nativeInitSession(
        nativeLibDir: String,
        modelPath: String,
        mmprojPath: String,
        preferOpenCl: Boolean,
        nGpuLayers: Int,
        mmprojUseGpu: Boolean,
        cpuThreads: Int,
        useMmap: Boolean,
        nCtx: Int,
    ): Long

    external fun nativeGetDiagnostics(handle: Long): String
    external fun nativeGetSampleRate(handle: Long): Int
    external fun nativeLastError(handle: Long): String
    external fun nativeSynthesizeTtsStream(
        handle: Long,
        promptUtf8: ByteArray,
        lang: String,
        temperature: Float,
        seed: Long,
        maxFrames: Int,
        callback: FloatChunkCallback,
    ): Int

    external fun nativeReleaseSession(handle: Long)
}

data class Lfm3BuiltinVoiceSpec(
    val id: String,
    val displayName: String,
    val language: String,
    val locale: String,
    val promptLanguageName: String,
    val gender: String,
    val description: String,
)

/**
 * Abstraction over the native `llama.cpp` + `libmtmd` runtime so [Lfm3AudioGgufEngine]
 * can be unit-tested on JVM without Android native libraries.
 */
interface LlamaCppTtsRuntimeBackend {
    val sampleRate: Int
    val diagnostics: String

    fun load(modelDir: File, config: EngineRuntimeConfig)

    fun speakStream(
        prompt: String,
        language: String,
        temperature: Float,
        seed: Long,
        maxFrames: Int,
        onFloatChunk: (FloatArray) -> Boolean,
    )

    fun close()
}

/**
 * Production Android backend wrapping `liblocaltts_llamacpp_jni.so` (CPU + Adreno OpenCL).
 */
class NativeLlamaCppTtsRuntimeBackend(
    private val context: Context? = null,
) : LlamaCppTtsRuntimeBackend {

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var _sampleRate: Int = Lfm3AudioGgufEngine.NATIVE_SAMPLE_RATE
    override val sampleRate: Int get() = _sampleRate

    @Volatile
    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    override fun load(modelDir: File, config: EngineRuntimeConfig) {
        close()
        EnglishToKatakanaConverter.ensureLoaded(context)

        require(LlamaCppNativeBridge.isNativeLoaded) {
            "Native library liblocaltts_llamacpp_jni.so is not packaged. Run server-app/scripts/build_llamacpp_android.ps1."
        }
        require(LlamaCppNativeBridge.nativeIsLinked()) {
            "JNI bridge built without llama.cpp (LOCAL_TTS_ENABLE_LLAMACPP=OFF). Run server-app/scripts/build_llamacpp_android.ps1."
        }

        val (backbone, mmproj) = Lfm3AudioGgufEngine.resolveModelPair(
            modelDir = modelDir,
            backboneOverride = config.lfm3BackboneFile,
            mmprojOverride = config.lfm3MmprojFile,
        )

        val nativeLibDir = context?.applicationInfo?.nativeLibraryDir.orEmpty()
        val preferOpenCl = config.preferredBackend == EngineBackend.OPENCL
        val handle = LlamaCppNativeBridge.nativeInitSession(
            nativeLibDir = nativeLibDir,
            modelPath = backbone.absolutePath,
            mmprojPath = mmproj.absolutePath,
            preferOpenCl = preferOpenCl,
            nGpuLayers = config.lfm3GpuLayers,
            mmprojUseGpu = config.lfm3MmprojUseGpu,
            cpuThreads = config.cpuThreads.coerceIn(1, 12),
            useMmap = config.useMmap,
            nCtx = DEFAULT_CONTEXT_SIZE,
        )
        if (handle == 0L) {
            val nativeErr = runCatching { LlamaCppNativeBridge.nativeLastError(0L) }.getOrDefault("")
            val suffix = if (nativeErr.isNotBlank()) ": $nativeErr" else ""
            throw IllegalStateException("Failed to initialize LFM3-Audio-2B from ${modelDir.absolutePath}$suffix")
        }

        nativeHandle = handle
        _sampleRate = LlamaCppNativeBridge.nativeGetSampleRate(handle)
            .takeIf { it > 0 } ?: Lfm3AudioGgufEngine.NATIVE_SAMPLE_RATE
        val nativeDiag = runCatching { LlamaCppNativeBridge.nativeGetDiagnostics(handle) }.getOrDefault("")
        _diagnostics = buildString {
            append("LFM3-Audio-2B [")
            append(backbone.name)
            append(" + ")
            append(mmproj.name)
            append("]")
            if (nativeDiag.isNotBlank()) {
                append(" | ")
                append(nativeDiag)
            }
        }
    }

    override fun speakStream(
        prompt: String,
        language: String,
        temperature: Float,
        seed: Long,
        maxFrames: Int,
        onFloatChunk: (FloatArray) -> Boolean,
    ) {
        val handle = nativeHandle
        check(handle != 0L) { "LlamaCppTtsRuntimeBackend is not loaded" }
        val rc = LlamaCppNativeBridge.nativeSynthesizeTtsStream(
            handle = handle,
            promptUtf8 = prompt.toByteArray(Charsets.UTF_8),
            lang = language,
            temperature = temperature,
            seed = seed,
            maxFrames = maxFrames,
            callback = LlamaCppNativeBridge.FloatChunkCallback { samples -> onFloatChunk(samples) },
        )
        if (rc < 0) {
            val err = runCatching { LlamaCppNativeBridge.nativeLastError(handle) }.getOrDefault("")
            throw IllegalStateException("LFM3-Audio TTS synthesis failed (rc=$rc): $err")
        }
    }

    override fun close() {
        val handle = nativeHandle
        nativeHandle = 0L
        if (handle != 0L && LlamaCppNativeBridge.isNativeLoaded) {
            LlamaCppNativeBridge.nativeReleaseSession(handle)
        }
        _diagnostics = "Released"
    }

    companion object {
        private const val DEFAULT_CONTEXT_SIZE = 4096
    }
}

/**
 * Liquid AI LFM3-Audio-2B GGUF streaming TTS engine backed by `ggml-org/llama.cpp` (`libllama` + `libmtmd`).
 *
 * - Native 24 kHz mono streaming output via LiquidCodec (80 ms/frame, 12 discrete codebooks/frame).
 * - Supports 18 languages / 19 locales × female/male built-in voices (no reference-audio voice cloning).
 * - Runs on ARMv9 CPU (`fp16+dotprod+i8mm`) or Qualcomm Adreno GPU (`ggml-opencl`) with automatic CPU fallback.
 */
class Lfm3AudioGgufEngine(
    private val backend: LlamaCppTtsRuntimeBackend = NativeLlamaCppTtsRuntimeBackend(),
) : TtsEngine {

    override val id: String = ENGINE_ID

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var runtimeConfig: EngineRuntimeConfig = EngineRuntimeConfig()

    @Volatile
    private var activeVoiceId: String = DEFAULT_VOICE_ID

    val runtimeDiagnostics: String
        get() = buildString {
            append(backend.diagnostics)
            append(" | voice=").append(activeVoiceId)
            append(" | temp=").append("%.2f".format(Locale.US, runtimeConfig.lfm3Temperature))
            append(" | en=").append(
                if (runtimeConfig.lfm3KatakanaEnglish) {
                    "カタカナ(${EnglishToKatakanaConverter.dictionarySize}語)"
                } else {
                    "ネイティブ"
                },
            )
        }

    fun setActiveVoice(voiceId: String?) {
        activeVoiceId = normalizeVoiceId(voiceId) ?: DEFAULT_VOICE_ID
    }

    override val capabilities: EngineCapabilities
        get() = EngineCapabilities(
            supportedLanguages = SUPPORTED_LANGUAGES,
            nativeSampleRate = backend.sampleRate,
            supportsStyleInstruct = false,
            supportsStreaming = true,
            requiresReferenceAudio = false,
        )

    override val isReady: Boolean
        get() = initialized

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig): Unit = withContext(Dispatchers.IO) {
        val dir = requireNotNull(modelDir) {
            "modelDir is required for $ENGINE_ID. Download $DEFAULT_REPO_ID to models/$ENGINE_ID/."
        }
        require(dir.isDirectory) { "LFM3-Audio-2B model directory does not exist: ${dir.absolutePath}" }
        // Validate presence of backbone + mmproj before invoking native init
        resolveModelPair(dir, config.lfm3BackboneFile, config.lfm3MmprojFile)

        runtimeConfig = config
        backend.load(dir, config)
        initialized = true
        activeVoiceId = normalizeVoiceId(config.defaultVoiceId) ?: DEFAULT_VOICE_ID
        Unit
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile): Unit = withContext(Dispatchers.IO) {
        check(initialized) { "$ENGINE_ID must be initialized before loading a voice profile" }
        activeVoiceId = normalizeVoiceId(profile.id) ?: activeVoiceId
        Unit
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = callbackFlow {
        check(initialized) { "$ENGINE_ID is not initialized" }
        if (cancelFlag.get()) {
            close()
            return@callbackFlow
        }

        val (langCode, gender) = resolveLanguageAndGender(
            requestVoiceId = request.voiceId,
            activeVoiceId = activeVoiceId,
            requestLanguage = request.language,
            configLanguage = runtimeConfig.lfm3Language,
        )
        val cleanedText = when {
            runtimeConfig.enableJapaneseNormalization && langCode == "ja" -> {
                JapaneseTextNormalizer.normalize(
                    text = request.text,
                    katakanaEnglish = runtimeConfig.lfm3KatakanaEnglish,
                )
            }
            runtimeConfig.lfm3KatakanaEnglish && langCode == "ja" -> {
                EnglishToKatakanaConverter.convert(request.text).trim()
            }
            else -> request.text.trim()
        }
        if (cleanedText.isBlank()) {
            trySend(PcmAudioChunk(seqNo = 0, sampleRate = backend.sampleRate, pcmBytes = ByteArray(0), isLast = true))
            close()
            return@callbackFlow
        }

        val sr = backend.sampleRate
        val prompt = buildTtsPrompt(text = cleanedText, languageCode = langCode, gender = gender)
        val temperature = runtimeConfig.lfm3Temperature
        val seed = runtimeConfig.lfm3Seed.coerceAtLeast(0L)
        val maxFrames = request.maxFrames.coerceIn(32, 750)
        var seqNo = 0
        var anyNonSilent = false
        var completedNormally = false

        withContext(Dispatchers.Default) {
            try {
                backend.speakStream(
                    prompt = prompt,
                    language = langCode,
                    temperature = temperature,
                    seed = seed,
                    maxFrames = maxFrames,
                ) { floatFrame ->
                    if (cancelFlag.get()) return@speakStream false
                    if (floatFrame.isEmpty()) return@speakStream true
                    if (!anyNonSilent && computeRms(floatFrame) >= DIGITAL_SILENCE_RMS_THRESHOLD) {
                        anyNonSilent = true
                    }
                    val pcmBytes = floatToPcm16Le(floatFrame)
                    val sent = trySend(
                        PcmAudioChunk(
                            seqNo = seqNo++,
                            sampleRate = sr,
                            pcmBytes = pcmBytes,
                            isLast = false,
                        ),
                    )
                    sent.isSuccess && !cancelFlag.get()
                }
                if (!cancelFlag.get()) {
                    if (seqNo > 0) {
                        check(anyNonSilent) { "LFM3-Audio-2B produced near-zero digital silence" }
                    }
                    trySend(
                        PcmAudioChunk(
                            seqNo = seqNo,
                            sampleRate = sr,
                            pcmBytes = ByteArray(0),
                            isLast = true,
                        ),
                    )
                    completedNormally = true
                }
                close()
            } catch (t: Throwable) {
                close(t)
            }
        }
        awaitClose {
            if (!completedNormally) {
                cancelFlag.set(true)
            }
        }
    }

    override suspend fun release(): Unit = withContext(Dispatchers.IO) {
        initialized = false
        backend.close()
    }

    companion object {
        const val ENGINE_ID = "lfm3-audio-gguf"
        const val NATIVE_SAMPLE_RATE = 24_000
        const val DEFAULT_VOICE_ID = "ja_female"
        const val DEFAULT_REPO_ID = "LiquidAI/LFM3-Audio-2B-GGUF"
        const val DEFAULT_BACKBONE_FILE = "LFM3-Audio-2B-Q4_0.gguf"
        const val DEFAULT_MMPROJ_FILE = "mmproj-LFM3-Audio-2B-Q4_0.gguf"

        private const val DIGITAL_SILENCE_RMS_THRESHOLD = 1e-4f

        private data class LanguageEntry(
            val code: String,
            val locale: String,
            val promptName: String,
            val jpLabel: String,
        )

        private val LANGUAGE_ENTRIES: List<LanguageEntry> = listOf(
            LanguageEntry("ja", "ja-JP", "Japanese", "日本語"),
            LanguageEntry("en", "en-US", "American English", "英語(US)"),
            LanguageEntry("en-gb", "en-GB", "British English", "英語(UK)"),
            LanguageEntry("zh", "zh-CN", "Chinese", "中国語"),
            LanguageEntry("ko", "ko-KR", "Korean", "韓国語"),
            LanguageEntry("fr", "fr-FR", "French", "フランス語"),
            LanguageEntry("de", "de-DE", "German", "ドイツ語"),
            LanguageEntry("es", "es-ES", "Spanish", "スペイン語"),
            LanguageEntry("it", "it-IT", "Italian", "イタリア語"),
            LanguageEntry("pt", "pt-BR", "Portuguese", "ポルトガル語"),
            LanguageEntry("ar", "ar-SA", "Arabic", "アラビア語"),
            LanguageEntry("da", "da-DK", "Danish", "デンマーク語"),
            LanguageEntry("el", "el-GR", "Greek", "ギリシャ語"),
            LanguageEntry("fi", "fi-FI", "Finnish", "フィンランド語"),
            LanguageEntry("he", "he-IL", "Hebrew", "ヘブライ語"),
            LanguageEntry("nl", "nl-NL", "Dutch", "オランダ語"),
            LanguageEntry("pl", "pl-PL", "Polish", "ポーランド語"),
            LanguageEntry("sv", "sv-SE", "Swedish", "スウェーデン語"),
            LanguageEntry("tr", "tr-TR", "Turkish", "トルコ語"),
        )

        private val LANGUAGE_MAP: Map<String, LanguageEntry> =
            LANGUAGE_ENTRIES.associateBy { it.code }

        val SUPPORTED_LANGUAGES: Set<String> =
            setOf("auto", "japanese", "english") + LANGUAGE_ENTRIES.map { it.code }

        val BUILTIN_VOICES: List<Lfm3BuiltinVoiceSpec> = LANGUAGE_ENTRIES.flatMap { entry ->
            listOf("female" to "女性", "male" to "男性").map { (gender, genderJp) ->
                Lfm3BuiltinVoiceSpec(
                    id = "${entry.code}_$gender",
                    displayName = "${entry.jpLabel} $genderJp (${entry.code})",
                    language = entry.code.substringBefore('-'),
                    locale = entry.locale,
                    promptLanguageName = entry.promptName,
                    gender = gender,
                    description = "LFM3-Audio-2B 内蔵 ${entry.promptName} ($gender)",
                )
            }
        }

        private val BUILTIN_VOICE_BY_ID: Map<String, Lfm3BuiltinVoiceSpec> =
            BUILTIN_VOICES.associateBy { it.id }

        private val QUANT_PRIORITY = listOf("q4_0", "q4_k_m", "q8_0", "f16", "bf16")

        fun isMmprojFile(fileName: String): Boolean {
            val lower = fileName.lowercase(Locale.ROOT)
            return lower.endsWith(".gguf") && lower.contains("mmproj")
        }

        fun isBackboneFile(fileName: String): Boolean {
            val lower = fileName.lowercase(Locale.ROOT)
            return lower.endsWith(".gguf") && !lower.contains("mmproj")
        }

        private fun quantSortKey(fileName: String): Int {
            val lower = fileName.lowercase(Locale.ROOT)
            val idx = QUANT_PRIORITY.indexOfFirst { lower.contains(it) }
            return if (idx >= 0) idx else QUANT_PRIORITY.size
        }

        fun listBackboneFiles(modelDir: File): List<File> {
            if (!modelDir.isDirectory) return emptyList()
            return modelDir.walkTopDown()
                .filter { it.isFile && isBackboneFile(it.name) }
                .sortedWith(compareBy<File>({ quantSortKey(it.name) }, { it.name.lowercase(Locale.ROOT) }))
                .toList()
        }

        fun listMmprojFiles(modelDir: File): List<File> {
            if (!modelDir.isDirectory) return emptyList()
            return modelDir.walkTopDown()
                .filter { it.isFile && isMmprojFile(it.name) }
                .sortedWith(compareBy<File>({ quantSortKey(it.name) }, { it.name.lowercase(Locale.ROOT) }))
                .toList()
        }

        fun findBackboneFile(modelDir: File, overrideName: String = ""): File? {
            val candidates = listBackboneFiles(modelDir)
            if (overrideName.isNotBlank()) {
                val matched = candidates.firstOrNull {
                    it.name.equals(overrideName.trim(), ignoreCase = true)
                }
                if (matched != null) return matched
            }
            return candidates.firstOrNull()
        }

        fun findMmprojFile(modelDir: File, overrideName: String = ""): File? {
            val candidates = listMmprojFiles(modelDir)
            if (overrideName.isNotBlank()) {
                val matched = candidates.firstOrNull {
                    it.name.equals(overrideName.trim(), ignoreCase = true)
                }
                if (matched != null) return matched
            }
            return candidates.firstOrNull()
        }

        fun resolveModelPair(
            modelDir: File,
            backboneOverride: String = "",
            mmprojOverride: String = "",
        ): Pair<File, File> {
            val backbone = findBackboneFile(modelDir, backboneOverride)
                ?: throw IllegalStateException(
                    "LFM3-Audio-2B backbone GGUF (e.g. $DEFAULT_BACKBONE_FILE) not found in ${modelDir.absolutePath}",
                )
            val mmproj = findMmprojFile(modelDir, mmprojOverride)
                ?: throw IllegalStateException(
                    "LFM3-Audio-2B mmproj GGUF (e.g. $DEFAULT_MMPROJ_FILE) not found in ${modelDir.absolutePath}",
                )
            return backbone to mmproj
        }

        fun normalizeLanguageCode(raw: String?): String {
            val s = raw?.trim()?.lowercase(Locale.ROOT)?.replace('_', '-').orEmpty()
            if (s.isEmpty() || s == "auto") return "ja"
            return when (s) {
                "japanese", "jpn", "ja-jp" -> "ja"
                "english", "eng", "en-us", "american english" -> "en"
                "en-gb", "british english" -> "en-gb"
                "chinese", "zho", "chi", "zh-cn", "zh-tw" -> "zh"
                "korean", "kor", "ko-kr" -> "ko"
                else -> {
                    if (LANGUAGE_MAP.containsKey(s)) {
                        s
                    } else {
                        val primary = s.substringBefore('-')
                        if (LANGUAGE_MAP.containsKey(primary)) primary else "ja"
                    }
                }
            }
        }

        fun promptLanguageNameFor(languageCode: String): String {
            val norm = normalizeLanguageCode(languageCode)
            return LANGUAGE_MAP[norm]?.promptName ?: "Japanese"
        }

        fun normalizeVoiceId(raw: String?): String? {
            val s = raw?.trim()?.lowercase(Locale.ROOT)?.replace('-', '-')?.takeIf { it.isNotEmpty() }
                ?: return null
            if (s == "default" || s == "auto") return null
            if (BUILTIN_VOICE_BY_ID.containsKey(s)) return s
            if (s == "female" || s == "male") return "ja_$s"
            val parts = s.split('_')
            if (parts.size == 2 && (parts[1] == "female" || parts[1] == "male")) {
                val lang = normalizeLanguageCode(parts[0])
                val candidate = "${lang}_${parts[1]}"
                if (BUILTIN_VOICE_BY_ID.containsKey(candidate)) return candidate
            }
            return null
        }

        fun resolveLanguageAndGender(
            requestVoiceId: String?,
            activeVoiceId: String,
            requestLanguage: String?,
            configLanguage: String,
        ): Pair<String, String> {
            val explicitVoice = normalizeVoiceId(requestVoiceId)
            val effectiveVoice = explicitVoice ?: normalizeVoiceId(activeVoiceId) ?: DEFAULT_VOICE_ID
            val voiceSpec = BUILTIN_VOICE_BY_ID[effectiveVoice]
            val voiceLang = voiceSpec?.id?.substringBefore('_') ?: "ja"
            val voiceGender = voiceSpec?.gender ?: "female"

            val hasExplicitReqLang = !requestLanguage.isNullOrBlank() &&
                !requestLanguage.equals("auto", ignoreCase = true)

            val finalLang = when {
                explicitVoice != null -> voiceLang
                hasExplicitReqLang -> normalizeLanguageCode(requestLanguage)
                voiceSpec != null -> voiceLang
                else -> normalizeLanguageCode(configLanguage)
            }
            return finalLang to voiceGender
        }

        /**
         * Renders the official LFM3-Audio-2B TTS chat prompt terminating with `<|audio_start|>`
         * as required by `llama.cpp`'s `lfm3a_gen_audio_pipeline`.
         */
        fun buildTtsPrompt(
            text: String,
            languageCode: String,
            gender: String,
        ): String {
            val langName = promptLanguageNameFor(languageCode)
            val normGender = if (gender.equals("male", ignoreCase = true)) "male" else "female"
            val cleaned = text.trim()
            return buildString {
                append("<|startoftext|><|im_start|>system\n")
                append("Perform TTS in ").append(langName).append(" using a ").append(normGender).append(" voice.")
                append("<|im_end|>\n")
                append("<|im_start|>user\n")
                append(cleaned)
                append("<|im_end|>\n")
                append("<|im_start|>assistant\n")
                append("<|audio_start|>")
            }
        }

        internal fun floatToPcm16Le(samples: FloatArray): ByteArray {
            val out = ByteArray(samples.size * 2)
            val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
            for (s in samples) {
                val clamped = s.coerceIn(-1.0f, 1.0f)
                val pcm = (clamped * 32767.0f).roundToInt().coerceIn(-32768, 32767)
                bb.putShort(pcm.toShort())
            }
            return out
        }

        internal fun computeRms(samples: FloatArray): Float {
            if (samples.isEmpty()) return 0f
            var sum = 0.0
            for (s in samples) {
                sum += s * s
            }
            return sqrt(sum / samples.size).toFloat()
        }
    }
}
