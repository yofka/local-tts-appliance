package com.wearai.localtts.server.engine

import android.content.Context
import com.wearai.localtts.server.voice.VoiceProfileStore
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
 * Low-level JNI bridge to `liblocaltts_neutts_jni.so` (wrapping `neuphonic/neutts`
 * `libneutts.so` C API `neutts.h` for NeuTTS Mini 1 on Android arm64-v8a).
 */
internal object NeuTtsNativeBridge {
    @Volatile
    var isNativeLoaded: Boolean = false
        private set

    init {
        isNativeLoaded = try {
            System.loadLibrary("localtts_neutts_jni")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    fun interface FloatChunkCallback {
        /**
         * Invoked from the native C++ ggml thread as PCM float32 chunks (24 kHz mono) are decoded.
         * Returning false immediately aborts synthesis (barge-in).
         */
        fun onAudio(samples: FloatArray): Boolean
    }

    external fun nativeIsNeuTtsLinked(): Boolean
    external fun nativeVersion(): String
    external fun nativeInit(backbonePath: String, decoderPath: String, dataDir: String, cpuThreads: Int): Long
    external fun nativeLastError(handle: Long): String
    external fun nativeSupportsLanguage(handle: Long, lang: String): Boolean
    external fun nativeOpenVoice(
        handle: Long,
        voiceKey: String,
        mtvPath: String,
        transcriptUtf8: ByteArray,
        lang: String,
    ): Boolean

    external fun nativeCreateVoice(
        handle: Long,
        encoderPath: String,
        samples: FloatArray,
        sampleRate: Int,
        transcriptUtf8: ByteArray,
        lang: String,
        outMtvPath: String,
    ): Int

    external fun nativeSynthesizeStream(
        handle: Long,
        voiceKey: String,
        textUtf8: ByteArray,
        lang: String,
        seed: Long,
        callback: FloatChunkCallback,
    ): Int

    external fun nativeSampleRate(): Int
    external fun nativeRelease(handle: Long)
}

data class NeuTtsBuiltinVoiceSpec(
    val id: String,
    val displayName: String,
    val language: String,
    val locale: String,
    val gender: String,
    val transcript: String,
    val description: String,
)

/**
 * Abstraction over the NeuTTS Mini 1 native runtime so [NeuTtsMiniEngine] can be
 * unit-tested on JVM without Android native libraries.
 */
interface NeuTtsRuntimeBackend {
    val sampleRate: Int
    val diagnostics: String

    fun load(modelDir: File, cpuThreads: Int)
    fun openVoice(voiceKey: String, mtvFile: File, transcript: String, language: String)
    fun createVoiceFromWav(
        encoderFile: File,
        samples: FloatArray,
        sampleRate: Int,
        transcript: String,
        language: String,
        outMtvFile: File,
    ): Int

    fun resolveBundledVoiceFile(voiceId: String): File?
    fun speakStream(
        voiceKey: String,
        text: String,
        language: String,
        seed: Long,
        onFloatChunk: (FloatArray) -> Boolean,
    )

    fun close()
}

/**
 * Production Android backend wrapping `liblocaltts_neutts_jni.so` + `libneutts.so`.
 * Extracts bundled `assets/neutts/neutts-data` and preset `.mtv` voice files into
 * `context.filesDir/neutts_assets` once on first run so C++ can read them via POSIX paths.
 */
class NativeNeuTtsRuntimeBackend(
    private val context: Context? = null,
) : NeuTtsRuntimeBackend {

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var extractedAssetsDir: File? = null

    @Volatile
    private var _sampleRate: Int = NeuTtsMiniEngine.NATIVE_SAMPLE_RATE
    override val sampleRate: Int get() = _sampleRate

    @Volatile
    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    private val openedVoiceKeys = HashSet<String>()

    override fun load(modelDir: File, cpuThreads: Int) {
        close()
        EnglishToKatakanaConverter.ensureLoaded(context)

        require(NeuTtsNativeBridge.isNativeLoaded) {
            "Native library liblocaltts_neutts_jni.so is not packaged. Run server-app/scripts/build_neutts_android.ps1."
        }
        require(NeuTtsNativeBridge.nativeIsNeuTtsLinked()) {
            "JNI bridge built without NeuTTS (LOCAL_TTS_ENABLE_NEUTTS=OFF). Run server-app/scripts/build_neutts_android.ps1."
        }

        val backbone = NeuTtsMiniEngine.findBackboneFile(modelDir)
            ?: throw IllegalStateException("neutts-backbone-q8_0.gguf not found in ${modelDir.absolutePath}")
        val decoder = NeuTtsMiniEngine.findDecoderFile(modelDir)
            ?: throw IllegalStateException("neutts-decoder-q8_0.gguf not found in ${modelDir.absolutePath}")

        val dataDir = prepareDataDir(modelDir)
        val effectiveThreads = cpuThreads.coerceIn(0, 8)

        val handle = NeuTtsNativeBridge.nativeInit(
            backbonePath = backbone.absolutePath,
            decoderPath = decoder.absolutePath,
            dataDir = dataDir.absolutePath,
            cpuThreads = effectiveThreads,
        )
        if (handle == 0L) {
            val nativeErr = runCatching { NeuTtsNativeBridge.nativeLastError(0L) }.getOrDefault("")
            val suffix = if (nativeErr.isNotBlank()) ": $nativeErr" else ""
            throw IllegalStateException("Failed to initialize NeuTTS Mini 1 from ${modelDir.absolutePath}$suffix")
        }

        nativeHandle = handle
        _sampleRate = NeuTtsNativeBridge.nativeSampleRate().takeIf { it > 0 } ?: NeuTtsMiniEngine.NATIVE_SAMPLE_RATE
        val ver = runCatching { NeuTtsNativeBridge.nativeVersion() }.getOrDefault("2.0")
        val jaReady = File(modelDir, "japanese/sys.dic").isFile || File(dataDir, "japanese/sys.dic").isFile
        val jaLabel = if (jaReady) "ja=OpenJTalk" else "ja=辞書未配置"
        val encReady = NeuTtsMiniEngine.findVoiceEncoderFile(modelDir) != null
        val cloneLabel = if (encReady) "clone=ON" else "clone=OFF"
        val tLabel = if (effectiveThreads <= 0) "auto" else "${effectiveThreads}T"
        _diagnostics = "NeuTTS-Mini-1 v$ver (ggml CPU,$tLabel) | ${_sampleRate}Hz | $jaLabel | $cloneLabel"
    }

    override fun openVoice(voiceKey: String, mtvFile: File, transcript: String, language: String) {
        val handle = nativeHandle
        check(handle != 0L) { "NeuTtsRuntimeBackend is not loaded" }
        synchronized(openedVoiceKeys) {
            if (voiceKey in openedVoiceKeys) return
            val ok = NeuTtsNativeBridge.nativeOpenVoice(
                handle = handle,
                voiceKey = voiceKey,
                mtvPath = mtvFile.absolutePath,
                transcriptUtf8 = transcript.toByteArray(Charsets.UTF_8),
                lang = language,
            )
            if (!ok) {
                val err = runCatching { NeuTtsNativeBridge.nativeLastError(handle) }.getOrDefault("")
                throw IllegalStateException("neutts_voice_open($voiceKey) failed: $err")
            }
            openedVoiceKeys.add(voiceKey)
        }
    }

    override fun createVoiceFromWav(
        encoderFile: File,
        samples: FloatArray,
        sampleRate: Int,
        transcript: String,
        language: String,
        outMtvFile: File,
    ): Int {
        val handle = nativeHandle
        check(handle != 0L) { "NeuTtsRuntimeBackend is not loaded" }
        outMtvFile.parentFile?.mkdirs()
        val rc = NeuTtsNativeBridge.nativeCreateVoice(
            handle = handle,
            encoderPath = encoderFile.absolutePath,
            samples = samples,
            sampleRate = sampleRate,
            transcriptUtf8 = transcript.toByteArray(Charsets.UTF_8),
            lang = language,
            outMtvPath = outMtvFile.absolutePath,
        )
        if (rc < 0) {
            val err = runCatching { NeuTtsNativeBridge.nativeLastError(handle) }.getOrDefault("")
            throw IllegalStateException("neutts_voice_create_ex failed: $err")
        }
        return rc
    }

    override fun resolveBundledVoiceFile(voiceId: String): File? {
        val root = extractedAssetsDir ?: ensureAssetsExtracted() ?: return null
        val file = File(root, "voices/$voiceId.mtv")
        return file.takeIf { it.isFile }
    }

    override fun speakStream(
        voiceKey: String,
        text: String,
        language: String,
        seed: Long,
        onFloatChunk: (FloatArray) -> Boolean,
    ) {
        val handle = nativeHandle
        check(handle != 0L) { "NeuTtsRuntimeBackend is not loaded" }
        val rc = NeuTtsNativeBridge.nativeSynthesizeStream(
            handle = handle,
            voiceKey = voiceKey,
            textUtf8 = text.toByteArray(Charsets.UTF_8),
            lang = language,
            seed = seed,
            callback = { samples -> onFloatChunk(samples) },
        )
        if (rc != 0) {
            val err = runCatching { NeuTtsNativeBridge.nativeLastError(handle) }.getOrDefault("")
            throw IllegalStateException("neutts_synthesize_stream failed (rc=$rc): $err")
        }
    }

    override fun close() {
        synchronized(openedVoiceKeys) {
            openedVoiceKeys.clear()
        }
        val handle = nativeHandle
        nativeHandle = 0L
        if (handle != 0L && NeuTtsNativeBridge.isNativeLoaded) {
            NeuTtsNativeBridge.nativeRelease(handle)
        }
        _diagnostics = "Closed"
    }

    private fun prepareDataDir(modelDir: File): File {
        // Prefer neutts-data placed directly inside modelDir if present
        val localData = File(modelDir, "neutts-data")
        if (localData.isDirectory && (localData.list()?.isNotEmpty() == true)) {
            return localData
        }
        val extracted = ensureAssetsExtracted()
        if (extracted != null) {
            val dataDir = File(extracted, "neutts-data")
            if (dataDir.isDirectory) return dataDir
        }
        return modelDir
    }

    private fun ensureAssetsExtracted(): File? {
        val appCtx = context?.applicationContext ?: return null
        val targetRoot = File(appCtx.filesDir, "neutts_assets")
        val marker = File(targetRoot, ".extracted_v2_1_0")
        if (marker.isFile && File(targetRoot, "neutts-data").isDirectory) {
            extractedAssetsDir = targetRoot
            return targetRoot
        }
        synchronized(this) {
            if (marker.isFile && File(targetRoot, "neutts-data").isDirectory) {
                extractedAssetsDir = targetRoot
                return targetRoot
            }
            copyAssetTree(appCtx, "neutts", targetRoot)
            marker.writeText("ok")
            extractedAssetsDir = targetRoot
            return targetRoot
        }
    }

    private fun copyAssetTree(context: Context, assetPath: String, dest: File) {
        val children = context.assets.list(assetPath).orEmpty()
        if (children.isNotEmpty()) {
            dest.mkdirs()
            for (child in children) {
                copyAssetTree(context, "$assetPath/$child", File(dest, child))
            }
        } else {
            dest.parentFile?.mkdirs()
            context.assets.open(assetPath).use { input ->
                dest.outputStream().use { output ->
                    input.copyTo(output)
                }
            }
        }
    }
}

/**
 * On-device multilingual TTS engine for Neuphonic **NeuTTS Mini 1** (`hf://neuphonic/neutts-mini-1`).
 *
 * Key characteristics:
 *  - ~37M speech backbone (~52 MB Q8_0 GGUF) + audio decoder (~23 MB Q8_0 GGUF), 24 kHz mono PCM.
 *  - Pure C++ ggml CPU runtime (ARM64 fp16 + dotprod + runtime i8mm SMMLA), ~48 ms median TTFA on Android.
 *  - Built-in ICU 78.3 text normalizer + Open JTalk 1.11 Japanese G2P (requires `japanese/` dict ~107 MB).
 *  - Bundled Japanese voices `haruka` (female) and `kenji` (male); question-final pitch rise is reproduced,
 *    while Tokyo pitch-accent起伏 contours are not strictly modeled.
 *  - Streaming PCM callbacks with immediate barge-in abort (`return false`) and on-device voice cloning (`.mtv`).
 *  - Japanese preprocessing guards (based on 2026-12-27 empirical verification):
 *    1. Built-in Open JTalk accurately reads dates, times, currency, decimals, and `%` (keep
 *       `enableJapaneseNormalization = false` by default), whereas hyphenated phone numbers
 *       (`03-1234-5678`, `090-1234-5678`, `0120-123-456`) collapse unless normalized to spaces ->
 *       always normalized via [JapaneseTextNormalizer.normalizePhoneNumbers] for `lang == "ja"`.
 *    2. Embedded English proper nouns (`Unity`, `GitHub`, `ChatGPT`, `MacBook Air`, etc.) are spelled
 *       letter-by-letter by Open JTalk -> automatically converted to Katakana via
 *       [EnglishToKatakanaConverter] (backed by bundled `en_katakana_words.tsv`) for `lang == "ja"`.
 *    3. Each single synthesis call is hard-capped at 30 seconds -> [splitForMaxDuration] enforces a
 *       conservative ~20-second mora/duration & char budget with sentence -> clause -> safe hard splitting.
 *    4. Homographs (27/33 accurate in benchmark; occasional high-frequency bias such as 人気/辛い/日本橋/
 *       一日/あの方/降ります) are intentionally NOT globally rewritten to avoid context regressions;
 *       callers requiring a specific non-default reading can pass hiragana directly.
 *  - License: NeuTTS Open License v1.1 (free for non-commercial/research and commercial entities < $1M annual revenue).
 */
class NeuTtsMiniEngine(
    private val backend: NeuTtsRuntimeBackend = NativeNeuTtsRuntimeBackend(),
) : TtsEngine {

    override val id: String = ENGINE_ID

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var loadedModelDir: File? = null

    @Volatile
    private var activeVoiceId: String = DEFAULT_VOICE_ID

    @Volatile
    private var runtimeConfig: EngineRuntimeConfig = EngineRuntimeConfig()

    private val customVoiceFiles = LinkedHashMap<String, Pair<File, String>>()

    val runtimeDiagnostics: String
        get() = "${backend.diagnostics} | voice=$activeVoiceId | lang=${runtimeConfig.neuTtsLanguage} | seed=${runtimeConfig.neuTtsSeed}"

    fun setActiveVoice(voiceId: String?, voiceFile: File? = null, transcript: String? = null) {
        val normalized = normalizeVoiceId(voiceId) ?: DEFAULT_VOICE_ID
        if (voiceFile != null && voiceFile.isFile && voiceFile.extension.equals("mtv", ignoreCase = true)) {
            val resolvedTranscript = transcript?.takeIf { it.isNotBlank() }
                ?: readCompanionTranscript(voiceFile)
                ?: ""
            synchronized(customVoiceFiles) {
                customVoiceFiles[normalized] = voiceFile to resolvedTranscript
            }
        }
        activeVoiceId = normalized
        if (initialized) {
            runCatching { ensureVoiceOpened(normalized) }
        }
    }

    override val capabilities: EngineCapabilities
        get() = EngineCapabilities(
            supportedLanguages = setOf("auto", "ja", "japanese", "en", "en-gb", "zh", "ko", "fr", "de", "es", "pt", "it"),
            nativeSampleRate = backend.sampleRate,
            supportsStyleInstruct = false,
            supportsStreaming = true,
            requiresReferenceAudio = false,
        )

    override val isReady: Boolean
        get() = initialized

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig): Unit = withContext(Dispatchers.IO) {
        val dir = requireNotNull(modelDir) {
            "modelDir is required for $ENGINE_ID. Download neuphonic/neutts-mini-1 to models/$ENGINE_ID/."
        }
        require(dir.isDirectory) { "NeuTTS Mini 1 model directory does not exist: ${dir.absolutePath}" }
        validateModelDir(dir)

        runtimeConfig = config
        loadedModelDir = dir
        backend.load(
            modelDir = dir,
            cpuThreads = if (config.neuTtsAutoThreads) 0 else config.cpuThreads,
        )
        initialized = true

        val initialVoice = normalizeVoiceId(config.defaultVoiceId) ?: DEFAULT_VOICE_ID
        activeVoiceId = initialVoice
        ensureVoiceOpened(initialVoice)
        Unit
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile): Unit = withContext(Dispatchers.IO) {
        check(initialized) { "$ENGINE_ID must be initialized before loading a voice profile" }
        val normalized = normalizeVoiceId(profile.id) ?: DEFAULT_VOICE_ID

        // 1. Pre-encoded .mtv file provided directly
        val directMtv = listOfNotNull(profile.cachedEmbeddingPath, profile.referenceWavPath)
            .firstOrNull { it.isFile && it.extension.equals("mtv", ignoreCase = true) }
        if (directMtv != null) {
            val transcript = profile.referenceTranscript?.takeIf { it.isNotBlank() }
                ?: readCompanionTranscript(directMtv)
                ?: ""
            synchronized(customVoiceFiles) {
                customVoiceFiles[normalized] = directMtv to transcript
            }
            activeVoiceId = normalized
            ensureVoiceOpened(normalized)
            return@withContext
        }

        // 2. Reference WAV + transcript -> on-device voice cloning via neutts-voice-encoder-q8_0.gguf
        val refWav = profile.referenceWavPath?.takeIf { it.isFile && it.extension.equals("wav", ignoreCase = true) }
        val refTranscript = profile.referenceTranscript?.trim().orEmpty()
        val modelDir = loadedModelDir
        if (refWav != null && refTranscript.isNotBlank() && modelDir != null) {
            val encoderFile = findVoiceEncoderFile(modelDir)
            if (encoderFile != null) {
                val outMtv = profile.cachedEmbeddingPath
                    ?: File(modelDir, "voices/cloned_${normalized}.mtv")
                if (!outMtv.isFile) {
                    val (samples, sr) = readMonoWavFloat(refWav)
                    val lang = mapLanguageCode(profile.language.ifBlank { runtimeConfig.neuTtsLanguage })
                    backend.createVoiceFromWav(
                        encoderFile = encoderFile,
                        samples = samples,
                        sampleRate = sr,
                        transcript = refTranscript,
                        language = lang,
                        outMtvFile = outMtv,
                    )
                    File(outMtv.parentFile, "${outMtv.nameWithoutExtension}.txt").writeText(refTranscript)
                }
                synchronized(customVoiceFiles) {
                    customVoiceFiles[normalized] = outMtv to refTranscript
                }
                activeVoiceId = normalized
                ensureVoiceOpened(normalized)
                return@withContext
            }
        }

        // 3. Built-in or modelDir voice ID
        activeVoiceId = normalized
        ensureVoiceOpened(normalized)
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

        val lang = if (request.language.isBlank() || request.language.equals("auto", ignoreCase = true)) {
            mapLanguageCode(runtimeConfig.neuTtsLanguage.ifBlank { "ja" })
        } else {
            mapLanguageCode(request.language)
        }
        val rawText = prepareTextForSynthesis(
            rawText = request.text,
            language = lang,
            enableJapaneseNormalization = runtimeConfig.enableJapaneseNormalization,
        )
        if (rawText.isBlank()) {
            trySend(PcmAudioChunk(seqNo = 0, sampleRate = backend.sampleRate, pcmBytes = ByteArray(0), isLast = true))
            close()
            return@callbackFlow
        }

        val explicitVoice = normalizeVoiceId(request.voiceId)
        val voiceId = explicitVoice ?: resolveVoiceForLanguage(activeVoiceId, lang)
        val sr = backend.sampleRate
        val seed = runtimeConfig.neuTtsSeed.coerceAtLeast(0L)
        val segments = splitForMaxDuration(rawText, language = lang)
        var seqNo = 0
        var anyNonSilent = false
        var completedNormally = false

        withContext(Dispatchers.Default) {
            try {
                val openedKey = ensureVoiceOpened(voiceId)
                for (segment in segments) {
                    if (cancelFlag.get()) break
                    backend.speakStream(
                        voiceKey = openedKey,
                        text = segment,
                        language = lang,
                        seed = seed,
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
                }
                if (!cancelFlag.get()) {
                    if (seqNo > 0) {
                        check(anyNonSilent) { "NeuTTS Mini 1 produced near-zero digital silence" }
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
                if (cancelFlag.get()) close() else close(t)
            }
        }

        awaitClose {
            if (!completedNormally) {
                cancelFlag.set(true)
            }
        }
    }

    override suspend fun release() = withContext(Dispatchers.IO) {
        initialized = false
        loadedModelDir = null
        synchronized(customVoiceFiles) { customVoiceFiles.clear() }
        backend.close()
    }

    private fun ensureVoiceOpened(voiceId: String): String {
        val dir = loadedModelDir

        // 1. Custom registered .mtv
        val custom = synchronized(customVoiceFiles) { customVoiceFiles[voiceId] }
        if (custom != null && custom.first.isFile) {
            val lang = mapLanguageCode(runtimeConfig.neuTtsLanguage)
            backend.openVoice(voiceId, custom.first, custom.second, lang)
            return voiceId
        }

        // 2. Local .mtv inside modelDir/voices/ or modelDir/
        if (dir != null) {
            val localCandidates = listOf(
                File(dir, "voices/$voiceId.mtv"),
                File(dir, "$voiceId.mtv"),
            )
            val localMtv = localCandidates.firstOrNull { it.isFile }
            if (localMtv != null) {
                val spec = BUILTIN_VOICES_BY_ID[voiceId]
                val transcript = readCompanionTranscript(localMtv)
                    ?: spec?.transcript
                    ?: ""
                val voiceLang = spec?.language ?: mapLanguageCode(runtimeConfig.neuTtsLanguage)
                backend.openVoice(voiceId, localMtv, transcript, voiceLang)
                return voiceId
            }
        }

        // 3. Bundled APK asset preset voice (haruka / kenji / amelia / oscar)
        val spec = BUILTIN_VOICES_BY_ID[voiceId] ?: BUILTIN_VOICES.first()
        val bundledFile = backend.resolveBundledVoiceFile(spec.id)
            ?: throw IllegalStateException(
                "NeuTTS voice '${spec.id}.mtv' not found in modelDir or bundled assets.",
            )
        backend.openVoice(spec.id, bundledFile, spec.transcript, spec.language)
        return spec.id
    }

    private fun normalizeVoiceId(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty() ||
            trimmed.equals("default", ignoreCase = true) ||
            trimmed.equals(VoiceProfileStore.DEFAULT_MOCK_VOICE_ID, ignoreCase = true)
        ) {
            return null
        }
        return trimmed.lowercase(Locale.ROOT)
    }

    companion object {
        const val ENGINE_ID = "neutts-mini-1"
        const val DEFAULT_VOICE_ID = "haruka"
        const val NATIVE_SAMPLE_RATE = 24_000
        const val HARD_MAX_DURATION_SEC = 30.0
        const val TARGET_MAX_DURATION_SEC = 20.0
        const val MAX_JA_CHARS_PER_CALL = 100
        const val MAX_NON_JA_CHARS_PER_CALL = 220
        private const val JA_CONSERVATIVE_MORAE_PER_SEC = 5.2
        private const val NON_JA_CONSERVATIVE_CHARS_PER_SEC = 11.0
        private const val DIGITAL_SILENCE_RMS_THRESHOLD = 1e-4

        private val CLOSING_BRACKETS_AND_QUOTES = setOf('」', '』', '）', ')', '】', '》', '”', '’', '"', '\'')
        private val SENTENCE_END_PUNCT = setOf('。', '！', '？', '!', '?', '\n')
        private val CLAUSE_PUNCT = setOf('、', '，', ',', '；', ';', '：', ':', '　')
        private val SMALL_KANA_CHARS = setOf(
            'ぁ', 'ぃ', 'ぅ', 'ぇ', 'ぉ', 'ゃ', 'ゅ', 'ょ', 'ゎ',
            'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ャ', 'ュ', 'ョ', 'ヮ',
        )
        private val NO_LINE_START_CHARS = SMALL_KANA_CHARS + setOf(
            'ー', 'っ', 'ッ', '々', '。', '、', '！', '？', '!', '?', '.', ',', '，', '；', '：',
        ) + CLOSING_BRACKETS_AND_QUOTES

        val BUILTIN_VOICES: List<NeuTtsBuiltinVoiceSpec> = listOf(
            NeuTtsBuiltinVoiceSpec(
                id = "haruka",
                displayName = "Haruka (日本語・女性・標準)",
                language = "ja",
                locale = "ja-JP",
                gender = "female",
                transcript = "この共鳴では、磁場と電波の作用で",
                description = "NeuTTS Mini 1 公式日本語女性ボイス (.mtv 同梱)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "ren",
                displayName = "Ren (日本語・男性・v2.1標準)",
                language = "ja",
                locale = "ja-JP",
                gender = "male",
                transcript = "そのため、単にラベルとして表記が追加されがちです",
                description = "NeuTTS 2.1 公式日本語男性ボイス (.mtv 同梱・ノイズ除去済)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "kenji",
                displayName = "Kenji (日本語・男性・v2.0互換)",
                language = "ja",
                locale = "ja-JP",
                gender = "male",
                transcript = "昆虫という呼称を正式な意味で使用しています。",
                description = "NeuTTS 2.0 日本語男性ボイス (.mtv 同梱・互換維持)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "nora",
                displayName = "Nora (英語・女性・v2.1標準)",
                language = "en",
                locale = "en-US",
                gender = "female",
                transcript = "The cell is the basic unit of all living things, and all organisms are",
                description = "NeuTTS 2.1 公式英語女性ボイス (.mtv 同梱・ノイズ除去済)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "arthur",
                displayName = "Arthur (英語・男性・v2.1標準)",
                language = "en",
                locale = "en-GB",
                gender = "male",
                transcript = "People look, but no one ever finds it.",
                description = "NeuTTS 2.1 公式英語男性ボイス (.mtv 同梱・ノイズ除去済)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "amelia",
                displayName = "Amelia (英語・女性・v2.0互換)",
                language = "en",
                locale = "en-US",
                gender = "female",
                transcript = "It is part of the National Underground Railroad Network",
                description = "NeuTTS 2.0 英語女性ボイス (.mtv 同梱・互換維持)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "oscar",
                displayName = "Oscar (英語・男性・v2.0互換)",
                language = "en",
                locale = "en-US",
                gender = "male",
                transcript = "Bitcoin mining can be done with graphics cards",
                description = "NeuTTS 2.0 英語男性ボイス (.mtv 同梱・互換維持)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "valeria",
                displayName = "Valeria (スペイン語・女性・v2.1標準)",
                language = "es",
                locale = "es-ES",
                gender = "female",
                transcript = "cella, que quiere decir cuarto pequeño.",
                description = "NeuTTS 2.1 公式スペイン語女性ボイス (.mtv 同梱・ノイズ除去済)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "javier",
                displayName = "Javier (スペイン語・男性・v2.1標準)",
                language = "es",
                locale = "es-ES",
                gender = "male",
                transcript = "Calificó de «habladuría política y boberías»",
                description = "NeuTTS 2.1 公式スペイン語男性ボイス (.mtv 同梱・ノイズ除去済)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "lucia",
                displayName = "Lucia (スペイン語・女性・v2.0互換)",
                language = "es",
                locale = "es-ES",
                gender = "female",
                transcript = "en las aves que todavía las asemejan a los dinosaurios.",
                description = "NeuTTS 2.0 スペイン語女性ボイス (.mtv 同梱・互換維持)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "carmen",
                displayName = "Carmen (スペイン語・女性2・v2.0互換)",
                language = "es",
                locale = "es-ES",
                gender = "female",
                transcript = "Un ejemplo es visitar, tomar fotografías",
                description = "NeuTTS 2.0 スペイン語女性ボイス (.mtv 同梱・互換維持)",
            ),
            NeuTtsBuiltinVoiceSpec(
                id = "diego",
                displayName = "Diego (スペイン語・男性・v2.0互換)",
                language = "es",
                locale = "es-ES",
                gender = "male",
                transcript = "Sus adeptos se proponen adoptar ciertas formas de vida",
                description = "NeuTTS 2.0 スペイン語男性ボイス (.mtv 同梱・互換維持)",
            ),
        )

        val BUILTIN_VOICES_BY_ID: Map<String, NeuTtsBuiltinVoiceSpec> =
            BUILTIN_VOICES.associateBy { it.id }

        fun defaultVoiceIdForLanguage(lang: String): String = when (mapLanguageCode(lang).substringBefore('-')) {
            "en" -> "nora"
            "es" -> "valeria"
            else -> DEFAULT_VOICE_ID
        }

        internal fun resolveVoiceForLanguage(activeVoiceId: String, lang: String): String {
            val spec = BUILTIN_VOICES_BY_ID[activeVoiceId] ?: return activeVoiceId
            val targetLang = mapLanguageCode(lang).substringBefore('-')
            return if (spec.language.equals(targetLang, ignoreCase = true)) {
                activeVoiceId
            } else {
                defaultVoiceIdForLanguage(targetLang)
            }
        }

        fun findBackboneFile(dir: File): File? =
            dir.listFiles()?.firstOrNull { f ->
                f.isFile && f.extension.equals("gguf", ignoreCase = true) &&
                    f.name.lowercase(Locale.ROOT).contains("backbone")
            }

        fun findDecoderFile(dir: File): File? =
            dir.listFiles()?.firstOrNull { f ->
                f.isFile && f.extension.equals("gguf", ignoreCase = true) &&
                    f.name.lowercase(Locale.ROOT).contains("decoder")
            }

        fun findVoiceEncoderFile(dir: File): File? =
            dir.listFiles()?.firstOrNull { f ->
                f.isFile && f.extension.equals("gguf", ignoreCase = true) &&
                    f.name.lowercase(Locale.ROOT).contains("encoder")
            }

        fun hasJapaneseDictionary(dir: File): Boolean =
            File(dir, "japanese/sys.dic").isFile

        fun validateModelDir(dir: File) {
            require(findBackboneFile(dir) != null && findDecoderFile(dir) != null) {
                "No neutts-backbone-*.gguf / neutts-decoder-*.gguf found in ${dir.absolutePath}. " +
                    "Download neuphonic/neutts-mini-1 (backbone + decoder + japanese/ dictionary)."
            }
        }

        internal fun mapLanguageCode(tag: String): String = when (tag.trim().lowercase(Locale.ROOT)) {
            "en-gb", "en_gb" -> "en-GB"
            "en", "en-us", "en_us", "english" -> "en"
            "zh", "zh-cn", "zh-tw", "chinese" -> "zh"
            "ko", "ko-kr", "korean" -> "ko"
            "fr", "fr-fr", "french" -> "fr"
            "de", "de-de", "german" -> "de"
            "es", "es-es", "spanish" -> "es"
            "pt", "pt-br", "pt-pt", "portuguese" -> "pt"
            "it", "it-it", "italian" -> "it"
            else -> "ja"
        }

        /**
         * Prepares input text for NeuTTS Mini 1 synthesis:
         *  - Non-Japanese languages: returned trimmed without Japanese normalization.
         *  - Japanese (`lang == "ja"`):
         *    - When [enableJapaneseNormalization] is `true`, runs full [JapaneseTextNormalizer.normalize]
         *      with `katakanaEnglish = true` (phone numbers, slash dates, currency/time/units, glossary,
         *      and English-to-Katakana conversion).
         *    - When [enableJapaneseNormalization] is `false` (recommended default so built-in ICU 78.3 +
         *      Open JTalk 1.11 handles dates, times, currency, decimals, and `%` natively), still applies
         *      targeted NeuTTS-safe guards: hyphenated phone number -> space normalization and
         *      English-to-Katakana conversion for embedded English proper nouns.
         */
        internal fun prepareTextForSynthesis(
            rawText: String,
            language: String,
            enableJapaneseNormalization: Boolean,
        ): String {
            val trimmed = rawText.trim()
            if (trimmed.isEmpty()) return ""
            if (mapLanguageCode(language) != "ja") return trimmed
            return if (enableJapaneseNormalization) {
                JapaneseTextNormalizer.normalize(trimmed, katakanaEnglish = true).trim()
            } else {
                val phoneSafe = JapaneseTextNormalizer.normalizePhoneNumbers(trimmed)
                EnglishToKatakanaConverter.convert(phoneSafe).trim()
            }
        }

        internal fun defaultMaxCharsForLanguage(language: String): Int =
            if (mapLanguageCode(language) == "ja") MAX_JA_CHARS_PER_CALL else MAX_NON_JA_CHARS_PER_CALL

        /**
         * Conservative speech duration estimate (seconds) used to guard against NeuTTS Mini 1's
         * hard 30-second per-call generation cap. Deliberately weights Kanji (~2.2 morae), digits
         * (~2.0 morae), and punctuation pauses conservatively so slow cadence or Kanji-heavy text
         * never gets silently truncated.
         */
        internal fun estimateSpeechDurationSeconds(text: String, language: String = "ja"): Double {
            if (text.isBlank()) return 0.0
            val isJa = mapLanguageCode(language) == "ja" || text.any { isKanji(it) || isKana(it) }
            if (!isJa) {
                var secs = 0.0
                for (ch in text) {
                    secs += when {
                        ch in SENTENCE_END_PUNCT || ch == '.' -> 0.45
                        ch in CLAUSE_PUNCT -> 0.20
                        ch.isWhitespace() -> 0.04
                        ch.isDigit() -> 0.35
                        else -> 1.0 / NON_JA_CONSERVATIVE_CHARS_PER_SEC
                    }
                }
                return secs
            }
            var morae = 0.0
            for (ch in text) {
                morae += when {
                    ch in SENTENCE_END_PUNCT -> 3.0
                    ch in CLAUSE_PUNCT || ch == '・' -> 1.5
                    ch.isWhitespace() -> 0.4
                    isKanji(ch) -> 2.2
                    ch in '0'..'9' || ch in '０'..'９' -> 2.0
                    ch in SMALL_KANA_CHARS -> 0.3
                    isKana(ch) -> 1.0
                    ch in 'A'..'Z' || ch in 'a'..'z' || ch in 'Ａ'..'Ｚ' || ch in 'ａ'..'ｚ' -> 0.6
                    ch in CLOSING_BRACKETS_AND_QUOTES || ch == '「' || ch == '『' || ch == '（' || ch == '(' -> 0.3
                    else -> 0.8
                }
            }
            return morae / JA_CONSERVATIVE_MORAE_PER_SEC
        }

        /**
         * NeuTTS Mini 1 caps each single synthesis call at 30 seconds.
         * Keep short/medium utterances in a single call for lowest TTFA, and split longer inputs
         * conservatively below [targetMaxDurationSec] (default 20s) and [maxChars] along:
         *  1. Sentence boundaries (`。`, `！`, `？`, `!`, `?`, `\n`, and sentence-ending `.`)
         *  2. Clause boundaries (`、`, `,`, `；`, `：`, `　`, safe spaces that never split digit groups)
         *  3. Safe hard split avoiding surrogate pairs and orphan small kana / closing punctuation
         */
        internal fun splitForMaxDuration(
            text: String,
            maxChars: Int = -1,
            language: String = "ja",
            targetMaxDurationSec: Double = TARGET_MAX_DURATION_SEC,
        ): List<String> {
            val cleaned = text.trim()
            if (cleaned.isEmpty()) return emptyList()
            val effectiveMaxChars = (if (maxChars > 0) maxChars else defaultMaxCharsForLanguage(language))
                .coerceAtLeast(10)
            val effectiveMaxSec = targetMaxDurationSec.coerceIn(5.0, HARD_MAX_DURATION_SEC - 2.0)

            fun fitsBudget(piece: String): Boolean =
                piece.length <= effectiveMaxChars &&
                    estimateSpeechDurationSeconds(piece, language) <= effectiveMaxSec

            if (fitsBudget(cleaned)) return listOf(cleaned)

            val atomicUnits = ArrayList<String>()
            for (sentence in splitIntoSentences(cleaned)) {
                if (fitsBudget(sentence)) {
                    atomicUnits.add(sentence)
                } else {
                    atomicUnits.addAll(splitOversizedSentence(sentence, ::fitsBudget))
                }
            }

            if (atomicUnits.isEmpty()) return listOf(cleaned)

            val packed = ArrayList<String>()
            var current = ""
            for (unit in atomicUnits) {
                if (unit.isBlank()) continue
                if (current.isEmpty()) {
                    current = unit
                    continue
                }
                val separator = if (needsSpaceBetween(current, unit)) " " else ""
                val candidate = current + separator + unit
                if (fitsBudget(candidate)) {
                    current = candidate
                } else {
                    packed.add(current)
                    current = unit
                }
            }
            if (current.isNotEmpty()) packed.add(current)
            return packed.ifEmpty { listOf(cleaned) }
        }

        private fun splitIntoSentences(text: String): List<String> {
            val sentences = ArrayList<String>()
            val buf = StringBuilder()
            var i = 0
            while (i < text.length) {
                val ch = text[i]
                if (ch == '\n') {
                    val piece = buf.toString().trim()
                    if (piece.isNotEmpty()) sentences.add(piece)
                    buf.setLength(0)
                    i++
                    continue
                }
                buf.append(ch)
                val isPeriodEnd = ch == '.' && (
                    i == text.lastIndex ||
                        text[i + 1].isWhitespace() ||
                        text[i + 1] in CLOSING_BRACKETS_AND_QUOTES
                    )
                val isSentenceEnd = (ch in SENTENCE_END_PUNCT) || isPeriodEnd
                if (isSentenceEnd) {
                    // Keep consecutive terminators (e.g. `?!`, `!!`) and closing brackets/quotes attached
                    while (i + 1 < text.length && (
                            text[i + 1] in SENTENCE_END_PUNCT ||
                                text[i + 1] == '.' ||
                                text[i + 1] in CLOSING_BRACKETS_AND_QUOTES
                            )
                    ) {
                        if (text[i + 1] == '\n') break
                        i++
                        buf.append(text[i])
                    }
                    val piece = buf.toString().trim()
                    if (piece.isNotEmpty()) sentences.add(piece)
                    buf.setLength(0)
                }
                i++
            }
            val tail = buf.toString().trim()
            if (tail.isNotEmpty()) sentences.add(tail)
            return sentences
        }

        private fun splitOversizedSentence(
            sentence: String,
            fitsBudget: (String) -> Boolean,
        ): List<String> {
            // 1. Split along strong clause punctuation (、, ，, ,, ;, :, full-width space)
            val clauses = splitByDelimiter(sentence) { idx, ch -> ch in CLAUSE_PUNCT }
            val result = ArrayList<String>()
            for (clause in clauses) {
                if (fitsBudget(clause)) {
                    result.add(clause)
                } else {
                    // 2. Split along safe ASCII spaces without splitting space-separated phone digit groups
                    val spaceParts = splitByDelimiter(clause) { idx, ch ->
                        ch == ' ' && !isBetweenDigits(clause, idx)
                    }
                    for (part in spaceParts) {
                        if (fitsBudget(part)) {
                            result.add(part)
                        } else {
                            // 3. Last-resort safe hard split
                            result.addAll(hardSplitPiece(part, fitsBudget))
                        }
                    }
                }
            }
            return result
        }

        private fun splitByDelimiter(
            text: String,
            isSplitChar: (index: Int, ch: Char) -> Boolean,
        ): List<String> {
            val pieces = ArrayList<String>()
            val buf = StringBuilder()
            var i = 0
            while (i < text.length) {
                val ch = text[i]
                buf.append(ch)
                if (isSplitChar(i, ch)) {
                    while (i + 1 < text.length && text[i + 1] in CLOSING_BRACKETS_AND_QUOTES) {
                        i++
                        buf.append(text[i])
                    }
                    val piece = buf.toString().trim()
                    if (piece.isNotEmpty()) pieces.add(piece)
                    buf.setLength(0)
                }
                i++
            }
            val tail = buf.toString().trim()
            if (tail.isNotEmpty()) pieces.add(tail)
            return pieces
        }

        private fun hardSplitPiece(
            piece: String,
            fitsBudget: (String) -> Boolean,
        ): List<String> {
            val out = ArrayList<String>()
            var remaining = piece.trim()
            while (remaining.isNotEmpty()) {
                if (fitsBudget(remaining)) {
                    out.add(remaining)
                    break
                }
                var cut = remaining.length - 1
                while (cut > 1 && !fitsBudget(remaining.substring(0, cut))) {
                    cut--
                }
                // Avoid splitting inside a UTF-16 surrogate pair
                if (cut > 1 && Character.isHighSurrogate(remaining[cut - 1])) {
                    cut--
                }
                // Avoid stranding small kana, prolonged mark, or closing punctuation at start of next chunk
                var adjusted = cut
                while (adjusted > 2 && remaining[adjusted] in NO_LINE_START_CHARS) {
                    adjusted--
                }
                val finalCut = if (adjusted > 1) adjusted else cut.coerceAtLeast(1)
                val head = remaining.substring(0, finalCut).trim()
                if (head.isNotEmpty()) out.add(head)
                remaining = remaining.substring(finalCut).trim()
            }
            return out
        }

        private fun isBetweenDigits(text: String, spaceIdx: Int): Boolean {
            if (spaceIdx <= 0 || spaceIdx >= text.lastIndex) return false
            val prev = text[spaceIdx - 1]
            val next = text[spaceIdx + 1]
            return (prev in '0'..'9' || prev in '０'..'９') &&
                (next in '0'..'9' || next in '０'..'９')
        }

        private fun needsSpaceBetween(left: String, right: String): Boolean {
            val lastLeft = left.lastOrNull() ?: return false
            val firstRight = right.firstOrNull() ?: return false
            val leftAscii = lastLeft.code < 128 && (lastLeft.isLetterOrDigit() || lastLeft in ".!?,;:")
            val rightAscii = firstRight.code < 128 && firstRight.isLetterOrDigit()
            return leftAscii && rightAscii
        }

        private fun isKanji(ch: Char): Boolean {
            val code = ch.code
            return (code in 0x4E00..0x9FFF) ||
                (code in 0x3400..0x4DBF) ||
                (code in 0xF900..0xFAFF) ||
                ch == '々' || ch == 'ヶ' || ch == 'ヵ' || ch == '〇'
        }

        private fun isKana(ch: Char): Boolean {
            val code = ch.code
            return (code in 0x3040..0x309F) || (code in 0x30A0..0x30FF)
        }

        private fun readCompanionTranscript(mtvFile: File): String? {
            val txt = File(mtvFile.parentFile, "${mtvFile.nameWithoutExtension}.txt")
            return txt.takeIf { it.isFile }?.readText(Charsets.UTF_8)?.trim()?.takeIf { it.isNotEmpty() }
        }

        private fun readMonoWavFloat(wavFile: File): Pair<FloatArray, Int> {
            val bytes = wavFile.readBytes()
            require(bytes.size >= 44) { "Invalid WAV file (too short): ${wavFile.name}" }
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            var offset = 12
            var sampleRate = 24_000
            var channels = 1
            var bitsPerSample = 16
            var audioFormat = 1
            var dataOffset = -1
            var dataSize = 0
            while (offset + 8 <= bytes.size) {
                val chunkId = String(bytes, offset, 4, Charsets.US_ASCII)
                val chunkSize = bb.getInt(offset + 4)
                val body = offset + 8
                if (chunkId == "fmt " && body + 16 <= bytes.size) {
                    audioFormat = bb.getShort(body).toInt() and 0xFFFF
                    channels = (bb.getShort(body + 2).toInt() and 0xFFFF).coerceAtLeast(1)
                    sampleRate = bb.getInt(body + 4)
                    bitsPerSample = bb.getShort(body + 14).toInt() and 0xFFFF
                } else if (chunkId == "data") {
                    dataOffset = body
                    dataSize = chunkSize.coerceAtMost(bytes.size - body)
                    break
                }
                offset = body + chunkSize + (chunkSize and 1)
            }
            require(dataOffset >= 0 && dataSize > 0) { "WAV data chunk missing: ${wavFile.name}" }
            val bytesPerSample = (bitsPerSample / 8).coerceAtLeast(1)
            val totalFrames = dataSize / (bytesPerSample * channels)
            val out = FloatArray(totalFrames)
            for (i in 0 until totalFrames) {
                var sum = 0f
                for (ch in 0 until channels) {
                    val pos = dataOffset + (i * channels + ch) * bytesPerSample
                    val v = when {
                        audioFormat == 3 && bitsPerSample == 32 -> bb.getFloat(pos)
                        bitsPerSample == 16 -> bb.getShort(pos) / 32768.0f
                        else -> 0f
                    }
                    sum += v
                }
                out[i] = (sum / channels).coerceIn(-1f, 1f)
            }
            return out to sampleRate
        }

        private fun floatToPcm16Le(samples: FloatArray): ByteArray {
            val out = ByteArray(samples.size * 2)
            val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
            for (s in samples) {
                val clamped = s.coerceIn(-1.0f, 1.0f)
                bb.putShort((clamped * 32767.0f).roundToInt().toShort())
            }
            return out
        }

        private fun computeRms(samples: FloatArray): Double {
            if (samples.isEmpty()) return 0.0
            var sumSq = 0.0
            for (s in samples) sumSq += s.toDouble() * s.toDouble()
            return sqrt(sumSq / samples.size)
        }
    }
}
