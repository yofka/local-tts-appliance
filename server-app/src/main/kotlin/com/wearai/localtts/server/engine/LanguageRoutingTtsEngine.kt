package com.wearai.localtts.server.engine

import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

/**
 * Composite [TtsEngine] that routes Japanese (`ja`) utterances to a configurable primary engine
 * (e.g. Irodori-TTS or chibi-tts) and English / Spanish (`en` / `es`) utterances to a configurable
 * secondary multilingual engine (e.g. NeuTTS Mini 1, LFM3-Audio-2B, Google TTS, or Qwen3-TTS).
 *
 * Key properties:
 *  - Language resolution: honors explicit `request.language` (`ja`/`en`/`es`) first; when omitted
 *    or `"auto"`, runs either [LanguageDetectionMode.PURE_KOTLIN] or [LanguageDetectionMode.ML_KIT].
 *  - Load policy: supports both [RoutingLoadPolicy.EAGER] (loads both engines on server startup
 *    for 0 ms language-switch latency) and [RoutingLoadPolicy.LAZY] (defers loading the EN/ES
 *    engine until the first non-Japanese utterance arrives).
 *  - Deduplication: if [jaEngineId] == [nonJaEngineId], shares a single engine instance with zero
 *    duplicate weight loading while still performing automatic language detection & per-language
 *    voice selection.
 *  - Sample rate normalization: normalizes output PCM16LE to 24,000 Hz mono (zero-copy when the
 *    active sub-engine already outputs 24 kHz) so WebSocket streaming and Android System TTS stay
 *    seamless across random ja/en/es transitions.
 */
class LanguageRoutingTtsEngine(
    val jaEngineId: String,
    val nonJaEngineId: String,
    private val engineFactory: (engineId: String) -> TtsEngine,
    private val modelDirResolver: (engineId: String) -> File?,
    private val detectorFactory: (LanguageDetectionMode) -> TextLanguageDetector = { mode ->
        when (mode) {
            LanguageDetectionMode.PURE_KOTLIN -> PureKotlinLanguageDetector()
            LanguageDetectionMode.ML_KIT -> MlKitLanguageDetector()
        }
    },
    private val onSubEngineInitialized: suspend (engine: TtsEngine, engineId: String, isJaPrimary: Boolean) -> Unit = { _, _, _ -> },
) : TtsEngine {

    private val nonJaInitMutex = Mutex()

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var runtimeConfig: EngineRuntimeConfig = EngineRuntimeConfig()

    @Volatile
    private var jaEngine: TtsEngine? = null

    @Volatile
    private var nonJaEngine: TtsEngine? = null

    @Volatile
    private var detector: TextLanguageDetector = PureKotlinLanguageDetector()

    @Volatile
    private var enVoiceId: String = ""

    @Volatile
    private var esVoiceId: String = ""

    @Volatile
    private var lastRouteSummary: String = "未推論"

    val sharesSingleEngine: Boolean
        get() = jaEngineId == nonJaEngineId

    val currentJaEngine: TtsEngine?
        get() = jaEngine

    val currentNonJaEngine: TtsEngine?
        get() = if (sharesSingleEngine) jaEngine else nonJaEngine

    override val id: String
        get() = jaEngineId

    override val capabilities: EngineCapabilities
        get() {
            val jaCaps = jaEngine?.capabilities
            return EngineCapabilities(
                supportedLanguages = setOf("auto", "ja", "japanese", "en", "english", "es", "spanish") +
                    (jaCaps?.supportedLanguages ?: emptySet()),
                nativeSampleRate = TARGET_SAMPLE_RATE,
                supportsStyleInstruct = jaCaps?.supportsStyleInstruct ?: false,
                supportsStreaming = true,
                requiresReferenceAudio = false,
            )
        }

    override val isReady: Boolean
        get() = initialized && (jaEngine?.isReady == true)

    val runtimeDiagnostics: String
        get() {
            val cfg = runtimeConfig
            val nonJaState = when {
                sharesSingleEngine -> "shared"
                nonJaEngine?.isReady == true -> "loaded"
                else -> "lazy-pending"
            }
            val jaDiag = extractSubDiagnostics(jaEngine)
            val nonJaDiag = if (sharesSingleEngine) "" else extractSubDiagnostics(nonJaEngine)
            return buildString {
                append("Router[ja=").append(jaEngineId)
                append(", en/es=").append(nonJaEngineId).append("(").append(nonJaState).append(")")
                append(", load=").append(cfg.routingLoadPolicy.tag)
                append(", det=").append(cfg.languageDetectionMode.tag)
                append("] | ").append(lastRouteSummary)
                if (jaDiag.isNotBlank()) {
                    append(" | JA: ").append(jaDiag)
                }
                if (nonJaDiag.isNotBlank()) {
                    append(" | EN/ES: ").append(nonJaDiag)
                }
            }
        }

    fun updateNonJaVoices(enVoice: String?, esVoice: String?) {
        if (enVoice != null) enVoiceId = enVoice.trim()
        if (esVoice != null) esVoiceId = esVoice.trim()
    }

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) = withContext(Dispatchers.IO) {
        release()
        runtimeConfig = config
        enVoiceId = config.routingEnVoiceId.trim()
        esVoiceId = config.routingEsVoiceId.trim()
        detector = detectorFactory(config.languageDetectionMode)

        val primary = engineFactory(jaEngineId)
        try {
            val primaryDir = modelDir ?: modelDirResolver(jaEngineId)
            primary.initialize(primaryDir, config)
            onSubEngineInitialized(primary, jaEngineId, true)
            jaEngine = primary

            if (!sharesSingleEngine && config.routingLoadPolicy == RoutingLoadPolicy.EAGER) {
                val secondary = engineFactory(nonJaEngineId)
                try {
                    val secondaryDir = modelDirResolver(nonJaEngineId)
                    val secondaryCfg = buildNonJaRuntimeConfig(config)
                    secondary.initialize(secondaryDir, secondaryCfg)
                    onSubEngineInitialized(secondary, nonJaEngineId, false)
                    nonJaEngine = secondary
                } catch (t: Throwable) {
                    runCatching { secondary.release() }
                    throw t
                }
            }
            lastRouteSummary = "待機中 (ja=$jaEngineId, en/es=$nonJaEngineId/${config.routingLoadPolicy.tag})"
            initialized = true
        } catch (t: Throwable) {
            runCatching { primary.release() }
            jaEngine = null
            runCatching { nonJaEngine?.release() }
            nonJaEngine = null
            runCatching { detector.close() }
            initialized = false
            throw t
        }
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile): Unit = withContext(Dispatchers.IO) {
        check(initialized) { "LanguageRoutingTtsEngine is not initialized" }
        val lang = LanguageTagNormalizer.normalizeExplicit(profile.language)
        if (lang == "en" || lang == "es") {
            val target = ensureNonJaEngineLoaded()
            target.loadVoiceProfile(profile)
            if (lang == "en") enVoiceId = profile.id else esVoiceId = profile.id
        } else {
            jaEngine?.loadVoiceProfile(profile)
        }
        Unit
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = flow {
        check(initialized) { "LanguageRoutingTtsEngine is not initialized" }
        if (cancelFlag.get()) return@flow

        val resolver = LanguageResolver(detector)
        val resolved = resolver.resolve(request.language, request.text)
        val isJa = LanguageTagNormalizer.isJapanese(resolved.language)

        val targetEngine: TtsEngine
        val effectiveRequest: EngineSynthesisRequest

        if (isJa) {
            targetEngine = checkNotNull(jaEngine) { "Japanese primary engine ($jaEngineId) is not loaded" }
            effectiveRequest = request.copy(language = "ja")
        } else {
            targetEngine = ensureNonJaEngineLoaded()
            val chosenVoice = resolveNonJaVoiceId(
                requestVoiceId = request.voiceId,
                detectedLang = resolved.language,
            )
            effectiveRequest = request.copy(
                language = resolved.language,
                voiceId = chosenVoice,
                // Do not forward Japanese voice-design captions (e.g. Irodori) to the EN/ES engine
                styleInstruct = if (sharesSingleEngine) request.styleInstruct else null,
            )
        }

        val voiceLabel = effectiveRequest.voiceId.ifBlank { "default" }
        lastRouteSummary = "route=${resolved.language}(${resolved.source})->${targetEngine.id}[$voiceLabel]"

        var seqNo = 0
        targetEngine.synthesizeStream(effectiveRequest, cancelFlag).collect { chunk ->
            if (cancelFlag.get()) return@collect
            val normalizedBytes = if (chunk.pcmBytes.isNotEmpty() && chunk.sampleRate != TARGET_SAMPLE_RATE) {
                resamplePcm16Le(chunk.pcmBytes, chunk.sampleRate, TARGET_SAMPLE_RATE)
            } else {
                chunk.pcmBytes
            }
            emit(
                PcmAudioChunk(
                    seqNo = seqNo++,
                    sampleRate = TARGET_SAMPLE_RATE,
                    pcmBytes = normalizedBytes,
                    isLast = chunk.isLast,
                ),
            )
        }
    }

    override suspend fun release() = withContext(Dispatchers.IO) {
        initialized = false
        val primary = jaEngine
        val secondary = nonJaEngine
        jaEngine = null
        nonJaEngine = null
        if (secondary != null && secondary !== primary) {
            runCatching { secondary.release() }
        }
        if (primary != null) {
            runCatching { primary.release() }
        }
        runCatching { detector.close() }
        lastRouteSummary = "解放済み"
    }

    private suspend fun ensureNonJaEngineLoaded(): TtsEngine {
        if (sharesSingleEngine) {
            return checkNotNull(jaEngine) { "Shared engine ($jaEngineId) is not loaded" }
        }
        val existing = nonJaEngine
        if (existing != null && existing.isReady) return existing

        return nonJaInitMutex.withLock {
            val doubleChecked = nonJaEngine
            if (doubleChecked != null && doubleChecked.isReady) return@withLock doubleChecked

            val secondary = engineFactory(nonJaEngineId)
            try {
                val secondaryDir = modelDirResolver(nonJaEngineId)
                val secondaryCfg = buildNonJaRuntimeConfig(runtimeConfig)
                secondary.initialize(secondaryDir, secondaryCfg)
                onSubEngineInitialized(secondary, nonJaEngineId, false)
                nonJaEngine = secondary
                secondary
            } catch (t: Throwable) {
                runCatching { secondary.release() }
                throw IllegalStateException("英・西エンジン ($nonJaEngineId) の初期化に失敗しました: ${t.message}", t)
            }
        }
    }

    private fun buildNonJaRuntimeConfig(base: EngineRuntimeConfig): EngineRuntimeConfig {
        val defaultNonJaVoice = enVoiceId.ifBlank { defaultVoiceFor(nonJaEngineId, "en") }
        return base.copy(
            preferredBackend = base.nonJaBackend,
            enableJapaneseNormalization = false,
            neuTtsLanguage = "en",
            lfm3Language = "en",
            defaultVoiceId = defaultNonJaVoice,
            defaultStyleInstruct = "",
        )
    }

    private fun resolveNonJaVoiceId(requestVoiceId: String, detectedLang: String): String {
        val trimmedReq = requestVoiceId.trim()
        val isPlaceholder = trimmedReq.isEmpty() ||
            trimmedReq.equals("default", ignoreCase = true) ||
            trimmedReq.equals("auto", ignoreCase = true) ||
            trimmedReq.equals(VoiceProfileStore.DEFAULT_MOCK_VOICE_ID, ignoreCase = true) ||
            trimmedReq.startsWith("irodori_", ignoreCase = true) ||
            trimmedReq.equals("yamato", ignoreCase = true) ||
            trimmedReq.equals("mio", ignoreCase = true) ||
            SerifuTtsEngine.BUILTIN_VOICES.any { it.name.equals(trimmedReq, ignoreCase = true) }

        if (!isPlaceholder && isVoiceCompatibleWithEngineAndLang(nonJaEngineId, trimmedReq, detectedLang)) {
            return trimmedReq
        }

        val configured = when (detectedLang) {
            "es" -> esVoiceId
            "en" -> enVoiceId
            else -> enVoiceId
        }
        if (configured.isNotBlank() && !configured.equals("default", ignoreCase = true)) {
            return configured
        }
        return defaultVoiceFor(nonJaEngineId, detectedLang)
    }

    companion object {
        const val TARGET_SAMPLE_RATE = TtsProtocolConstants.DEFAULT_SAMPLE_RATE

        val SUPPORTED_NON_JA_ENGINES: List<String> = listOf(
            NeuTtsMiniEngine.ENGINE_ID,
            PokkaTtsEngine.ENGINE_ID,
            Lfm3AudioGgufEngine.ENGINE_ID,
            GoogleTtsSeedVcEngine.ENGINE_ID,
            "qwen3-tts-mnn",
        )

        fun defaultVoiceFor(engineId: String, language: String): String {
            val lang = LanguageTagNormalizer.normalizeExplicit(language) ?: "en"
            return when (engineId) {
                NeuTtsMiniEngine.ENGINE_ID -> NeuTtsMiniEngine.defaultVoiceIdForLanguage(lang)
                PokkaTtsEngine.ENGINE_ID -> PokkaTtsEngine.defaultVoiceIdForLanguage(lang)
                Lfm3AudioGgufEngine.ENGINE_ID -> when (lang) {
                    "es" -> "es_female"
                    "en" -> "en_female"
                    else -> "ja_female"
                }
                GoogleTtsSeedVcEngine.ENGINE_ID -> EngineVoiceCatalog.AUTO_VOICE_ID
                else -> "default"
            }
        }

        internal fun isVoiceCompatibleWithEngineAndLang(
            engineId: String,
            voiceId: String,
            detectedLang: String,
        ): Boolean {
            val lower = voiceId.lowercase(Locale.ROOT)
            return when (engineId) {
                NeuTtsMiniEngine.ENGINE_ID -> {
                    val spec = NeuTtsMiniEngine.BUILTIN_VOICES_BY_ID[lower]
                    // Allow custom .mtv voices, or built-ins whose language matches detectedLang
                    spec == null || spec.language.equals(detectedLang, ignoreCase = true)
                }
                PokkaTtsEngine.ENGINE_ID -> {
                    val spec = PokkaTtsEngine.BUILTIN_VOICES_BY_ID[lower]
                    // Allow custom .safetensors cloned voices, or built-ins whose language matches detectedLang
                    spec == null || spec.language.equals(detectedLang, ignoreCase = true)
                }
                Lfm3AudioGgufEngine.ENGINE_ID -> {
                    val norm = Lfm3AudioGgufEngine.normalizeVoiceId(lower) ?: return false
                    norm.startsWith("${detectedLang}_")
                }
                GoogleTtsSeedVcEngine.ENGINE_ID -> {
                    // Reject Japanese OS voice names when speaking EN/ES
                    if (detectedLang == "en") !lower.startsWith("ja-") && !lower.startsWith("es-")
                    else if (detectedLang == "es") !lower.startsWith("ja-") && !lower.startsWith("en-")
                    else true
                }
                else -> true
            }
        }

        private fun extractSubDiagnostics(engine: TtsEngine?): String = when (engine) {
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
            is Qwen3TtsMnnEngine -> engine.runtimeDiagnostics
            else -> ""
        }

        /**
         * Lightweight linear PCM16LE mono resampler used only when a sub-engine's native sample
         * rate differs from [TARGET_SAMPLE_RATE] (24 kHz). Zero-copy when rates match.
         */
        internal fun resamplePcm16Le(pcmBytes: ByteArray, srcRate: Int, dstRate: Int): ByteArray {
            if (pcmBytes.size < 2 || srcRate <= 0 || dstRate <= 0 || srcRate == dstRate) {
                return pcmBytes
            }
            val srcSamples = pcmBytes.size / 2
            val dstSamples = ((srcSamples.toLong() * dstRate.toLong()) / srcRate.toLong()).toInt().coerceAtLeast(1)
            val inBuf = ByteBuffer.wrap(pcmBytes, 0, srcSamples * 2).order(ByteOrder.LITTLE_ENDIAN)
            val src = ShortArray(srcSamples)
            for (i in 0 until srcSamples) {
                src[i] = inBuf.short
            }
            val outBytes = ByteArray(dstSamples * 2)
            val outBuf = ByteBuffer.wrap(outBytes).order(ByteOrder.LITTLE_ENDIAN)
            val ratio = srcRate.toDouble() / dstRate.toDouble()
            for (i in 0 until dstSamples) {
                val pos = i * ratio
                val idx0 = pos.toInt().coerceIn(0, srcSamples - 1)
                val idx1 = (idx0 + 1).coerceAtMost(srcSamples - 1)
                val frac = (pos - idx0).toFloat()
                val interpolated = src[idx0] * (1f - frac) + src[idx1] * frac
                outBuf.putShort(interpolated.roundToInt().coerceIn(-32768, 32767).toShort())
            }
            return outBytes
        }
    }
}
