package com.wearai.localtts.server.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlin.random.Random

data class ResolvedSerifuModelFiles(
    val configFile: File?,
    val textOnnx: File,
    val stepOnnx: File,
    val decoderOnnx: File,
    val readingJsonFile: File?,
)

/**
 * Abstraction over ONNX Runtime sessions for `erlidev/serifu-tts` (`text.onnx`, `step.onnx`,
 * `decoder.onnx`) so [SerifuTtsEngine] can be unit-tested on JVM without Android native libs.
 */
interface SerifuInferenceBackend {
    val diagnostics: String

    fun load(
        files: ResolvedSerifuModelFiles,
        config: SerifuConfig,
        cpuThreads: Int,
    )

    fun synthesizeRaw(
        modelInput: SerifuModelInput,
        voiceIndex: Int,
        speed: Float,
        steps: Int,
        seed: Long,
        cancelFlag: AtomicBoolean,
    ): FloatArray

    fun close()
}

/**
 * Production ONNX Runtime CPU backend for `erlidev/serifu-tts` (24 kHz mono, 4-step Euler
 * Flow Matching + Aratako's `Semantic-DACVAE-Japanese-32dim-Fast-Decoder`).
 */
class OnnxSerifuInferenceBackend : SerifuInferenceBackend {

    @Volatile
    private var env: OrtEnvironment? = null

    @Volatile
    private var textSession: OrtSession? = null

    @Volatile
    private var stepSession: OrtSession? = null

    @Volatile
    private var decoderSession: OrtSession? = null

    @Volatile
    private var textInputNames: Set<String> = emptySet()

    @Volatile
    private var latentSize: Int = SerifuTtsEngine.DEFAULT_LATENT_SIZE

    @Volatile
    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    override fun load(
        files: ResolvedSerifuModelFiles,
        config: SerifuConfig,
        cpuThreads: Int,
    ) {
        close()
        val threads = cpuThreads.coerceIn(1, 12)
        val ortEnv = OrtEnvironment.getEnvironment()
        env = ortEnv
        latentSize = config.latentSize.coerceAtLeast(1)

        fun createSession(modelFile: File): OrtSession {
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads)
                setInterOpNumThreads(1)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            return opts.use { ortEnv.createSession(modelFile.absolutePath, it) }
        }

        try {
            val tSess = createSession(files.textOnnx)
            textSession = tSess
            textInputNames = tSess.inputNames.toSet()

            val sSess = createSession(files.stepOnnx)
            stepSession = sSess

            val dSess = createSession(files.decoderOnnx)
            decoderSession = dSess

            _diagnostics = buildString {
                append("Serifu-TTS ONNX CPU (${threads}T)")
                append(" | text=").append(files.textOnnx.name)
                append(", step=").append(files.stepOnnx.name)
                append(", dec=").append(files.decoderOnnx.name)
                append(" | ").append(config.sampleRate).append("Hz")
            }
        } catch (t: Throwable) {
            close()
            throw t
        }
    }

    override fun synthesizeRaw(
        modelInput: SerifuModelInput,
        voiceIndex: Int,
        speed: Float,
        steps: Int,
        seed: Long,
        cancelFlag: AtomicBoolean,
    ): FloatArray {
        val ortEnv = checkNotNull(env) { "Serifu ONNX environment is not initialized" }
        val tSess = checkNotNull(textSession) { "Serifu text.onnx session is not initialized" }
        val sSess = checkNotNull(stepSession) { "Serifu step.onnx session is not initialized" }
        val dSess = checkNotNull(decoderSession) { "Serifu decoder.onnx session is not initialized" }

        if (cancelFlag.get() || modelInput.length == 0) return FloatArray(0)

        val seqLen = modelInput.length.toLong()
        val effSteps = steps.coerceIn(1, 16)
        val effSpeed = speed.coerceIn(0.4f, 2.0f)

        val textInputs = linkedMapOf<String, OnnxTensor>()
        val voiceTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(longArrayOf(voiceIndex.toLong())), longArrayOf(1L))
        try {
            fun addIfAccepted(name: String, data: LongArray) {
                if (name in textInputNames) {
                    textInputs[name] = OnnxTensor.createTensor(
                        ortEnv,
                        LongBuffer.wrap(data),
                        longArrayOf(1L, seqLen),
                    )
                }
            }
            addIfAccepted("symbols", modelInput.symbols)
            addIfAccepted("position", modelInput.position)
            addIfAccepted("drop", modelInput.drop)
            addIfAccepted("boundary", modelInput.boundary)
            addIfAccepted("fall", modelInput.fall)
            textInputs["voice"] = voiceTensor

            val featuresData: FloatArray
            val featuresShape: LongArray
            val durationsData: FloatArray
            val durationsShape: LongArray

            tSess.run(textInputs, setOf("features", "durations")).use { textRes ->
                val featTensor = textRes.get("features").orElseThrow {
                    IllegalStateException("Serifu text.onnx did not return 'features'")
                } as OnnxTensor
                val durTensor = textRes.get("durations").orElseThrow {
                    IllegalStateException("Serifu text.onnx did not return 'durations'")
                } as OnnxTensor
                featuresShape = featTensor.info.shape
                featuresData = extractFloatArray(featTensor)
                durationsShape = durTensor.info.shape
                durationsData = extractFloatArray(durTensor)
            }

            if (cancelFlag.get()) return FloatArray(0)

            // Scale durations by speed and compute latent frame count T = max(2, round(sum(d)))
            var durationSum = 0.0
            for (idx in durationsData.indices) {
                val scaled = durationsData[idx] / effSpeed
                durationsData[idx] = scaled
                durationSum += scaled.toDouble()
            }
            val numFrames = max(2, durationSum.roundToInt())
            val dim = latentSize

            var latents = generateStandardNormal(count = numFrames * dim, seed = seed)
            val latentsShape = longArrayOf(1L, numFrames.toLong(), dim.toLong())

            val featuresTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(featuresData), featuresShape)
            val durationsTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(durationsData), durationsShape)
            val dtTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(floatArrayOf(1.0f / effSteps.toFloat())), longArrayOf(1L))
            try {
                for (stepIdx in 0 until effSteps) {
                    if (cancelFlag.get()) return FloatArray(0)
                    val xTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(latents), latentsShape)
                    val tTensor = OnnxTensor.createTensor(
                        ortEnv,
                        FloatBuffer.wrap(floatArrayOf(stepIdx.toFloat() / effSteps.toFloat())),
                        longArrayOf(1L),
                    )
                    try {
                        val stepInputs = mapOf(
                            "x" to xTensor,
                            "t" to tTensor,
                            "dt" to dtTensor,
                            "features" to featuresTensor,
                            "durations" to durationsTensor,
                            "voice" to voiceTensor,
                        )
                        sSess.run(stepInputs).use { stepRes ->
                            val outTensor = stepRes[0] as OnnxTensor
                            latents = extractFloatArray(outTensor)
                        }
                    } finally {
                        xTensor.close()
                        tTensor.close()
                    }
                }
            } finally {
                featuresTensor.close()
                durationsTensor.close()
                dtTensor.close()
            }

            if (cancelFlag.get()) return FloatArray(0)

            val finalLatentsTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(latents), latentsShape)
            try {
                dSess.run(mapOf("latents" to finalLatentsTensor)).use { decRes ->
                    val audioTensor = decRes[0] as OnnxTensor
                    return extractFloatArray(audioTensor)
                }
            } finally {
                finalLatentsTensor.close()
            }
        } finally {
            for ((k, tensor) in textInputs) {
                if (k != "voice") runCatching { tensor.close() }
            }
            runCatching { voiceTensor.close() }
        }
    }

    override fun close() {
        runCatching { textSession?.close() }
        runCatching { stepSession?.close() }
        runCatching { decoderSession?.close() }
        textSession = null
        stepSession = null
        decoderSession = null
        textInputNames = emptySet()
        env = null
        _diagnostics = "Released"
    }

    companion object {
        private fun extractFloatArray(tensor: OnnxTensor): FloatArray {
            val buf = tensor.floatBuffer
            val arr = FloatArray(buf.remaining())
            buf.get(arr)
            return arr
        }

        internal fun generateStandardNormal(count: Int, seed: Long): FloatArray {
            val rng = Random(seed)
            val out = FloatArray(count)
            var i = 0
            while (i < count) {
                var u1 = rng.nextDouble()
                while (u1 <= 1e-12) u1 = rng.nextDouble()
                val u2 = rng.nextDouble()
                val r = sqrt(-2.0 * ln(u1))
                val theta = 2.0 * PI * u2
                out[i] = (r * cos(theta)).toFloat()
                if (i + 1 < count) {
                    out[i + 1] = (r * kotlin.math.sin(theta)).toFloat()
                }
                i += 2
            }
            return out
        }
    }
}

/**
 * On-device Japanese-only pitch-accent-controllable TTS engine for **Serifu TTS** (`erlidev/serifu-tts`).
 *
 *  - Distilled from `Irodori-TTS v5-Small` (~30M params, ~134 MB Android ONNX pack, CPU-only, 24 kHz mono).
 *  - Six built-in voices: Shiori (栞), Nagi (凪), Koharu (小春), Rin (凛), Toya (冬弥), Gen (玄).
 *  - Supports exact word-level pitch-accent control (`[橋|はし|2|が]`, `[箸|はし|1|が]`, `[端|はし|0|が]`,
 *    inline accented kana `はし'が`, or raw `serifu:` phoneme strings) plus automatic sentence G2P via
 *    Google Mecari / `chibi-yomi` (from sibling `models/chibi-tts/`) and a standalone JMdict
 *    `models/reading.json` fallback — requiring no `haqumei==0.12.4` runtime on Android.
 *  - License: CC BY-SA 4.0 (`Serifu TTS by erlidev`, https://huggingface.co/erlidev/serifu-tts);
 *    `models/decoder.onnx` (`Semantic-DACVAE-Japanese-32dim-Fast-Decoder` by Aratako) is MIT.
 */
class SerifuTtsEngine(
    private val backend: SerifuInferenceBackend = OnnxSerifuInferenceBackend(),
    private val readingConverter: JapaneseKanaReadingConverter? = null,
) : TtsEngine {

    override val id: String = ENGINE_ID

    override val capabilities: EngineCapabilities = EngineCapabilities(
        supportedLanguages = setOf("auto", "ja"),
        nativeSampleRate = NATIVE_SAMPLE_RATE,
        supportsStyleInstruct = false,
        supportsStreaming = true,
        requiresReferenceAudio = false,
    )

    @Volatile
    private var ready: Boolean = false
    override val isReady: Boolean get() = ready

    @Volatile
    private var serifuConfig: SerifuConfig = SerifuConfig()

    @Volatile
    private var voiceIndexById: Map<String, Int> = buildVoiceIndexMap(SerifuFrontend.DEFAULT_VOICES)

    @Volatile
    private var readingDict: Map<String, String> = emptyMap()

    @Volatile
    private var activeVoiceId: String = DEFAULT_VOICE_ID

    @Volatile
    private var activeSpeed: Float = DEFAULT_SPEED

    @Volatile
    private var activeSteps: Int = DEFAULT_STEPS

    @Volatile
    private var activeSeed: Long = DEFAULT_SEED

    @Volatile
    private var enableJapaneseNormalization: Boolean = true

    @Volatile
    private var activeJaG2pLabel: String = "jmdict-fallback"

    @Volatile
    private var lastUtteranceDiagnostics: String = ""

    val runtimeDiagnostics: String
        get() = buildString {
            append(backend.diagnostics)
            if (ready) {
                append(" | voice=").append(activeVoiceId)
                append(" | steps=").append(activeSteps)
                append(" | speed=").append(String.format(Locale.US, "%.2fx", activeSpeed))
                append(" | jaG2P=").append(activeJaG2pLabel)
                if (lastUtteranceDiagnostics.isNotBlank()) {
                    append(" | ").append(lastUtteranceDiagnostics)
                }
            }
        }

    fun availableVoiceIds(): List<String> = serifuConfig.voices.map { it.name }

    fun setActiveVoice(voiceId: String) {
        val resolved = resolveVoiceName(voiceId)
        if (resolved != null) {
            activeVoiceId = resolved
        }
    }

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) = withContext(Dispatchers.IO) {
        val dir = requireNotNull(modelDir) {
            "modelDir is required for $ENGINE_ID. モデル管理画面から erlidev/serifu-tts をダウンロードしてください。"
        }
        val resolvedFiles = resolveModelFiles(dir)
        val parsedConfig = SerifuFrontend.loadConfig(resolvedFiles.configFile)
        if (parsedConfig.format != 1) {
            error("Unsupported Serifu TTS config format: ${parsedConfig.format} (expected 1)")
        }
        serifuConfig = parsedConfig
        voiceIndexById = buildVoiceIndexMap(parsedConfig.voices.ifEmpty { SerifuFrontend.DEFAULT_VOICES })
        readingDict = SerifuFrontend.loadReadingDictionary(resolvedFiles.readingJsonFile)

        activeSpeed = config.serifuSpeed.coerceIn(0.5f, 1.8f)
        activeSteps = config.serifuSteps.coerceIn(1, 16)
        activeSeed = config.serifuSeed.coerceAtLeast(0L)
        enableJapaneseNormalization = config.enableJapaneseNormalization

        val defaultVoice = parsedConfig.voices.firstOrNull { it.default }?.name ?: DEFAULT_VOICE_ID
        activeVoiceId = resolveVoiceName(config.defaultVoiceId) ?: defaultVoice

        backend.load(
            files = resolvedFiles,
            config = parsedConfig,
            cpuThreads = config.cpuThreads.coerceIn(1, 12),
        )

        // Initialize Japanese G2P + pitch accent frontend (Mecari / chibi-yomi) from sibling models/chibi-tts/
        activeJaG2pLabel = if (readingDict.isNotEmpty()) "jmdict(${readingDict.size}語)" else "kana-only"
        if (readingConverter != null && config.serifuJaReadingMode != Qwen3JaReadingMode.OFF) {
            val chibiDir = File(dir.parentFile ?: dir, ChibiTtsEngine.ENGINE_ID)
            val ok = runCatching {
                readingConverter.initialize(chibiDir, config.serifuJaReadingMode)
            }.getOrDefault(false)
            if (ok) {
                activeJaG2pLabel = readingConverter.activeModeLabel
            }
        }

        lastUtteranceDiagnostics = ""
        ready = true
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) {
        if (profile.id.isNotBlank()) {
            setActiveVoice(profile.id)
        }
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = flow {
        check(ready) { "SerifuTtsEngine is not initialized" }
        val rawText = request.text.trim()
        if (rawText.isEmpty() || cancelFlag.get()) return@flow

        val isRawPhoneme = rawText.startsWith(SerifuFrontend.SERIFU_PHONEME_PREFIX, ignoreCase = true)
        val inputText = if (!isRawPhoneme && enableJapaneseNormalization) {
            JapaneseTextNormalizer.normalize(rawText)
        } else {
            rawText
        }

        val voiceName = resolveVoiceName(request.voiceId) ?: activeVoiceId
        val voiceIndex = voiceIndexById[voiceName.lowercase(Locale.ROOT)] ?: 0
        val effSpeed = (request.speechRate ?: activeSpeed).coerceIn(0.5f, 1.8f)
        val sentences = SerifuFrontend.splitSentences(inputText).ifEmpty { listOf(inputText) }
        val sampleRate = serifuConfig.sampleRate.takeIf { it > 0 } ?: NATIVE_SAMPLE_RATE
        val g2pCallback: (suspend (String) -> String?)? =
            if (readingConverter?.isReady == true) {
                { text ->
                    runCatching {
                        val res = readingConverter.convertToAccentedReading(text)
                        if (res.converted && res.text.isNotBlank()) res.text else null
                    }.getOrNull()
                }
            } else {
                null
            }

        var seqNo = 0
        var totalSamples = 0
        val previewStrings = mutableListOf<String>()
        val tStartNs = System.nanoTime()

        for (sentIdx in sentences.indices) {
            if (cancelFlag.get()) return@flow
            val sentence = sentences[sentIdx]
            val phrases = SerifuFrontend.sentenceToPhrases(
                sentence = sentence,
                kanaTable = serifuConfig.kana.ifEmpty { SerifuFrontend.DEFAULT_KANA_MAP },
                readingDict = readingDict,
                g2pAccentedReading = g2pCallback,
            )
            if (phrases.isEmpty()) continue

            if (previewStrings.size < 2) {
                previewStrings.add(SerifuFrontend.toString(phrases))
            }

            val modelInput = SerifuFrontend.toModel(phrases, ensureTerminalMark = true)
            val rawAudio = backend.synthesizeRaw(
                modelInput = modelInput,
                voiceIndex = voiceIndex,
                speed = effSpeed,
                steps = activeSteps,
                seed = activeSeed + sentIdx.toLong(),
                cancelFlag = cancelFlag,
            )
            if (cancelFlag.get() || rawAudio.isEmpty()) continue

            val leveled = applyLevel(rawAudio, gain = serifuConfig.gain, limit = serifuConfig.limit)
            val pcmBytes = floatToPcm16Le(leveled)
            totalSamples += leveled.size

            val isFinalSentence = sentIdx == sentences.lastIndex
            val sliceBytes = (sampleRate / 10) * 2 // 100 ms PCM16LE chunks
            var offset = 0
            while (offset < pcmBytes.size) {
                if (cancelFlag.get()) return@flow
                val end = min(offset + sliceBytes, pcmBytes.size)
                val slice = pcmBytes.copyOfRange(offset, end)
                emit(
                    PcmAudioChunk(
                        seqNo = seqNo++,
                        sampleRate = sampleRate,
                        pcmBytes = slice,
                        isLast = isFinalSentence && end >= pcmBytes.size,
                    ),
                )
                offset = end
            }
        }

        if (seqNo > 0) {
            val elapsedMs = (System.nanoTime() - tStartNs) / 1_000_000.0
            val audioSec = totalSamples.toDouble() / sampleRate.toDouble()
            val rtf = if (audioSec > 0.0) (elapsedMs / 1000.0) / audioSec else 0.0
            val phonemePreview = previewStrings.joinToString(" | ").take(64)
            lastUtteranceDiagnostics = buildString {
                append("last(").append(voiceName).append("): ")
                append(String.format(Locale.US, "%.1fms", elapsedMs))
                append(", RTF=").append(String.format(Locale.US, "%.3f", rtf))
                if (phonemePreview.isNotBlank()) {
                    append(" | ").append(phonemePreview)
                }
            }
        }
    }.flowOn(Dispatchers.IO)

    override suspend fun release() = withContext(Dispatchers.IO) {
        ready = false
        runCatching { readingConverter?.close() }
        backend.close()
        readingDict = emptyMap()
        lastUtteranceDiagnostics = ""
    }

    private fun resolveVoiceName(requested: String): String? {
        val trimmed = requested.trim()
        if (trimmed.isEmpty() || trimmed.equals("default", ignoreCase = true) || trimmed.equals("auto", ignoreCase = true)) {
            return null
        }
        val voices = serifuConfig.voices.ifEmpty { SerifuFrontend.DEFAULT_VOICES }
        voices.firstOrNull {
            it.name.equals(trimmed, ignoreCase = true) || it.ja == trimmed
        }?.let { return it.name }
        val asIndex = trimmed.toIntOrNull()
        if (asIndex != null) {
            voices.firstOrNull { it.index == asIndex }?.let { return it.name }
        }
        return null
    }

    companion object {
        const val ENGINE_ID = "serifu-tts"
        const val DEFAULT_REPO_ID = "erlidev/serifu-tts"
        const val NATIVE_SAMPLE_RATE = 24_000
        const val DEFAULT_LATENT_SIZE = 32
        const val DEFAULT_VOICE_ID = "Shiori"
        const val DEFAULT_STEPS = 4
        const val DEFAULT_SPEED = 1.0f
        const val DEFAULT_SEED = 0L

        const val LICENSE_CREDIT =
            "Serifu TTS by erlidev (https://huggingface.co/erlidev/serifu-tts) — CC BY-SA 4.0 / models/decoder.onnx (Aratako) — MIT"

        val BUILTIN_VOICES: List<SerifuVoiceSpec> = SerifuFrontend.DEFAULT_VOICES

        private fun buildVoiceIndexMap(voices: List<SerifuVoiceSpec>): Map<String, Int> {
            val map = LinkedHashMap<String, Int>()
            for (v in voices) {
                map[v.name.lowercase(Locale.ROOT)] = v.index
                map[v.ja] = v.index
            }
            return map
        }

        /**
         * Resolves `config.json`, `models/text.onnx`, `models/step.onnx`, `models/decoder.onnx`,
         * and optional `models/reading.json` from either nested (`models/` subdirectory) or flat layout.
         */
        fun resolveModelFiles(modelDir: File): ResolvedSerifuModelFiles {
            if (!modelDir.isDirectory) {
                throw IllegalStateException("Serifu TTS model directory does not exist: ${modelDir.absolutePath}")
            }
            val allFiles = modelDir.walkTopDown()
                .filter { it.isFile && !it.name.endsWith(".part") }
                .toList()

            fun findByName(target: String): File? =
                allFiles.firstOrNull { it.name.equals(target, ignoreCase = true) }

            val textOnnx = findByName("text.onnx")
                ?: throw IllegalStateException(
                    "Serifu TTS の models/text.onnx が ${modelDir.absolutePath} に見つかりません。モデル管理画面から erlidev/serifu-tts をダウンロードしてください。",
                )
            val stepOnnx = findByName("step.onnx")
                ?: throw IllegalStateException(
                    "Serifu TTS の models/step.onnx が ${modelDir.absolutePath} に見つかりません。モデル管理画面から erlidev/serifu-tts をダウンロードしてください。",
                )
            val decoderOnnx = findByName("decoder.onnx")
                ?: throw IllegalStateException(
                    "Serifu TTS の models/decoder.onnx が ${modelDir.absolutePath} に見つかりません。モデル管理画面から erlidev/serifu-tts をダウンロードしてください。",
                )
            val configFile = findByName("config.json")
            val readingJson = findByName("reading.json")

            return ResolvedSerifuModelFiles(
                configFile = configFile,
                textOnnx = textOnnx,
                stepOnnx = stepOnnx,
                decoderOnnx = decoderOnnx,
                readingJsonFile = readingJson,
            )
        }

        fun isModelDirReady(modelDir: File?): Boolean {
            if (modelDir == null || !modelDir.isDirectory) return false
            return runCatching { resolveModelFiles(modelDir) }.isSuccess
        }

        /**
         * Exact port of `Voice.level(x)` from `reference/serifu_voice.py`:
         * Applies fixed `gain` (0.7) and global peak limiting at `limit` (0.98) without distortion.
         */
        fun applyLevel(raw: FloatArray, gain: Float = 0.7f, limit: Float = 0.98f): FloatArray {
            if (raw.isEmpty()) return raw
            val out = FloatArray(raw.size)
            var peak = 0.0f
            for (i in raw.indices) {
                val v = raw[i] * gain
                out[i] = v
                val a = abs(v)
                if (a > peak) peak = a
            }
            val scale = min(1.0f, limit / max(1e-9f, peak))
            if (scale < 1.0f) {
                for (i in out.indices) {
                    out[i] *= scale
                }
            }
            return out
        }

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
