package com.wearai.localtts.server.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt
import kotlin.random.Random

enum class IrodoriSamplerType {
    MEANFLOW,
    PDD,
}

enum class IrodoriModelVariant(
    val id: String,
    val displayName: String,
    val defaultSampler: IrodoriSamplerType,
    val defaultSteps: Int,
) {
    V5_PDD_2STEP("v5-pdd-2step", "v5 PDD 2-step (DeNA)", IrodoriSamplerType.PDD, 2),
    V5_PDD_4STEP("v5-pdd-4step", "v5 PDD 4-step (DeNA)", IrodoriSamplerType.PDD, 4),
    V5_MF("v5-mf", "v5 MF 4-step", IrodoriSamplerType.MEANFLOW, 4),
    V41_MF("v4.1-mf", "v4.1 MF 4-step", IrodoriSamplerType.MEANFLOW, 4),
    ;

    companion object {
        fun fromId(id: String?): IrodoriModelVariant =
            entries.firstOrNull { it.id.equals(id, ignoreCase = true) } ?: V5_PDD_2STEP
    }
}

/**
 * On-disk metadata placed in `models/irodori-tts-onnx/<variant>/irodori_manifest.json`
 * (or directly in `models/irodori-tts-onnx/irodori_manifest.json`).
 * Supports Aratako official MeanFlow checkpoints, DeNA PDD 2/4-step distilled checkpoints,
 * and DeNA `Semantic-DACVAE-Japanese-32dim-Distilled-Decoder` (6.15M, 24 kHz).
 */
@Serializable
data class IrodoriModelPackManifest(
    val modelVersion: String = "v5-small-mf",
    val samplerType: String = "meanflow", // "meanflow" | "pdd"
    val sampleRate: Int = 48_000,
    val latentDim: Int = 32,
    val latentFrameRateHz: Float = 25.0f,
    val defaultSteps: Int = 4,
    val textEncoderFile: String = "text_encoder_int8.onnx",
    val durationFile: String = "duration.onnx",
    val contextKvFile: String = "context_kv.onnx",
    val ditStepFile: String = "dit_step_int8.onnx",
    val ditQdqFile: String? = "dit_step_qdq.onnx",
    val speakerEncoderFile: String = "speaker_encoder.onnx",
    val decoderFile: String = "dacvae_decode.onnx",
    val distilledDecoderFile: String? = "distilled_decoder.onnx",
    val distilledDecoderSampleRate: Int = 24_000,
    val lightDecoderFile: String? = "vocos_decode.onnx",
    val tokenizerFile: String = "tokenizer/tokenizer.json",
)

data class ResolvedIrodoriModelFiles(
    val manifest: IrodoriModelPackManifest,
    val samplerType: IrodoriSamplerType,
    val effectiveSampleRate: Int,
    val decoderLabel: String,
    val textEncoder: File,
    val duration: File,
    val contextKv: File,
    val ditStep: File,
    val speakerEncoder: File?,
    val decoder: File,
    val usingLightDecoder: Boolean,
)

enum class IrodoriExecutionMode(val label: String) {
    NPU_QNN_HTP("NPU Max (QNN HTP)"),
    CPU_INT8("CPU Only (INT8)"),
}

/**
 * Abstraction over ONNX Runtime sessions so MeanFlow scheduling, NPU/CPU mode switching,
 * normalization, speaker caching, and PCM chunk streaming can be unit-tested on JVM
 * without Android native libraries.
 */
interface IrodoriInferenceBackend {
    val activeMode: IrodoriExecutionMode
    val diagnostics: String

    fun load(
        files: ResolvedIrodoriModelFiles,
        requestedBackend: EngineBackend,
        cpuThreads: Int,
        qnnCacheDir: File?,
    )

    fun encodeSpeakerReference(pcmFloat48k: FloatArray): FloatArray

    fun encodeText(tokenIds: LongArray, attentionMask: LongArray): FloatArray

    fun predictLatentFrames(textHidden: FloatArray, tokenCount: Int, maxFrames: Int): Int

    fun buildContextKv(textHidden: FloatArray, speakerLatent: FloatArray?): FloatArray

    fun runDitStep(
        latents: FloatArray,
        frames: Int,
        latentDim: Int,
        tStart: Float,
        tEnd: Float,
        contextKv: FloatArray,
    ): FloatArray

    fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int): FloatArray

    fun close()
}

/**
 * Production ONNX Runtime Android backend with switchable execution providers:
 *  - [EngineBackend.QNN_HTP]: Runs DiT on Qualcomm Hexagon NPU via QNN HTP (`burst` mode,
 *    persistent QNN context cache) with automatic fallback to CPU INT8 if QNN is unavailable.
 *  - [EngineBackend.CPU]: Runs the entire pipeline strictly on CPU INT8 / XNNPACK for
 *    thermal/quality A/B comparison or non-Qualcomm devices.
 *
 * DACVAE decoder intentionally stays on FP32/FP16 CPU (or optional Vocos light decoder)
 * because INT8 quantization of DACVAE convolutions degrades SNR and slows CPU execution.
 */
class OrtIrodoriInferenceBackend : IrodoriInferenceBackend {
    private var env: OrtEnvironment? = null
    private var textEncoderSession: OrtSession? = null
    private var durationSession: OrtSession? = null
    private var contextKvSession: OrtSession? = null
    private var ditSession: OrtSession? = null
    private var speakerEncoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null

    private var _activeMode: IrodoriExecutionMode = IrodoriExecutionMode.CPU_INT8
    override val activeMode: IrodoriExecutionMode get() = _activeMode

    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    override fun load(
        files: ResolvedIrodoriModelFiles,
        requestedBackend: EngineBackend,
        cpuThreads: Int,
        qnnCacheDir: File?,
    ) {
        close()
        val ortEnv = OrtEnvironment.getEnvironment()
        env = ortEnv

        val cpuOpts = createCpuSessionOptions(cpuThreads)
        textEncoderSession = ortEnv.createSession(files.textEncoder.absolutePath, cpuOpts)
        durationSession = ortEnv.createSession(files.duration.absolutePath, cpuOpts)
        contextKvSession = ortEnv.createSession(files.contextKv.absolutePath, cpuOpts)
        speakerEncoderSession = files.speakerEncoder?.let { ortEnv.createSession(it.absolutePath, cpuOpts) }
        decoderSession = ortEnv.createSession(files.decoder.absolutePath, cpuOpts)
        cpuOpts.close()

        val (session, mode, diag) = createDitSession(
            ortEnv = ortEnv,
            ditFile = files.ditStep,
            requestedBackend = requestedBackend,
            cpuThreads = cpuThreads,
            qnnCacheDir = qnnCacheDir,
        )
        ditSession = session
        _activeMode = mode
        _diagnostics = buildString {
            append(diag)
            append(" | sampler=")
            append(files.samplerType.name.lowercase())
            append(" | decoder=")
            append(files.decoderLabel)
            append(" (")
            append(files.effectiveSampleRate)
            append("Hz) | version=")
            append(files.manifest.modelVersion)
            append("\nIO: ")
            append(describeSession("text", textEncoderSession))
            append(" ; ")
            append(describeSession("dur", durationSession))
            append(" ; ")
            append(describeSession("ctx", contextKvSession))
            append(" ; ")
            append(describeSession("dit", ditSession))
            append(" ; ")
            append(describeSession("spk", speakerEncoderSession))
            append(" ; ")
            append(describeSession("dec", decoderSession))
        }
    }

    private fun describeSession(label: String, session: OrtSession?): String {
        if (session == null) return "$label=null"
        fun formatMap(map: Map<String, ai.onnxruntime.NodeInfo>): String =
            map.entries.joinToString(",") { (name, info) ->
                val ti = info.info as? TensorInfo
                if (ti != null) {
                    "$name:${ti.type}${ti.shape.contentToString()}"
                } else {
                    "$name:${info.info}"
                }
            }
        return "$label(in=[${formatMap(session.inputInfo)}] -> out=[${formatMap(session.outputInfo)}])"
    }

    private fun createCpuSessionOptions(cpuThreads: Int): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(cpuThreads.coerceAtLeast(1))
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            runCatching {
                addXnnpack(mapOf("intra_op_num_threads" to cpuThreads.coerceAtLeast(1).toString()))
            }
        }
    }

    private fun createDitSession(
        ortEnv: OrtEnvironment,
        ditFile: File,
        requestedBackend: EngineBackend,
        cpuThreads: Int,
        qnnCacheDir: File?,
    ): Triple<OrtSession, IrodoriExecutionMode, String> {
        if (requestedBackend == EngineBackend.QNN_HTP) {
            val qnnOpts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(cpuThreads.coerceAtLeast(1))
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val qnnConfig = buildMap {
                put("backend_path", "libQnnHtp.so")
                put("htp_performance_mode", "burst")
                put("htp_graph_finalization_optimization_mode", "3")
                put("enable_htp_fp16_precision", "1")
                if (qnnCacheDir != null) {
                    qnnCacheDir.mkdirs()
                    put("qnn_context_cache_enable", "1")
                    put("qnn_context_cache_path", File(qnnCacheDir, "irodori_dit_htp.bin").absolutePath)
                }
            }
            val qnnAttempt = runCatching {
                qnnOpts.addQnn(qnnConfig)
                ortEnv.createSession(ditFile.absolutePath, qnnOpts)
            }
            qnnOpts.close()
            if (qnnAttempt.isSuccess) {
                return Triple(
                    qnnAttempt.getOrThrow(),
                    IrodoriExecutionMode.NPU_QNN_HTP,
                    "DiT=QNN_HTP(burst)",
                )
            }
            val fallbackOpts = createCpuSessionOptions(cpuThreads)
            val cpuSession = ortEnv.createSession(ditFile.absolutePath, fallbackOpts)
            fallbackOpts.close()
            return Triple(
                cpuSession,
                IrodoriExecutionMode.CPU_INT8,
                "DiT=CPU_INT8(fallback from QNN: ${qnnAttempt.exceptionOrNull()?.message})",
            )
        }

        val cpuOpts = createCpuSessionOptions(cpuThreads)
        val cpuSession = ortEnv.createSession(ditFile.absolutePath, cpuOpts)
        cpuOpts.close()
        return Triple(cpuSession, IrodoriExecutionMode.CPU_INT8, "DiT=CPU_INT8(${cpuThreads}T)")
    }

    override fun encodeSpeakerReference(pcmFloat48k: FloatArray): FloatArray {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(speakerEncoderSession) { "speaker_encoder.onnx is not loaded" }
        val inputName = session.inputNames.first()
        OnnxTensor.createTensor(
            ortEnv,
            FloatBuffer.wrap(pcmFloat48k),
            longArrayOf(1L, 1L, pcmFloat48k.size.toLong()),
        ).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { result ->
                return extractFlatFloatArray(result[0].value)
            }
        }
    }

    override fun encodeText(tokenIds: LongArray, attentionMask: LongArray): FloatArray {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(textEncoderSession)
        val names = session.inputNames.toList()
        val idTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(tokenIds), longArrayOf(1L, tokenIds.size.toLong()))
        val maskTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(attentionMask), longArrayOf(1L, attentionMask.size.toLong()))
        return try {
            val feed = buildMap {
                put(names.getOrElse(0) { "input_ids" }, idTensor)
                if (names.size > 1) {
                    put(names[1], maskTensor)
                }
            }
            session.run(feed).use { result ->
                extractFlatFloatArray(result[0].value)
            }
        } catch (t: Throwable) {
            throw IllegalStateException("encodeText failed: ${t.message} | ${describeSession("text", session)}", t)
        } finally {
            idTensor.close()
            maskTensor.close()
        }
    }

    override fun predictLatentFrames(textHidden: FloatArray, tokenCount: Int, maxFrames: Int): Int {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(durationSession)
        val hiddenDim = (textHidden.size / tokenCount.coerceAtLeast(1)).coerceAtLeast(1)
        val inputName = session.inputNames.first()
        return try {
            OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(textHidden),
                longArrayOf(1L, tokenCount.toLong(), hiddenDim.toLong()),
            ).use { tensor ->
                session.run(mapOf(inputName to tensor)).use { result ->
                    val raw = extractFlatFloatArray(result[0].value)
                    val predicted = raw.firstOrNull()?.roundToInt() ?: (tokenCount * 3)
                    predicted.coerceIn(16, maxFrames.coerceAtLeast(32))
                }
            }
        } catch (t: Throwable) {
            throw IllegalStateException("predictLatentFrames failed: ${t.message} | ${describeSession("dur", session)}", t)
        }
    }

    override fun buildContextKv(textHidden: FloatArray, speakerLatent: FloatArray?): FloatArray {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(contextKvSession)
        val names = session.inputNames.toList()
        val textTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(textHidden), longArrayOf(1L, textHidden.size.toLong()))
        val spkArray = speakerLatent ?: FloatArray(0)
        val spkTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(spkArray), longArrayOf(1L, spkArray.size.toLong()))
        return try {
            val feed = buildMap {
                put(names.getOrElse(0) { "text_hidden" }, textTensor)
                if (names.size > 1) {
                    put(names[1], spkTensor)
                }
            }
            session.run(feed).use { result ->
                extractFlatFloatArray(result[0].value)
            }
        } catch (t: Throwable) {
            throw IllegalStateException("buildContextKv failed: ${t.message} | ${describeSession("ctx", session)}", t)
        } finally {
            textTensor.close()
            spkTensor.close()
        }
    }

    override fun runDitStep(
        latents: FloatArray,
        frames: Int,
        latentDim: Int,
        tStart: Float,
        tEnd: Float,
        contextKv: FloatArray,
    ): FloatArray {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(ditSession)
        val names = session.inputNames.toList()
        val xTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(latents), longArrayOf(1L, frames.toLong(), latentDim.toLong()))
        val tTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(floatArrayOf(tStart)), longArrayOf(1L))
        val rTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(floatArrayOf(tEnd)), longArrayOf(1L))
        val kvTensor = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(contextKv), longArrayOf(1L, contextKv.size.toLong()))
        return try {
            val feed = buildMap {
                put(names.getOrElse(0) { "x" }, xTensor)
                if (names.size > 1) put(names[1], tTensor)
                if (names.size > 2) put(names[2], rTensor)
                if (names.size > 3) put(names[3], kvTensor)
            }
            session.run(feed).use { result ->
                extractFlatFloatArray(result[0].value)
            }
        } catch (t: Throwable) {
            throw IllegalStateException("runDitStep failed: ${t.message} | ${describeSession("dit", session)}", t)
        } finally {
            xTensor.close()
            tTensor.close()
            rTensor.close()
            kvTensor.close()
        }
    }

    override fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int): FloatArray {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(decoderSession)
        val inputName = session.inputNames.first()
        return try {
            OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(latents),
                longArrayOf(1L, latentDim.toLong(), frames.toLong()),
            ).use { tensor ->
                session.run(mapOf(inputName to tensor)).use { result ->
                    extractFlatFloatArray(result[0].value)
                }
            }
        } catch (t: Throwable) {
            throw IllegalStateException("decodeWaveform failed: ${t.message} | ${describeSession("dec", session)}", t)
        }
    }

    override fun close() {
        runCatching { textEncoderSession?.close() }
        runCatching { durationSession?.close() }
        runCatching { contextKvSession?.close() }
        runCatching { ditSession?.close() }
        runCatching { speakerEncoderSession?.close() }
        runCatching { decoderSession?.close() }
        textEncoderSession = null
        durationSession = null
        contextKvSession = null
        ditSession = null
        speakerEncoderSession = null
        decoderSession = null
        _diagnostics = "Closed"
    }

    private fun extractFlatFloatArray(value: Any?): FloatArray {
        val out = ArrayList<Float>()
        fun flatten(node: Any?) {
            when (node) {
                is FloatArray -> node.forEach { out.add(it) }
                is Array<*> -> node.forEach { flatten(it) }
                is Number -> out.add(node.toFloat())
            }
        }
        flatten(value)
        return out.toFloatArray()
    }
}

/**
 * On-device Japanese TTS engine running Aratako/Irodori-TTS MeanFlow checkpoints
 * (v5-Small-MF / v4.1-Small-MF) on Galaxy S26 Ultra via ONNX Runtime.
 *
 * Supports live switching between:
 *  - **NPU Max Performance (`EngineBackend.QNN_HTP`)**: Offloads 4-step DiT to Qualcomm
 *    Hexagon HTP NPU with burst performance mode and cached context binaries.
 *  - **CPU Only (`EngineBackend.CPU`)**: Runs purely on CPU INT8 / XNNPACK for thermal
 *    comparison, A/B quality checks, or non-Snapdragon devices.
 */
class IrodoriTtsOnnxEngine(
    private val backend: IrodoriInferenceBackend = OrtIrodoriInferenceBackend(),
    private val randomSeed: Long = 42L,
) : TtsEngine {

    override val id: String = ENGINE_ID

    @Volatile
    private var resolvedFiles: ResolvedIrodoriModelFiles? = null

    @Volatile
    private var runtimeConfig: EngineRuntimeConfig = EngineRuntimeConfig(preferredBackend = EngineBackend.QNN_HTP)

    @Volatile
    private var cachedSpeakerLatent: FloatArray? = null

    @Volatile
    private var cachedVoiceId: String? = null

    @Volatile
    private var initialized: Boolean = false

    val activeExecutionMode: IrodoriExecutionMode
        get() = backend.activeMode

    val runtimeDiagnostics: String
        get() = backend.diagnostics

    override val capabilities: EngineCapabilities
        get() = EngineCapabilities(
            supportedLanguages = setOf("auto", "ja", "japanese"),
            nativeSampleRate = resolvedFiles?.effectiveSampleRate ?: NATIVE_SAMPLE_RATE,
            supportsStyleInstruct = true,
            supportsStreaming = true,
            requiresReferenceAudio = false,
        )

    override val isReady: Boolean
        get() = initialized

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) = withContext(Dispatchers.IO) {
        val dir = requireNotNull(modelDir) {
            "modelDir is required for $ENGINE_ID. Push exported ONNX files via server-app/scripts/export_irodori_onnx.py."
        }
        require(dir.isDirectory) { "Irodori model directory does not exist: ${dir.absolutePath}" }

        val files = resolveModelFiles(
            modelDir = dir,
            preferredBackend = config.preferredBackend,
            variantId = config.irodoriVariantId,
            preferDistilledDecoder = config.preferDistilledDecoder,
        )
        val qnnCacheDir = config.gpuCacheDir?.let { File(it, "irodori_qnn_cache_${config.irodoriVariantId}") }

        backend.load(
            files = files,
            requestedBackend = config.preferredBackend,
            cpuThreads = config.cpuThreads,
            qnnCacheDir = qnnCacheDir,
        )
        resolvedFiles = files
        runtimeConfig = config
        initialized = true
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) = withContext(Dispatchers.IO) {
        check(initialized) { "$ENGINE_ID must be initialized before loading a voice profile" }
        val refWav = profile.referenceWavPath
        if (refWav == null || !refWav.isFile) {
            cachedSpeakerLatent = null
            cachedVoiceId = profile.id
            return@withContext
        }
        val targetSr = resolvedFiles?.manifest?.sampleRate ?: NATIVE_SAMPLE_RATE
        val pcm48k = readWavAsMonoFloat(refWav, targetSr)
        cachedSpeakerLatent = backend.encodeSpeakerReference(pcm48k)
        cachedVoiceId = profile.id
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = flow {
        check(initialized) { "$ENGINE_ID is not initialized" }
        val files = checkNotNull(resolvedFiles)
        val manifest = files.manifest

        if (cancelFlag.get()) return@flow

        val preparedText = prepareInputText(
            rawText = request.text,
            styleInstruct = request.styleInstruct,
            enableNormalization = runtimeConfig.enableJapaneseNormalization,
            supportsV5Tags = manifest.modelVersion.contains("v5", ignoreCase = true),
        )

        val tokenIds = tokenizeFallbackUtf8(preparedText)
        val attentionMask = LongArray(tokenIds.size) { 1L }
        val textHidden = backend.encodeText(tokenIds, attentionMask)
        if (cancelFlag.get()) return@flow

        val frames = backend.predictLatentFrames(
            textHidden = textHidden,
            tokenCount = tokenIds.size,
            maxFrames = request.maxFrames.coerceAtLeast(32),
        )
        val contextKv = backend.buildContextKv(textHidden, cachedSpeakerLatent)
        if (cancelFlag.get()) return@flow

        val latentDim = manifest.latentDim
        val latentSize = frames * latentDim
        val latents = sampleGaussian(latentSize, randomSeed + request.segIndex)

        if (files.samplerType == IrodoriSamplerType.PDD) {
            // DeNA Parallel Decoding Distillation (PDD): cosine time grid + per-step multi-head velocity
            val steps = manifest.defaultSteps.coerceIn(1, 8)
            val times = pddTimeSchedule(steps)
            for (step in 0 until steps) {
                if (cancelFlag.get()) return@flow
                val tStart = times[step]
                val tEnd = times[step + 1]
                val deltaT = tEnd - tStart // negative (moving from t=1 noise -> t=0 data)
                val rawOut = backend.runDitStep(
                    latents = latents,
                    frames = frames,
                    latentDim = latentDim,
                    tStart = tStart,
                    tEnd = tEnd,
                    contextKv = contextKv,
                )
                val velocity = extractPddStepVelocity(rawOut, frames, steps, latentDim, step)
                val count = min(latents.size, velocity.size)
                for (i in 0 until count) {
                    latents[i] += deltaT * velocity[i]
                }
            }
        } else {
            // Aratako official MeanFlow few-step Euler integration from Gaussian noise (t = 1 -> 0)
            val steps = runtimeConfig.irodoriSteps.coerceIn(1, 40)
            for (step in 0 until steps) {
                if (cancelFlag.get()) return@flow
                val tStart = 1.0f - (step.toFloat() / steps.toFloat())
                val tEnd = 1.0f - ((step + 1).toFloat() / steps.toFloat())
                val dt = tStart - tEnd
                val velocity = backend.runDitStep(
                    latents = latents,
                    frames = frames,
                    latentDim = latentDim,
                    tStart = tStart,
                    tEnd = tEnd,
                    contextKv = contextKv,
                )
                val count = min(latents.size, velocity.size)
                for (i in 0 until count) {
                    latents[i] -= velocity[i] * dt
                }
            }
        }
        if (cancelFlag.get()) return@flow

        val sampleRate = files.effectiveSampleRate
        val chunkSamples = max(1, (sampleRate * CHUNK_DURATION_MS) / 1000)
        var seqNo = 0

        val streamChunkFrames = runtimeConfig.irodoriStreamChunkFrames.coerceIn(10, 80)
        if (runtimeConfig.enableStreamingDecode && frames > streamChunkFrames) {
            // Stream-decode latent windows with overlap context so playback begins early
            val samplesPerFrame = (sampleRate / manifest.latentFrameRateHz).roundToInt().coerceAtLeast(1)
            var frameStart = 0
            while (frameStart < frames && !cancelFlag.get()) {
                val frameEnd = min(frames, frameStart + streamChunkFrames)
                val ctxStart = max(0, frameStart - STREAM_DECODE_OVERLAP_FRAMES)
                val ctxEnd = min(frames, frameEnd + STREAM_DECODE_OVERLAP_FRAMES)
                val ctxFrames = ctxEnd - ctxStart
                val subLatents = sliceLatentFrames(latents, ctxStart, ctxEnd, latentDim)
                val decoded = backend.decodeWaveform(subLatents, ctxFrames, latentDim)
                if (decoded.isEmpty() || cancelFlag.get()) break

                val trimLeft = ((frameStart - ctxStart) * samplesPerFrame).coerceIn(0, decoded.size)
                val trimRight = ((ctxEnd - frameEnd) * samplesPerFrame).coerceIn(0, decoded.size - trimLeft)
                val validEnd = (decoded.size - trimRight).coerceAtLeast(trimLeft)
                val isFinalWindow = frameEnd >= frames

                var offset = trimLeft
                while (offset < validEnd && !cancelFlag.get()) {
                    val end = min(validEnd, offset + chunkSamples)
                    emit(
                        PcmAudioChunk(
                            seqNo = seqNo++,
                            sampleRate = sampleRate,
                            pcmBytes = floatToPcm16Le(decoded, offset, end),
                            isLast = isFinalWindow && end >= validEnd,
                        ),
                    )
                    offset = end
                }
                frameStart = frameEnd
            }
        } else {
            // Batch decode all latent frames in one shot
            val waveform = backend.decodeWaveform(latents, frames, latentDim)
            if (waveform.isEmpty() || cancelFlag.get()) return@flow

            val rms = computeRms(waveform)
            check(rms >= DIGITAL_SILENCE_RMS_THRESHOLD) {
                "Irodori-TTS produced near-zero digital silence (rms=$rms, mode=${backend.activeMode})"
            }

            var offset = 0
            while (offset < waveform.size && !cancelFlag.get()) {
                val end = min(waveform.size, offset + chunkSamples)
                emit(
                    PcmAudioChunk(
                        seqNo = seqNo++,
                        sampleRate = sampleRate,
                        pcmBytes = floatToPcm16Le(waveform, offset, end),
                        isLast = end >= waveform.size,
                    ),
                )
                offset = end
            }
        }
    }.flowOn(Dispatchers.Default)

    override suspend fun release() = withContext(Dispatchers.IO) {
        initialized = false
        cachedSpeakerLatent = null
        cachedVoiceId = null
        resolvedFiles = null
        backend.close()
    }

    companion object {
        const val ENGINE_ID = "irodori-tts-onnx"
        const val NATIVE_SAMPLE_RATE = 48_000
        private const val CHUNK_DURATION_MS = 80
        internal const val STREAM_DECODE_CHUNK_FRAMES = 25 // ~1.0s at 25 Hz latent rate
        private const val STREAM_DECODE_OVERLAP_FRAMES = 2
        private const val DIGITAL_SILENCE_RMS_THRESHOLD = 1e-4

        private val json = Json { ignoreUnknownKeys = true }

        /**
         * DeNA PDD cosine time grid from noise (t=1.0) to clean data (t=0.0):
         * `cos(arange(129) * pi / 256)[:: 128 // steps]`
         */
        fun pddTimeSchedule(steps: Int): FloatArray {
            val clamped = steps.coerceIn(1, 128)
            val stride = 128 / clamped
            return FloatArray(clamped + 1) { idx ->
                when (idx) {
                    0 -> 1.0f
                    clamped -> 0.0f
                    else -> cos((idx * stride).toDouble() * PI / 256.0).toFloat()
                }
            }
        }

        internal fun extractPddStepVelocity(
            rawOut: FloatArray,
            frames: Int,
            steps: Int,
            latentDim: Int,
            stepIndex: Int,
        ): FloatArray {
            val singleHeadSize = frames * latentDim
            if (rawOut.size < singleHeadSize * steps) {
                return rawOut
            }
            val out = FloatArray(singleHeadSize)
            val stepStride = steps * latentDim
            val headOffset = stepIndex * latentDim
            for (f in 0 until frames) {
                val srcBase = f * stepStride + headOffset
                val dstBase = f * latentDim
                for (d in 0 until latentDim) {
                    out[dstBase + d] = rawOut[srcBase + d]
                }
            }
            return out
        }

        internal fun sliceLatentFrames(
            latents: FloatArray,
            startFrame: Int,
            endFrame: Int,
            latentDim: Int,
        ): FloatArray {
            val from = startFrame * latentDim
            val to = min(latents.size, endFrame * latentDim)
            return latents.copyOfRange(from, to)
        }

        fun prepareInputText(
            rawText: String,
            styleInstruct: String?,
            enableNormalization: Boolean,
            supportsV5Tags: Boolean,
        ): String {
            val body = if (enableNormalization) {
                JapaneseTextNormalizer.normalize(rawText)
            } else {
                rawText
            }
            val style = styleInstruct?.trim().orEmpty()
            if (supportsV5Tags && style.isNotEmpty() && !body.startsWith("[")) {
                val tag = if (style.startsWith("[") && style.endsWith("]")) style else "[$style]"
                return "$tag$body"
            }
            return body
        }

        fun resolveModelFiles(
            modelDir: File,
            preferredBackend: EngineBackend,
            variantId: String? = null,
            preferDistilledDecoder: Boolean = true,
        ): ResolvedIrodoriModelFiles {
            val variantDir = variantId?.let { File(modelDir, it) }?.takeIf { it.isDirectory }
            val activeDir = variantDir ?: modelDir

            val manifestFile = File(activeDir, "irodori_manifest.json")
            val manifest = if (manifestFile.isFile) {
                json.decodeFromString(IrodoriModelPackManifest.serializer(), manifestFile.readText())
            } else {
                val variant = IrodoriModelVariant.fromId(variantId)
                IrodoriModelPackManifest(
                    modelVersion = variant.id,
                    samplerType = if (variant.defaultSampler == IrodoriSamplerType.PDD) "pdd" else "meanflow",
                    defaultSteps = variant.defaultSteps,
                )
            }

            fun requireModel(primary: String, fallback: String? = null): File {
                val f1 = File(activeDir, primary)
                if (f1.isFile) return f1
                if (fallback != null) {
                    val f2 = File(activeDir, fallback)
                    if (f2.isFile) return f2
                }
                // Allow shared encoders/decoders stored in parent modelDir when using variant subfolders
                if (activeDir != modelDir) {
                    val p1 = File(modelDir, primary)
                    if (p1.isFile) return p1
                    if (fallback != null) {
                        val p2 = File(modelDir, fallback)
                        if (p2.isFile) return p2
                    }
                }
                throw IllegalArgumentException(
                    "Missing Irodori ONNX model '$primary' in ${activeDir.absolutePath}",
                )
            }

            fun optionalModel(name: String?): File? {
                if (name == null) return null
                val local = File(activeDir, name)
                if (local.isFile) return local
                if (activeDir != modelDir) {
                    val parent = File(modelDir, name)
                    if (parent.isFile) return parent
                }
                return null
            }

            val textEncoder = requireModel(manifest.textEncoderFile, "text_encoder.onnx")
            val duration = requireModel(manifest.durationFile)
            val contextKv = requireModel(manifest.contextKvFile)
            val ditQdq = if (preferredBackend == EngineBackend.QNN_HTP) optionalModel(manifest.ditQdqFile) else null
            val ditStep = ditQdq ?: requireModel(manifest.ditStepFile, "dit_step.onnx")
            val speakerEncoder = optionalModel(manifest.speakerEncoderFile)

            // Prefer DeNA 6.15M 24kHz distilled decoder or Vocos light decoder when enabled and present
            val distilledDec = if (preferDistilledDecoder) optionalModel(manifest.distilledDecoderFile) else null
            val vocosDec = if (preferDistilledDecoder) optionalModel(manifest.lightDecoderFile) else null
            val (decoder, effectiveSr, decoderLabel, usingLight) = when {
                distilledDec != null -> Quad(distilledDec, manifest.distilledDecoderSampleRate, "dena-distilled", true)
                vocosDec != null -> Quad(vocosDec, manifest.sampleRate, "vocos-light", true)
                else -> Quad(requireModel(manifest.decoderFile), manifest.sampleRate, "dacvae", false)
            }

            val samplerType = if (manifest.samplerType.equals("pdd", ignoreCase = true)) {
                IrodoriSamplerType.PDD
            } else {
                IrodoriSamplerType.MEANFLOW
            }

            return ResolvedIrodoriModelFiles(
                manifest = manifest,
                samplerType = samplerType,
                effectiveSampleRate = effectiveSr,
                decoderLabel = decoderLabel,
                textEncoder = textEncoder,
                duration = duration,
                contextKv = contextKv,
                ditStep = ditStep,
                speakerEncoder = speakerEncoder,
                decoder = decoder,
                usingLightDecoder = usingLight,
            )
        }

        private data class Quad<A, B, C, D>(val a: A, val b: B, val c: C, val d: D)

        internal fun tokenizeFallbackUtf8(text: String): LongArray {
            val bytes = text.toByteArray(Charsets.UTF_8)
            val out = LongArray(bytes.size + 2)
            out[0] = 1L // BOS
            for (i in bytes.indices) {
                out[i + 1] = (bytes[i].toInt() and 0xFF).toLong() + 3L
            }
            out[out.lastIndex] = 2L // EOS
            return out
        }

        internal fun sampleGaussian(size: Int, seed: Long): FloatArray {
            val rng = Random(seed)
            val out = FloatArray(size)
            var i = 0
            while (i < size) {
                val u1 = rng.nextDouble().coerceAtLeast(1e-7)
                val u2 = rng.nextDouble()
                val mag = sqrt(-2.0 * ln(u1))
                out[i] = (mag * cos(2.0 * PI * u2)).toFloat()
                if (i + 1 < size) {
                    out[i + 1] = (mag * kotlin.math.sin(2.0 * PI * u2)).toFloat()
                }
                i += 2
            }
            return out
        }

        internal fun readWavAsMonoFloat(wavFile: File, targetSampleRate: Int): FloatArray {
            val bytes = wavFile.readBytes()
            require(bytes.size >= 44) { "Invalid WAV file (too short): ${wavFile.absolutePath}" }
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val channels = buf.getShort(22).toInt()
            val sampleRate = buf.getInt(24)
            val bitsPerSample = buf.getShort(34).toInt()
            require(bitsPerSample == 16) { "Expected 16-bit PCM WAV, got $bitsPerSample-bit" }

            // Locate 'data' chunk
            var pos = 12
            var dataOffset = 44
            var dataSize = bytes.size - 44
            while (pos + 8 <= bytes.size) {
                val tag = String(bytes, pos, 4, Charsets.US_ASCII)
                val size = buf.getInt(pos + 4)
                if (tag == "data") {
                    dataOffset = pos + 8
                    dataSize = min(size, bytes.size - dataOffset)
                    break
                }
                pos += 8 + size + (size and 1)
            }

            val totalFrames = dataSize / (2 * max(1, channels))
            val mono = FloatArray(totalFrames)
            for (f in 0 until totalFrames) {
                var sum = 0f
                for (c in 0 until channels) {
                    val sampleOffset = dataOffset + (f * channels + c) * 2
                    sum += buf.getShort(sampleOffset) / 32768.0f
                }
                mono[f] = sum / channels
            }
            if (sampleRate == targetSampleRate || sampleRate <= 0 || mono.isEmpty()) {
                return mono
            }
            // Linear resampling to 48 kHz for DACVAE speaker encoder
            val outLen = ((mono.size.toLong() * targetSampleRate) / sampleRate).toInt().coerceAtLeast(1)
            val resampled = FloatArray(outLen)
            val ratio = sampleRate.toDouble() / targetSampleRate.toDouble()
            for (i in 0 until outLen) {
                val srcPos = i * ratio
                val i0 = srcPos.toInt().coerceIn(0, mono.lastIndex)
                val i1 = (i0 + 1).coerceIn(0, mono.lastIndex)
                val frac = (srcPos - i0).toFloat()
                resampled[i] = mono[i0] * (1f - frac) + mono[i1] * frac
            }
            return resampled
        }

        private fun floatToPcm16Le(samples: FloatArray, start: Int, end: Int): ByteArray {
            val count = end - start
            val out = ByteArray(count * 2)
            val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
            for (i in start until end) {
                val clamped = samples[i].coerceIn(-1.0f, 1.0f)
                bb.putShort((clamped * 32767.0f).roundToInt().toShort())
            }
            return out
        }

        private fun computeRms(samples: FloatArray): Double {
            if (samples.isEmpty()) return 0.0
            var sumSq = 0.0
            for (s in samples) {
                sumSq += s.toDouble() * s.toDouble()
            }
            return sqrt(sumSq / samples.size)
        }
    }
}
