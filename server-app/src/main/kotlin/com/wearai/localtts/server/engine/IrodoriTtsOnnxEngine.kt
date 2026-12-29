package com.wearai.localtts.server.engine

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.nio.ShortBuffer
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.expm1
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

enum class IrodoriGraphLayout {
    V4_SIX_MODEL,
    V5_EIGHT_MODEL,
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
    val textAddBos: Boolean = true,
    val textDim: Int = 512,
    val speakerDim: Int = 768,
    val captionDim: Int = 512,
    val numLayers: Int = 12,
    val hasCaption: Boolean = true,
    val textEncoderFile: String = "text_encoder_int8.onnx",
    val styleFrontendFile: String? = "style_frontend.int8.onnx",
    val voiceFrontendFile: String? = "voice_frontend.int8.onnx",
    val prefixEncoderFile: String? = "prefix_encoder.int8.onnx",
    val durationFile: String = "duration.onnx",
    val contextKvFile: String = "context_kv.onnx",
    val ditStepFile: String = "dit_step_int8.onnx",
    val ditQdqFile: String? = "dit_step_qdq.onnx",
    val speakerEncoderFile: String = "speaker_encoder.onnx",
    val decoderFile: String = "dacvae_decode.onnx",
    val distilledDecoderFile: String? = "distilled_decoder.onnx",
    val distilledDecoderSampleRate: Int = 24_000,
    val fastDecoderFile: String? = "fast_decoder_24k.onnx",
    val fastDecoderSampleRate: Int = 24_000,
    val qnnFp16DecoderFile: String? = "dacvae_decode_qnn_fp16_f64.onnx",
    val lightDecoderFile: String? = "vocos_decode.onnx",
    val tokenizerFile: String = "tokenizer/tokenizer.json",
)

@Serializable
internal data class IrodoriExportConfigJson(
    val model: IrodoriExportModelSection = IrodoriExportModelSection(),
    val export: IrodoriExportMetaSection = IrodoriExportMetaSection(),
)

@Serializable
internal data class IrodoriExportModelSection(
    @SerialName("flow_parameterization") val flowParameterization: String = "meanflow",
    @SerialName("latent_dim") val latentDim: Int = 32,
    @SerialName("num_layers") val numLayers: Int = 12,
    @SerialName("text_add_bos") val textAddBos: Boolean = true,
    @SerialName("text_dim") val textDim: Int = 512,
    @SerialName("speaker_dim") val speakerDim: Int = 768,
    @SerialName("caption_dim") val captionDim: Int = 512,
    @SerialName("use_caption_condition") val useCaptionCondition: Boolean = true,
)

@Serializable
internal data class IrodoriExportMetaSection(
    @SerialName("sample_rate") val sampleRate: Int = 48_000,
    @SerialName("hop_length") val hopLength: Int = 1920,
    @SerialName("latent_dim") val latentDim: Int? = null,
    @SerialName("num_layers") val numLayers: Int? = null,
    @SerialName("has_caption") val hasCaption: Boolean? = null,
    @SerialName("flow_parameterization") val flowParameterization: String? = null,
    @SerialName("default_num_steps") val defaultNumSteps: Int = 4,
)

data class ResolvedIrodoriModelFiles(
    val manifest: IrodoriModelPackManifest,
    val samplerType: IrodoriSamplerType,
    val effectiveSampleRate: Int,
    val decoderLabel: String,
    val textEncoder: File,
    val duration: File,
    val contextKv: File?,
    val ditStep: File,
    val speakerEncoder: File?,
    val decoder: File,
    val usingLightDecoder: Boolean,
    val tokenizerFile: File? = null,
    val graphLayout: IrodoriGraphLayout = IrodoriGraphLayout.V4_SIX_MODEL,
    val styleFrontend: File? = null,
    val voiceFrontend: File? = null,
    val prefixEncoder: File? = null,
)

data class IrodoriTextEncoding(
    val textState: FloatArray,
    val captionState: FloatArray?,
    val tokenCount: Int,
    val hiddenDim: Int,
    val mask: FloatArray,
)

data class IrodoriSpeakerEncoding(
    val speakerState: FloatArray,
    val speakerMask: FloatArray,
    val frameCount: Int,
    val hiddenDim: Int,
)

data class IrodoriNamedTensor(
    val data: FloatArray,
    val shape: LongArray,
)

data class IrodoriRichContextKv(
    val tensors: Map<String, IrodoriNamedTensor>,
    val textMask: FloatArray,
    val speakerMask: FloatArray,
    val captionMask: FloatArray,
    val numLayers: Int,
    val legacyFlat: FloatArray = FloatArray(0),
    val styleMask: FloatArray = floatArrayOf(0.0f),
)

@Serializable
data class IrodoriStageProfile(
    val uttId: String,
    val segIndex: Int,
    val textChars: Int,
    val tokenCount: Int,
    val predictedFrames: Int,
    val steps: Int,
    val streamingDecode: Boolean,
    val streamChunkFrames: Int,
    val streamOverlapFrames: Int,
    val tokMs: Long,
    val textMs: Long,
    val capMs: Long,
    val capCached: Boolean,
    val durMs: Long,
    val ctxMs: Long,
    val ditTotalMs: Long,
    val decFirstWindowMs: Long,
    val decTotalMs: Long,
    val decWindows: Int,
    val spkLockMs: Long,
    val spkLockedUsed: Boolean,
    val totalPipelineMs: Long,
    val audioMs: Long,
    val sampleRate: Int,
    val decoderLabel: String,
    val submodelProviders: Map<String, String> = emptyMap(),
)

enum class IrodoriExecutionMode(val label: String) {
    NPU_QNN_HTP("NPU Max (QNN HTP)"),
    GPU_QNN("GPU (QNN GPU)"),
    CPU_INT8("CPU Only (INT8)"),
}

/**
 * Abstraction over ONNX Runtime sessions so MeanFlow scheduling, NPU/GPU/CPU mode switching,
 * normalization, speaker caching, and PCM chunk streaming can be unit-tested on JVM
 * without Android native libraries.
 */
interface IrodoriInferenceBackend {
    val activeMode: IrodoriExecutionMode
    val diagnostics: String
    val submodelProviders: Map<String, String> get() = emptyMap()

    fun load(
        files: ResolvedIrodoriModelFiles,
        requestedBackend: EngineBackend,
        cpuThreads: Int,
        qnnCacheDir: File?,
    )

    fun loadWithConfig(
        files: ResolvedIrodoriModelFiles,
        config: EngineRuntimeConfig,
        qnnCacheDir: File?,
    ) {
        load(
            files = files,
            requestedBackend = config.preferredBackend,
            cpuThreads = config.cpuThreads,
            qnnCacheDir = qnnCacheDir,
        )
    }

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

    fun encodeTextRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding {
        val raw = encodeText(tokenIds, attentionMask)
        val count = tokenIds.size.coerceAtLeast(1)
        return IrodoriTextEncoding(
            textState = raw,
            captionState = null,
            tokenCount = tokenCountOrFallback(tokenIds.size),
            hiddenDim = (raw.size / count).coerceAtLeast(1),
            mask = FloatArray(tokenIds.size) { i -> if (attentionMask.getOrElse(i) { 1L } != 0L) 1.0f else 0.0f },
        )
    }

    fun encodeVoiceCaptionRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding =
        encodeTextRich(tokenIds, attentionMask)

    fun encodeStyleInstructRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding? = null

    fun encodeSpeakerFromLatents(
        latents: FloatArray,
        frames: Int,
        latentDim: Int,
    ): IrodoriSpeakerEncoding? = null

    fun predictLatentFramesRich(
        textEncoding: IrodoriTextEncoding,
        captionEncoding: IrodoriTextEncoding?,
        speakerLatent: FloatArray?,
        maxFrames: Int,
        speakerEncoding: IrodoriSpeakerEncoding? = null,
        styleEncoding: IrodoriTextEncoding? = null,
    ): Int = predictLatentFrames(textEncoding.textState, textEncoding.tokenCount, maxFrames)

    fun buildContextKvRich(
        textEncoding: IrodoriTextEncoding,
        captionEncoding: IrodoriTextEncoding?,
        speakerLatent: FloatArray?,
        speakerEncoding: IrodoriSpeakerEncoding? = null,
        styleEncoding: IrodoriTextEncoding? = null,
    ): IrodoriRichContextKv {
        val flat = buildContextKv(textEncoding.textState, speakerLatent)
        return IrodoriRichContextKv(
            tensors = emptyMap(),
            textMask = textEncoding.mask,
            speakerMask = speakerEncoding?.speakerMask
                ?: floatArrayOf(if (speakerLatent != null && speakerLatent.isNotEmpty()) 1.0f else 0.0f),
            captionMask = captionEncoding?.mask ?: floatArrayOf(0.0f),
            numLayers = 12,
            legacyFlat = flat,
            styleMask = styleEncoding?.mask ?: floatArrayOf(0.0f),
        )
    }

    fun runDitStepRich(
        latents: FloatArray,
        frames: Int,
        latentDim: Int,
        tStart: Float,
        tEnd: Float,
        contextKv: IrodoriRichContextKv,
    ): FloatArray = runDitStep(latents, frames, latentDim, tStart, tEnd, contextKv.legacyFlat)

    fun close()

    private fun tokenCountOrFallback(size: Int): Int = size.coerceAtLeast(1)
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
    private data class SubmodelEpSpec(
        val ep: String, // "cpu_xnnpack" | "cpu_mlas" | "qnn_gpu_fp16" | "qnn_gpu_fp32" | "qnn_htp" | "qnn_htp_fp32" | "qnn_htp_sustained"
        val threads: Int,
    )

    private var env: OrtEnvironment? = null
    private var loadedManifest: IrodoriModelPackManifest = IrodoriModelPackManifest()
    private var loadedFiles: ResolvedIrodoriModelFiles? = null
    private var loadedConfig: EngineRuntimeConfig = EngineRuntimeConfig()
    private var textEncoderSession: OrtSession? = null
    private var styleFrontendSession: OrtSession? = null
    private var voiceFrontendSession: OrtSession? = null
    private var prefixEncoderSession: OrtSession? = null
    private var durationSession: OrtSession? = null
    private var contextKvSession: OrtSession? = null
    private var ditSession: OrtSession? = null
    private var speakerEncoderSession: OrtSession? = null
    private var decoderSession: OrtSession? = null

    private val _submodelProviders = ConcurrentHashMap<String, String>()
    override val submodelProviders: Map<String, String> get() = _submodelProviders.toMap()

    private var _activeMode: IrodoriExecutionMode = IrodoriExecutionMode.CPU_INT8
    override val activeMode: IrodoriExecutionMode get() = _activeMode

    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    private var ioSummary: String = ""

    override fun load(
        files: ResolvedIrodoriModelFiles,
        requestedBackend: EngineBackend,
        cpuThreads: Int,
        qnnCacheDir: File?,
    ) {
        loadWithConfig(
            files = files,
            config = EngineRuntimeConfig(
                preferredBackend = requestedBackend,
                cpuThreads = cpuThreads,
                gpuCacheDir = qnnCacheDir,
            ),
            qnnCacheDir = qnnCacheDir,
        )
    }

    override fun loadWithConfig(
        files: ResolvedIrodoriModelFiles,
        config: EngineRuntimeConfig,
        qnnCacheDir: File?,
    ) {
        close()
        loadedManifest = files.manifest
        loadedFiles = files
        loadedConfig = config
        val ortEnv = OrtEnvironment.getEnvironment()
        env = ortEnv

        val textRes = createSubmodelSession(ortEnv, "text", files.textEncoder, config, qnnCacheDir)
        textEncoderSession = textRes.first
        _submodelProviders["text"] = textRes.second

        if (files.voiceFrontend != null) {
            val voiceRes = createSubmodelSession(ortEnv, "voice", files.voiceFrontend, config, qnnCacheDir)
            voiceFrontendSession = voiceRes.first
            _submodelProviders["voice"] = voiceRes.second
        } else {
            _submodelProviders["voice"] = "none"
        }

        if (files.styleFrontend != null) {
            val styleRes = createSubmodelSession(ortEnv, "style", files.styleFrontend, config, qnnCacheDir)
            styleFrontendSession = styleRes.first
            _submodelProviders["style"] = styleRes.second
        } else {
            _submodelProviders["style"] = "none"
        }

        if (files.prefixEncoder != null) {
            val prefRes = createSubmodelSession(ortEnv, "prefix", files.prefixEncoder, config, qnnCacheDir)
            prefixEncoderSession = prefRes.first
            _submodelProviders["prefix"] = prefRes.second
        } else {
            _submodelProviders["prefix"] = "none"
        }

        val durRes = createSubmodelSession(ortEnv, "dur", files.duration, config, qnnCacheDir)
        durationSession = durRes.first
        _submodelProviders["dur"] = durRes.second

        if (files.contextKv != null) {
            val ctxRes = createSubmodelSession(ortEnv, "ctx", files.contextKv, config, qnnCacheDir)
            contextKvSession = ctxRes.first
            _submodelProviders["ctx"] = ctxRes.second
        } else {
            _submodelProviders["ctx"] = "direct-v5"
        }

        if (files.speakerEncoder != null) {
            val spkRes = createSubmodelSession(ortEnv, "spk", files.speakerEncoder, config, qnnCacheDir)
            speakerEncoderSession = spkRes.first
            _submodelProviders["spk"] = spkRes.second
        } else {
            _submodelProviders["spk"] = "none"
        }

        val decRes = createSubmodelSession(ortEnv, "dec", files.decoder, config, qnnCacheDir)
        decoderSession = decRes.first
        _submodelProviders["dec"] = decRes.second

        val ditRes = createSubmodelSession(ortEnv, "dit", files.ditStep, config, qnnCacheDir)
        ditSession = ditRes.first
        _submodelProviders["dit"] = ditRes.second

        _activeMode = when {
            _submodelProviders.values.any { it.startsWith("QNN_HTP") } -> IrodoriExecutionMode.NPU_QNN_HTP
            _submodelProviders.values.any { it.startsWith("QNN_GPU") } -> IrodoriExecutionMode.GPU_QNN
            else -> IrodoriExecutionMode.CPU_INT8
        }

        ioSummary = buildString {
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
        refreshDiagnostics()
    }

    private fun refreshDiagnostics() {
        val files = loadedFiles
        val providersStr = listOf("text", "dur", "ctx", "dit", "dec", "spk")
            .joinToString(",") { role -> "$role=${_submodelProviders[role] ?: "none"}" }
        _diagnostics = buildString {
            append(providersStr)
            if (files != null) {
                append(" | sampler=")
                append(files.samplerType.name.lowercase())
                append(" | decoder=")
                append(files.decoderLabel)
                append(" (")
                append(files.effectiveSampleRate)
                append("Hz) | version=")
                append(files.manifest.modelVersion)
            }
            if (ioSummary.isNotEmpty()) {
                append("\nIO: ")
                append(ioSummary)
            }
        }
    }

    private fun resolveSubmodelSpec(
        role: String,
        modelFile: File,
        config: EngineRuntimeConfig,
    ): SubmodelEpSpec {
        val baseThreads = config.cpuThreads.coerceIn(1, 12)
        val rawOverride = (config.irodoriSubmodelOverrides[role] ?: config.irodoriSubmodelOverrides["*"])?.trim()
        if (!rawOverride.isNullOrEmpty()) {
            val parts = rawOverride.split(":")
            val defaultCpuEp = if (config.irodoriUseXnnpack) "cpu_xnnpack" else "cpu_mlas"
            val ep = parts[0].trim().lowercase().ifEmpty { defaultCpuEp }
            val threads = parts.getOrNull(1)?.trim()?.toIntOrNull()?.coerceIn(1, 12) ?: baseThreads
            return SubmodelEpSpec(ep = ep, threads = threads)
        }

        // Benchmark-optimal hybrid CPU placement on ARM64 (SM8750):
        // - Dynamic INT8 Transformer models (`text`, `dit`, `spk`) run fastest on ORT MLAS (ARM64 i8mm/sdot)
        // - FP32 models (`dur`, `ctx`, `dec`) run fastest on XNNPACK (with thread caps on tiny aux nets)
        fun hybridCpuSpec(): SubmodelEpSpec {
            if (!config.irodoriUseXnnpack) {
                return SubmodelEpSpec(ep = "cpu_mlas", threads = baseThreads)
            }
            return when (role) {
                "text", "voice", "style", "prefix", "dit", "spk" -> SubmodelEpSpec(ep = "cpu_mlas", threads = baseThreads)
                "dur" -> {
                    val isInt8 = modelFile.name.contains("int8", ignoreCase = true)
                    SubmodelEpSpec(
                        ep = if (isInt8) "cpu_mlas" else "cpu_xnnpack",
                        threads = min(4, baseThreads),
                    )
                }
                "ctx" -> SubmodelEpSpec(ep = "cpu_xnnpack", threads = min(6, baseThreads))
                else -> SubmodelEpSpec(ep = "cpu_xnnpack", threads = baseThreads)
            }
        }

        return when (config.preferredBackend) {
            EngineBackend.QNN_HTP -> when {
                // Only delegate DiT to QNN HTP when a static QDQ model is present; dynamic INT8 falls back to CPU
                role == "dit" && modelFile.name.contains("qdq", ignoreCase = true) ->
                    SubmodelEpSpec(ep = "qnn_htp", threads = baseThreads)
                role == "dec" && modelFile.name.contains("qnn", ignoreCase = true) ->
                    SubmodelEpSpec(ep = "qnn_htp", threads = baseThreads)
                else -> hybridCpuSpec()
            }
            EngineBackend.OPENCL -> when (role) {
                "dit", "dec" -> SubmodelEpSpec(ep = "qnn_gpu_fp16", threads = baseThreads)
                else -> hybridCpuSpec()
            }
            EngineBackend.CPU -> hybridCpuSpec()
        }
    }

    private fun createCpuSessionOptions(
        cpuThreads: Int,
        useXnnpack: Boolean = loadedConfig.irodoriUseXnnpack,
        allowSpinning: Boolean = loadedConfig.irodoriAllowSpinning,
    ): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(cpuThreads.coerceAtLeast(1))
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            runCatching {
                addConfigEntry("session.intra_op.allow_spinning", if (allowSpinning) "1" else "0")
            }
            if (useXnnpack) {
                runCatching {
                    addXnnpack(mapOf("intra_op_num_threads" to cpuThreads.coerceAtLeast(1).toString()))
                }
            }
        }
    }

    private fun createSubmodelSession(
        ortEnv: OrtEnvironment,
        role: String,
        modelFile: File,
        config: EngineRuntimeConfig,
        qnnCacheDir: File?,
    ): Pair<OrtSession, String> {
        val spec = resolveSubmodelSpec(role, modelFile, config)
        val fallbackXnn = config.irodoriUseXnnpack
        fun makeCpuFallback(tag: String): Pair<OrtSession, String> {
            val opts = createCpuSessionOptions(
                cpuThreads = spec.threads,
                useXnnpack = fallbackXnn,
                allowSpinning = config.irodoriAllowSpinning,
            )
            return try {
                ortEnv.createSession(modelFile.absolutePath, opts) to tag
            } finally {
                opts.close()
            }
        }

        return when (spec.ep) {
            "qnn_htp", "qnn_htp_fp32", "qnn_htp_sustained" -> {
                val htpMode = if (spec.ep == "qnn_htp_sustained") "sustained_high_performance" else "burst"
                val fp16Flag = if (spec.ep == "qnn_htp_fp32") "0" else "1"
                val attempt = runCatching {
                    val qnnOpts = OrtSession.SessionOptions().apply {
                        setIntraOpNumThreads(spec.threads)
                        setInterOpNumThreads(1)
                        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    }
                    try {
                        val qnnConfig = buildMap {
                            put("backend_path", "libQnnHtp.so")
                            put("htp_performance_mode", htpMode)
                            put("htp_graph_finalization_optimization_mode", "3")
                            put("enable_htp_fp16_precision", fp16Flag)
                            if (qnnCacheDir != null) {
                                qnnCacheDir.mkdirs()
                                val cacheKey = "${role}_${modelFile.nameWithoutExtension}_fp16${fp16Flag}.bin"
                                put("qnn_context_cache_enable", "1")
                                put("qnn_context_cache_path", File(qnnCacheDir, cacheKey).absolutePath)
                            }
                        }
                        qnnOpts.addQnn(qnnConfig)
                        ortEnv.createSession(modelFile.absolutePath, qnnOpts)
                    } finally {
                        qnnOpts.close()
                    }
                }
                if (attempt.isSuccess) {
                    val label = if (fp16Flag == "1") "QNN_HTP($htpMode,fp16)" else "QNN_HTP($htpMode,fp32)"
                    attempt.getOrThrow() to label
                } else {
                    val reason = attempt.exceptionOrNull()?.message?.take(36) ?: "err"
                    makeCpuFallback("CPU_FB_HTP(${spec.threads}T:$reason)")
                }
            }
            "qnn_gpu", "qnn_gpu_fp16", "qnn_gpu_fp32" -> {
                val prec = if (spec.ep == "qnn_gpu_fp32") "fp32" else "fp16"
                val attempt = runCatching {
                    val gpuOpts = OrtSession.SessionOptions().apply {
                        setIntraOpNumThreads(spec.threads)
                        setInterOpNumThreads(1)
                        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                    }
                    try {
                        gpuOpts.addQnn(
                            mapOf(
                                "backend_path" to "libQnnGpu.so",
                                "qnn_gpu_precision_mode" to prec,
                            ),
                        )
                        ortEnv.createSession(modelFile.absolutePath, gpuOpts)
                    } finally {
                        gpuOpts.close()
                    }
                }
                if (attempt.isSuccess) {
                    attempt.getOrThrow() to "QNN_GPU($prec)"
                } else {
                    val reason = attempt.exceptionOrNull()?.message?.take(36) ?: "err"
                    makeCpuFallback("CPU_FB_GPU(${spec.threads}T:$reason)")
                }
            }
            "cpu_mlas" -> {
                val opts = createCpuSessionOptions(
                    cpuThreads = spec.threads,
                    useXnnpack = false,
                    allowSpinning = config.irodoriAllowSpinning,
                )
                try {
                    ortEnv.createSession(modelFile.absolutePath, opts) to "CPU_MLAS(${spec.threads}T)"
                } finally {
                    opts.close()
                }
            }
            else -> {
                val opts = createCpuSessionOptions(
                    cpuThreads = spec.threads,
                    useXnnpack = true,
                    allowSpinning = config.irodoriAllowSpinning,
                )
                try {
                    ortEnv.createSession(modelFile.absolutePath, opts) to "CPU_XNN(${spec.threads}T)"
                } finally {
                    opts.close()
                }
            }
        }
    }

    private fun fallbackSubmodelToCpu(role: String, reason: String) {
        val ortEnv = checkNotNull(env)
        val files = checkNotNull(loadedFiles)
        val file = when (role) {
            "text" -> files.textEncoder
            "voice" -> files.voiceFrontend ?: return
            "style" -> files.styleFrontend ?: return
            "prefix" -> files.prefixEncoder ?: return
            "dur" -> files.duration
            "ctx" -> files.contextKv ?: return
            "dit" -> files.ditStep
            "dec" -> files.decoder
            "spk" -> files.speakerEncoder ?: return
            else -> return
        }
        val threads = loadedConfig.cpuThreads.coerceIn(1, 12)
        val opts = createCpuSessionOptions(
            cpuThreads = threads,
            useXnnpack = loadedConfig.irodoriUseXnnpack,
            allowSpinning = loadedConfig.irodoriAllowSpinning,
        )
        val nextSession = try {
            ortEnv.createSession(file.absolutePath, opts)
        } finally {
            opts.close()
        }
        when (role) {
            "text" -> { runCatching { textEncoderSession?.close() }; textEncoderSession = nextSession }
            "voice" -> { runCatching { voiceFrontendSession?.close() }; voiceFrontendSession = nextSession }
            "style" -> { runCatching { styleFrontendSession?.close() }; styleFrontendSession = nextSession }
            "prefix" -> { runCatching { prefixEncoderSession?.close() }; prefixEncoderSession = nextSession }
            "dur" -> { runCatching { durationSession?.close() }; durationSession = nextSession }
            "ctx" -> { runCatching { contextKvSession?.close() }; contextKvSession = nextSession }
            "dit" -> { runCatching { ditSession?.close() }; ditSession = nextSession }
            "dec" -> { runCatching { decoderSession?.close() }; decoderSession = nextSession }
            "spk" -> { runCatching { speakerEncoderSession?.close() }; speakerEncoderSession = nextSession }
        }
        _submodelProviders[role] = "CPU_RT_FB(${threads}T:${reason.take(28)})"
        if (!_submodelProviders.values.any { it.startsWith("QNN_") }) {
            _activeMode = IrodoriExecutionMode.CPU_INT8
        }
        refreshDiagnostics()
    }

    private inline fun <T> runWithQnnFallback(role: String, block: () -> T): T {
        return try {
            block()
        } catch (t: Throwable) {
            val prov = _submodelProviders[role].orEmpty()
            if (prov.startsWith("QNN_")) {
                fallbackSubmodelToCpu(role, t.message ?: t::class.simpleName.orEmpty())
                block()
            } else {
                throw t
            }
        }
    }

    private fun createFloatTensorForInput(
        ortEnv: OrtEnvironment,
        session: OrtSession,
        inputName: String,
        data: FloatArray,
        shape: LongArray,
    ): OnnxTensor {
        val ti = session.inputInfo[inputName]?.info as? TensorInfo
        return if (ti?.type == OnnxJavaType.FLOAT16) {
            val halfs = ShortArray(data.size) { i -> floatToHalf(data[i]) }
            OnnxTensor.createTensor(ortEnv, ShortBuffer.wrap(halfs), shape, OnnxJavaType.FLOAT16)
        } else {
            OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(data), shape)
        }
    }

    private fun createBoolTensor(
        ortEnv: OrtEnvironment,
        data: BooleanArray,
        shape: LongArray,
    ): OnnxTensor {
        val bb = ByteBuffer.allocateDirect(data.size)
        for (b in data) bb.put(if (b) 1.toByte() else 0.toByte())
        bb.rewind()
        return OnnxTensor.createTensor(ortEnv, bb, shape, OnnxJavaType.BOOL)
    }

    private fun createMaskTensorForInput(
        ortEnv: OrtEnvironment,
        session: OrtSession,
        inputName: String,
        maskFloats: FloatArray,
        shape: LongArray,
    ): OnnxTensor {
        val ti = session.inputInfo[inputName]?.info as? TensorInfo
        return when (ti?.type) {
            OnnxJavaType.BOOL -> createBoolTensor(ortEnv, BooleanArray(maskFloats.size) { maskFloats[it] > 0.5f }, shape)
            OnnxJavaType.INT64 -> OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(LongArray(maskFloats.size) { if (maskFloats[it] > 0.5f) 1L else 0L }), shape)
            else -> createFloatTensorForInput(ortEnv, session, inputName, maskFloats, shape)
        }
    }

    private fun fixedSeqLenFor(session: OrtSession, inputName: String, axis: Int = 1): Int? {
        val ti = session.inputInfo[inputName]?.info as? TensorInfo ?: return null
        val dim = ti.shape.getOrNull(axis) ?: return null
        return if (dim > 0L) dim.toInt() else null
    }

    private fun padOrTruncateFloatRows(
        src: FloatArray,
        srcRows: Int,
        cols: Int,
        targetRows: Int,
    ): FloatArray {
        if (srcRows == targetRows && src.size == targetRows * cols) return src
        val out = FloatArray(targetRows * cols)
        val copyCount = min(src.size, min(srcRows, targetRows) * cols)
        if (copyCount > 0) System.arraycopy(src, 0, out, 0, copyCount)
        return out
    }

    private fun padOrTruncateMask(src: FloatArray, targetLen: Int): FloatArray {
        if (src.size == targetLen) return src
        val out = FloatArray(targetLen)
        val copyCount = min(src.size, targetLen)
        if (copyCount > 0) System.arraycopy(src, 0, out, 0, copyCount)
        return out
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

    override fun encodeSpeakerFromLatents(
        latents: FloatArray,
        frames: Int,
        latentDim: Int,
    ): IrodoriSpeakerEncoding? {
        val ortEnv = env ?: return null
        if (speakerEncoderSession == null) return null
        // Align to speaker_patch_size=4 and cap at export ref_len=100 frames (~4.0s)
        val usableFrames = ((frames.coerceAtMost(100)) / 4) * 4
        if (usableFrames < 4) return null

        val refData = if (usableFrames * latentDim <= latents.size) {
            latents.copyOfRange(0, usableFrames * latentDim)
        } else {
            return null
        }
        val refMask = FloatArray(usableFrames) { 1.0f }
        return try {
            runWithQnnFallback("spk") {
                val session = speakerEncoderSession ?: return@runWithQnnFallback null
                val inputNames = session.inputNames.toList()
                if (inputNames.none { it.contains("latent", ignoreCase = true) }) {
                    return@runWithQnnFallback null
                }
                val created = ArrayList<OnnxTensor>(2)
                try {
                    val feed = LinkedHashMap<String, OnnxTensor>()
                    val refName = inputNames.first { it.contains("latent", ignoreCase = true) }
                    val refTensor = createFloatTensorForInput(
                        ortEnv,
                        session,
                        refName,
                        refData,
                        longArrayOf(1L, usableFrames.toLong(), latentDim.toLong()),
                    )
                    created.add(refTensor)
                    feed[refName] = refTensor

                    val maskName = inputNames.firstOrNull { it != refName }
                    if (maskName != null) {
                        val maskTensor = createMaskTensorForInput(
                            ortEnv,
                            session,
                            maskName,
                            refMask,
                            longArrayOf(1L, usableFrames.toLong()),
                        )
                        created.add(maskTensor)
                        feed[maskName] = maskTensor
                    }

                    session.run(feed).use { result ->
                        val stateTensor = result[0] as? OnnxTensor
                        val stateData = extractTensorFloats(result[0])
                        val stateShape = stateTensor?.info?.shape
                        val hiddenDim = if (stateShape != null && stateShape.size >= 3 && stateShape[2] > 0L) {
                            stateShape[2].toInt()
                        } else {
                            loadedManifest.speakerDim.coerceAtLeast(1)
                        }
                        val outFrames = if (stateShape != null && stateShape.size >= 2 && stateShape[1] > 0L) {
                            stateShape[1].toInt()
                        } else {
                            (stateData.size / hiddenDim).coerceAtLeast(1)
                        }
                        val outMask = if (result.size() > 1) {
                            extractTensorFloats(result[1])
                        } else {
                            FloatArray(outFrames) { 1.0f }
                        }
                        IrodoriSpeakerEncoding(
                            speakerState = stateData,
                            speakerMask = outMask,
                            frameCount = outFrames,
                            hiddenDim = hiddenDim,
                        )
                    }
                } finally {
                    created.forEach { runCatching { it.close() } }
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    override fun encodeText(tokenIds: LongArray, attentionMask: LongArray): FloatArray =
        encodeTextRich(tokenIds, attentionMask).textState

    override fun encodeTextRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding =
        runFrontendSession("text", checkNotNull(textEncoderSession), tokenIds, attentionMask)

    override fun encodeVoiceCaptionRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding {
        val voiceSess = voiceFrontendSession
        return if (voiceSess != null) {
            runFrontendSession("voice", voiceSess, tokenIds, attentionMask)
        } else {
            encodeTextRich(tokenIds, attentionMask)
        }
    }

    override fun encodeStyleInstructRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding? {
        val styleSess = styleFrontendSession ?: return null
        return runFrontendSession("style", styleSess, tokenIds, attentionMask)
    }

    private fun runFrontendSession(
        role: String,
        session: OrtSession,
        tokenIds: LongArray,
        attentionMask: LongArray,
    ): IrodoriTextEncoding {
        val ortEnv = checkNotNull(env)
        val names = session.inputNames.toList()
        val idName = names.firstOrNull { it.contains("id", ignoreCase = true) } ?: names.getOrElse(0) { "input_ids" }
        val fixedLen = fixedSeqLenFor(session, idName, axis = 1)
        val seqLen = fixedLen ?: tokenIds.size
        val paddedIds = if (seqLen == tokenIds.size) {
            tokenIds
        } else {
            LongArray(seqLen).also { dst ->
                System.arraycopy(tokenIds, 0, dst, 0, min(tokenIds.size, seqLen))
            }
        }
        val maskFloats = FloatArray(seqLen) { i ->
            if (i < tokenIds.size && attentionMask.getOrElse(i) { 1L } != 0L) 1.0f else 0.0f
        }
        return runWithQnnFallback(role) {
            val created = ArrayList<OnnxTensor>(2)
            try {
                val idTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(paddedIds), longArrayOf(1L, seqLen.toLong()))
                created.add(idTensor)

                val feed = LinkedHashMap<String, OnnxTensor>()
                feed[idName] = idTensor

                val maskName = names.firstOrNull { it != idName }
                if (maskName != null) {
                    val maskTensor = createMaskTensorForInput(
                        ortEnv = ortEnv,
                        session = session,
                        inputName = maskName,
                        maskFloats = maskFloats,
                        shape = longArrayOf(1L, seqLen.toLong()),
                    )
                    created.add(maskTensor)
                    feed[maskName] = maskTensor
                }

                session.run(feed).use { result ->
                    val textTensor = result[0] as? OnnxTensor
                    val textData = extractTensorFloats(result[0])
                    val textShape = textTensor?.info?.shape
                    val hiddenDim = if (textShape != null && textShape.size >= 3 && textShape[2] > 0L) {
                        textShape[2].toInt()
                    } else {
                        (textData.size / seqLen.coerceAtLeast(1)).coerceAtLeast(1)
                    }
                    val captionData = if (result.size() > 1) extractTensorFloats(result[1]) else null
                    IrodoriTextEncoding(
                        textState = textData,
                        captionState = captionData,
                        tokenCount = seqLen,
                        hiddenDim = hiddenDim,
                        mask = maskFloats,
                    )
                }
            } catch (t: Throwable) {
                throw IllegalStateException("encode($role) failed: ${t.message} | ${describeSession(role, session)}", t)
            } finally {
                created.forEach { runCatching { it.close() } }
            }
        }
    }

    override fun predictLatentFrames(textHidden: FloatArray, tokenCount: Int, maxFrames: Int): Int {
        val encoding = IrodoriTextEncoding(
            textState = textHidden,
            captionState = null,
            tokenCount = tokenCount,
            hiddenDim = (textHidden.size / tokenCount.coerceAtLeast(1)).coerceAtLeast(1),
            mask = FloatArray(tokenCount) { 1.0f },
        )
        return predictLatentFramesRich(encoding, null, null, maxFrames)
    }

    override fun predictLatentFramesRich(
        textEncoding: IrodoriTextEncoding,
        captionEncoding: IrodoriTextEncoding?,
        speakerLatent: FloatArray?,
        maxFrames: Int,
        speakerEncoding: IrodoriSpeakerEncoding?,
        styleEncoding: IrodoriTextEncoding?,
    ): Int {
        val ortEnv = checkNotNull(env)
        return runWithQnnFallback("dur") {
            val session = checkNotNull(durationSession)
            val inputNames = session.inputNames.toSet()
            val outputName = session.outputNames.firstOrNull().orEmpty()
            val created = ArrayList<OnnxTensor>(12)
            try {
                val feed = LinkedHashMap<String, OnnxTensor>()
                fun addFloat(name: String, data: FloatArray, shape: LongArray) {
                    if (name in inputNames) {
                        val t = createFloatTensorForInput(ortEnv, session, name, data, shape)
                        created.add(t)
                        feed[name] = t
                    }
                }
                fun addMask(name: String, data: FloatArray, shape: LongArray) {
                    if (name in inputNames) {
                        val t = createMaskTensorForInput(ortEnv, session, name, data, shape)
                        created.add(t)
                        feed[name] = t
                    }
                }

                // v5 8-model layout (`withgumi` / PDD-2step): text, speaker, speaker_mask, voice, voice_mask, style, style_mask, silent, unit, scope_source
                val isV5Duration = "voice" in inputNames || "silent" in inputNames || "scope_source" in inputNames
                if (isV5Duration) {
                    val textLen = fixedSeqLenFor(session, "text", axis = 1) ?: textEncoding.tokenCount
                    val textData = padOrTruncateFloatRows(textEncoding.textState, textEncoding.tokenCount, textEncoding.hiddenDim, textLen)
                    val textMask = padOrTruncateMask(textEncoding.mask, textLen)
                    addFloat("text", textData, longArrayOf(1L, textLen.toLong(), textEncoding.hiddenDim.toLong()))

                    val spkLen = fixedSeqLenFor(session, "speaker", axis = 1) ?: 64
                    val spkDim = speakerEncoding?.hiddenDim ?: loadedManifest.speakerDim.coerceAtLeast(1)
                    val hasSpeaker = speakerEncoding != null || (speakerLatent != null && speakerLatent.size >= spkDim)
                    val rawSpkFrames = when {
                        speakerEncoding != null -> speakerEncoding.frameCount
                        hasSpeaker -> (speakerLatent!!.size / spkDim).coerceAtLeast(1)
                        else -> 0
                    }
                    val rawSpkData = when {
                        speakerEncoding != null -> speakerEncoding.speakerState
                        hasSpeaker -> speakerLatent!!
                        else -> FloatArray(0)
                    }
                    val rawSpkMask = speakerEncoding?.speakerMask ?: FloatArray(rawSpkFrames) { 1.0f }
                    addFloat("speaker", padOrTruncateFloatRows(rawSpkData, rawSpkFrames, spkDim, spkLen), longArrayOf(1L, spkLen.toLong(), spkDim.toLong()))
                    addMask("speaker_mask", padOrTruncateMask(rawSpkMask, spkLen), longArrayOf(1L, spkLen.toLong()))

                    val voiceLen = fixedSeqLenFor(session, "voice", axis = 1) ?: 64
                    val voiceDim = captionEncoding?.hiddenDim ?: loadedManifest.captionDim.coerceAtLeast(1)
                    val voiceData = if (captionEncoding != null) {
                        padOrTruncateFloatRows(captionEncoding.textState, captionEncoding.tokenCount, voiceDim, voiceLen)
                    } else {
                        FloatArray(voiceLen * voiceDim)
                    }
                    val voiceMask = if (captionEncoding != null) padOrTruncateMask(captionEncoding.mask, voiceLen) else FloatArray(voiceLen)
                    addFloat("voice", voiceData, longArrayOf(1L, voiceLen.toLong(), voiceDim.toLong()))
                    addMask("voice_mask", voiceMask, longArrayOf(1L, voiceLen.toLong()))

                    val styleLen = fixedSeqLenFor(session, "style", axis = 1) ?: 64
                    val styleDim = styleEncoding?.hiddenDim ?: loadedManifest.captionDim.coerceAtLeast(1)
                    val styleData = if (styleEncoding != null) {
                        padOrTruncateFloatRows(styleEncoding.textState, styleEncoding.tokenCount, styleDim, styleLen)
                    } else {
                        FloatArray(styleLen * styleDim)
                    }
                    val styleMask = if (styleEncoding != null) padOrTruncateMask(styleEncoding.mask, styleLen) else FloatArray(styleLen)
                    addFloat("style", styleData, longArrayOf(1L, styleLen.toLong(), styleDim.toLong()))
                    addMask("style_mask", styleMask, longArrayOf(1L, styleLen.toLong()))

                    if ("silent" in inputNames) {
                        // Padding positions are marked silent=true so padded slots contribute zero duration
                        val silentArr = BooleanArray(textLen) { i -> textMask[i] <= 0.5f }
                        val t = createBoolTensor(ortEnv, silentArr, longArrayOf(textLen.toLong()))
                        created.add(t)
                        feed["silent"] = t
                    }
                    if ("unit" in inputNames) {
                        val unitArr = LongArray(textLen) { -1L }
                        val t = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(unitArr), longArrayOf(textLen.toLong()))
                        created.add(t)
                        feed["unit"] = t
                    }
                    if ("scope_source" in inputNames) {
                        val scopeCols = fixedSeqLenFor(session, "scope_source", axis = 1) ?: 7
                        val scopeArr = LongArray(textLen * scopeCols) { -1L }
                        val t = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(scopeArr), longArrayOf(textLen.toLong(), scopeCols.toLong()))
                        created.add(t)
                        feed["scope_source"] = t
                    }
                } else {
                    val textInputName = session.inputNames.firstOrNull { it.contains("text_state", ignoreCase = true) }
                        ?: session.inputNames.first()
                    addFloat(
                        textInputName,
                        textEncoding.textState,
                        longArrayOf(1L, textEncoding.tokenCount.toLong(), textEncoding.hiddenDim.toLong()),
                    )
                    addFloat("text_mask", textEncoding.mask, longArrayOf(1L, textEncoding.tokenCount.toLong()))

                    val spkDim = speakerEncoding?.hiddenDim ?: loadedManifest.speakerDim.coerceAtLeast(1)
                    val hasSpeaker = speakerEncoding != null || (speakerLatent != null && speakerLatent.size >= spkDim)
                    val spkFrames = when {
                        speakerEncoding != null -> speakerEncoding.frameCount
                        hasSpeaker -> (speakerLatent!!.size / spkDim).coerceAtLeast(1)
                        else -> 1
                    }
                    val spkData = when {
                        speakerEncoding != null -> speakerEncoding.speakerState
                        hasSpeaker -> speakerLatent!!
                        else -> FloatArray(spkDim)
                    }
                    addFloat("speaker_state", spkData, longArrayOf(1L, spkFrames.toLong(), spkDim.toLong()))
                    addFloat("has_speaker", floatArrayOf(if (hasSpeaker) 1.0f else 0.0f), longArrayOf(1L))

                    val capDim = loadedManifest.captionDim.coerceAtLeast(1)
                    val capState = captionEncoding?.captionState ?: captionEncoding?.textState
                    val hasCaption = captionEncoding != null && capState != null && capState.isNotEmpty()
                    val capTokens = if (hasCaption) captionEncoding!!.tokenCount else 1
                    val capData = if (hasCaption) capState!! else FloatArray(capDim)
                    val capMask = if (hasCaption) captionEncoding!!.mask else floatArrayOf(0.0f)
                    addFloat("caption_state", capData, longArrayOf(1L, capTokens.toLong(), capDim.toLong()))
                    addFloat("caption_mask", capMask, longArrayOf(1L, capTokens.toLong()))
                    addFloat("has_caption", floatArrayOf(if (hasCaption) 1.0f else 0.0f), longArrayOf(1L))
                }

                session.run(feed).use { result ->
                    val raw = extractTensorFloats(result[0])
                    val value = raw.firstOrNull()
                    val predicted = when {
                        value == null || !value.isFinite() -> textEncoding.tokenCount * 3
                        outputName.contains("log", ignoreCase = true) -> expm1(value.toDouble()).roundToInt()
                        else -> value.roundToInt()
                    }
                    predicted.coerceIn(16, maxFrames.coerceAtLeast(32))
                }
            } catch (t: Throwable) {
                throw IllegalStateException("predictLatentFrames failed: ${t.message} | ${describeSession("dur", session)}", t)
            } finally {
                created.forEach { runCatching { it.close() } }
            }
        }
    }

    override fun buildContextKv(textHidden: FloatArray, speakerLatent: FloatArray?): FloatArray {
        val dim = loadedManifest.textDim.coerceAtLeast(1)
        val tokens = (textHidden.size / dim).coerceAtLeast(1)
        val enc = IrodoriTextEncoding(
            textState = textHidden,
            captionState = null,
            tokenCount = tokens,
            hiddenDim = dim,
            mask = FloatArray(tokens) { 1.0f },
        )
        return buildContextKvRich(enc, null, speakerLatent).legacyFlat
    }

    override fun buildContextKvRich(
        textEncoding: IrodoriTextEncoding,
        captionEncoding: IrodoriTextEncoding?,
        speakerLatent: FloatArray?,
        speakerEncoding: IrodoriSpeakerEncoding?,
        styleEncoding: IrodoriTextEncoding?,
    ): IrodoriRichContextKv {
        // V5 8-model layout (`withgumi` / PDD-2step) feeds conditioning tensors directly to `dit.int8_dyn.onnx`
        if (contextKvSession == null) {
            val spkDim = speakerEncoding?.hiddenDim ?: loadedManifest.speakerDim.coerceAtLeast(1)
            val hasSpeaker = speakerEncoding != null || (speakerLatent != null && speakerLatent.size >= spkDim)
            val spkFrames = when {
                speakerEncoding != null -> speakerEncoding.frameCount
                hasSpeaker -> (speakerLatent!!.size / spkDim).coerceAtLeast(1)
                else -> 1
            }
            val spkData = when {
                speakerEncoding != null -> speakerEncoding.speakerState
                hasSpeaker -> speakerLatent!!
                else -> FloatArray(spkDim)
            }
            val spkMask = speakerEncoding?.speakerMask
                ?: FloatArray(spkFrames) { if (hasSpeaker) 1.0f else 0.0f }

            val voiceDim = captionEncoding?.hiddenDim ?: loadedManifest.captionDim.coerceAtLeast(1)
            val voiceTokens = captionEncoding?.tokenCount ?: 1
            val voiceData = captionEncoding?.textState ?: FloatArray(voiceDim)
            val voiceMask = captionEncoding?.mask ?: floatArrayOf(0.0f)

            val styleDim = styleEncoding?.hiddenDim ?: loadedManifest.captionDim.coerceAtLeast(1)
            val styleTokens = styleEncoding?.tokenCount ?: 1
            val styleData = styleEncoding?.textState ?: FloatArray(styleDim)
            val styleMask = styleEncoding?.mask ?: floatArrayOf(0.0f)

            val directTensors = linkedMapOf(
                "text" to IrodoriNamedTensor(textEncoding.textState, longArrayOf(1L, textEncoding.tokenCount.toLong(), textEncoding.hiddenDim.toLong())),
                "speaker" to IrodoriNamedTensor(spkData, longArrayOf(1L, spkFrames.toLong(), spkDim.toLong())),
                "voice" to IrodoriNamedTensor(voiceData, longArrayOf(1L, voiceTokens.toLong(), voiceDim.toLong())),
                "style" to IrodoriNamedTensor(styleData, longArrayOf(1L, styleTokens.toLong(), styleDim.toLong())),
            )
            return IrodoriRichContextKv(
                tensors = directTensors,
                textMask = textEncoding.mask,
                speakerMask = spkMask,
                captionMask = voiceMask,
                numLayers = loadedManifest.numLayers,
                styleMask = styleMask,
            )
        }
        val ortEnv = checkNotNull(env)
        return runWithQnnFallback("ctx") {
            val session = checkNotNull(contextKvSession)
            val inputNames = session.inputNames.toList()
            val created = ArrayList<OnnxTensor>(4)
            try {
                val spkDim = speakerEncoding?.hiddenDim ?: loadedManifest.speakerDim.coerceAtLeast(1)
                val hasSpeaker = speakerEncoding != null || (speakerLatent != null && speakerLatent.size >= spkDim)
                val spkFrames = when {
                    speakerEncoding != null -> speakerEncoding.frameCount
                    hasSpeaker -> (speakerLatent!!.size / spkDim).coerceAtLeast(1)
                    else -> 1
                }
                val spkData = when {
                    speakerEncoding != null -> speakerEncoding.speakerState
                    hasSpeaker -> speakerLatent!!
                    else -> FloatArray(spkDim)
                }
                val spkMask = speakerEncoding?.speakerMask
                    ?: FloatArray(spkFrames) { if (hasSpeaker) 1.0f else 0.0f }

                val capDim = loadedManifest.captionDim.coerceAtLeast(1)
                val capState = captionEncoding?.captionState ?: captionEncoding?.textState
                val hasCaption = captionEncoding != null && capState != null && capState.isNotEmpty()
                val capTokens = if (hasCaption) captionEncoding!!.tokenCount else 1
                val capData = if (hasCaption) capState!! else FloatArray(capDim)
                val capMask = if (hasCaption) captionEncoding!!.mask else floatArrayOf(0.0f)

                val feed = LinkedHashMap<String, OnnxTensor>()
                fun addFloat(name: String, data: FloatArray, shape: LongArray) {
                    if (name in inputNames) {
                        val t = createFloatTensorForInput(ortEnv, session, name, data, shape)
                        created.add(t)
                        feed[name] = t
                    }
                }

                val textName = inputNames.firstOrNull { it.contains("text", ignoreCase = true) } ?: inputNames.first()
                addFloat(
                    textName,
                    textEncoding.textState,
                    longArrayOf(1L, textEncoding.tokenCount.toLong(), textEncoding.hiddenDim.toLong()),
                )
                addFloat("speaker_state", spkData, longArrayOf(1L, spkFrames.toLong(), spkDim.toLong()))
                addFloat("caption_state", capData, longArrayOf(1L, capTokens.toLong(), capDim.toLong()))

                // Legacy 2-input fallback if non-standard speaker input name is used
                if (feed.size < inputNames.size) {
                    for (name in inputNames) {
                        if (name !in feed) {
                            val t = createFloatTensorForInput(ortEnv, session, name, spkData, longArrayOf(1L, spkData.size.toLong()))
                            created.add(t)
                            feed[name] = t
                        }
                    }
                }

                val outNames = session.outputNames.toList()
                session.run(feed).use { result ->
                    val namedTensors = LinkedHashMap<String, IrodoriNamedTensor>(outNames.size)
                    var firstFlat = FloatArray(0)
                    for (i in 0 until result.size()) {
                        val outVal = result[i]
                        val data = extractTensorFloats(outVal)
                        if (i == 0) firstFlat = data
                        val shape = (outVal as? OnnxTensor)?.info?.shape ?: longArrayOf(1L, data.size.toLong())
                        val name = outNames.getOrElse(i) { "out_$i" }
                        namedTensors[name] = IrodoriNamedTensor(data = data, shape = shape.copyOf())
                    }
                    IrodoriRichContextKv(
                        tensors = namedTensors,
                        textMask = textEncoding.mask,
                        speakerMask = spkMask,
                        captionMask = capMask,
                        numLayers = loadedManifest.numLayers,
                        legacyFlat = firstFlat,
                    )
                }
            } catch (t: Throwable) {
                throw IllegalStateException("buildContextKv failed: ${t.message} | ${describeSession("ctx", session)}", t)
            } finally {
                created.forEach { runCatching { it.close() } }
            }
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
        val rich = IrodoriRichContextKv(
            tensors = emptyMap(),
            textMask = floatArrayOf(1.0f),
            speakerMask = floatArrayOf(0.0f),
            captionMask = floatArrayOf(0.0f),
            numLayers = loadedManifest.numLayers,
            legacyFlat = contextKv,
        )
        return runDitStepRich(latents, frames, latentDim, tStart, tEnd, rich)
    }

    override fun runDitStepRich(
        latents: FloatArray,
        frames: Int,
        latentDim: Int,
        tStart: Float,
        tEnd: Float,
        contextKv: IrodoriRichContextKv,
    ): FloatArray {
        val ortEnv = checkNotNull(env)
        return runWithQnnFallback("dit") {
            val session = checkNotNull(ditSession)
            val inputInfos = session.inputInfo
            val names = session.inputNames.toList()
            val created = ArrayList<OnnxTensor>(names.size)
            try {
                val feed = LinkedHashMap<String, OnnxTensor>(names.size)
                fun putFloat(name: String, data: FloatArray, shape: LongArray) {
                    val t = createFloatTensorForInput(ortEnv, session, name, data, shape)
                    created.add(t)
                    feed[name] = t
                }

                val deltaT = (tStart - tEnd).coerceAtLeast(0.0f)
                for (name in names) {
                    val kvEntry = contextKv.tensors[name]
                    when {
                        kvEntry != null -> {
                            val fixedRows = fixedSeqLenFor(session, name, axis = 1)
                            if (fixedRows != null && kvEntry.shape.size == 3 && kvEntry.shape[1].toInt() != fixedRows) {
                                val cols = kvEntry.shape[2].toInt()
                                val padded = padOrTruncateFloatRows(kvEntry.data, kvEntry.shape[1].toInt(), cols, fixedRows)
                                putFloat(name, padded, longArrayOf(1L, fixedRows.toLong(), cols.toLong()))
                            } else {
                                putFloat(name, kvEntry.data, kvEntry.shape)
                            }
                        }
                        name == "x_t" || name == "x" || name == "latents" ->
                            putFloat(name, latents, longArrayOf(1L, frames.toLong(), latentDim.toLong()))
                        name == "t" || name == "timestep" ->
                            putFloat(name, floatArrayOf(tStart), longArrayOf(1L))
                        name == "delta_t" || name == "dt" ->
                            putFloat(name, floatArrayOf(deltaT), longArrayOf(1L))
                        name == "r" || name == "t_end" ->
                            putFloat(name, floatArrayOf(tEnd), longArrayOf(1L))
                        name == "text_mask" -> {
                            val len = fixedSeqLenFor(session, name, axis = 1) ?: contextKv.textMask.size
                            val m = padOrTruncateMask(contextKv.textMask, len)
                            val t = createMaskTensorForInput(ortEnv, session, name, m, longArrayOf(1L, len.toLong()))
                            created.add(t); feed[name] = t
                        }
                        name == "speaker_mask" -> {
                            val len = fixedSeqLenFor(session, name, axis = 1) ?: contextKv.speakerMask.size
                            val m = padOrTruncateMask(contextKv.speakerMask, len)
                            val t = createMaskTensorForInput(ortEnv, session, name, m, longArrayOf(1L, len.toLong()))
                            created.add(t); feed[name] = t
                        }
                        name == "caption_mask" || name == "voice_mask" -> {
                            val len = fixedSeqLenFor(session, name, axis = 1) ?: contextKv.captionMask.size
                            val m = padOrTruncateMask(contextKv.captionMask, len)
                            val t = createMaskTensorForInput(ortEnv, session, name, m, longArrayOf(1L, len.toLong()))
                            created.add(t); feed[name] = t
                        }
                        name == "style_mask" -> {
                            val len = fixedSeqLenFor(session, name, axis = 1) ?: contextKv.styleMask.size
                            val m = padOrTruncateMask(contextKv.styleMask, len)
                            val t = createMaskTensorForInput(ortEnv, session, name, m, longArrayOf(1L, len.toLong()))
                            created.add(t); feed[name] = t
                        }
                        name == "prefix" -> {
                            val pLen = fixedSeqLenFor(session, name, axis = 1) ?: 25
                            val pDim = fixedSeqLenFor(session, name, axis = 2) ?: loadedManifest.speakerDim.coerceAtLeast(1)
                            putFloat(name, FloatArray(pLen * pDim), longArrayOf(1L, pLen.toLong(), pDim.toLong()))
                        }
                        name == "prefix_mask" -> {
                            val pLen = fixedSeqLenFor(session, name, axis = 1) ?: 25
                            val t = createMaskTensorForInput(ortEnv, session, name, FloatArray(pLen), longArrayOf(1L, pLen.toLong()))
                            created.add(t); feed[name] = t
                        }
                        name == "prefix_positions" -> {
                            val pLen = fixedSeqLenFor(session, name, axis = 1) ?: 25
                            val t = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(LongArray(pLen) { it.toLong() }), longArrayOf(1L, pLen.toLong()))
                            created.add(t); feed[name] = t
                        }
                        name == "target_start" -> {
                            val t = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(longArrayOf(0L)), longArrayOf(1L))
                            created.add(t); feed[name] = t
                        }
                        name == "latent_mask" -> {
                            val m = FloatArray(frames) { 1.0f }
                            val t = createMaskTensorForInput(ortEnv, session, name, m, longArrayOf(1L, frames.toLong()))
                            created.add(t); feed[name] = t
                        }
                        name == "speaker_kv_scales" -> {
                            val ti = inputInfos[name]?.info as? TensorInfo
                            val scaleLen = ti?.shape?.firstOrNull()?.toInt()?.takeIf { it > 0 } ?: contextKv.numLayers
                            putFloat(name, FloatArray(scaleLen) { 1.0f }, longArrayOf(scaleLen.toLong()))
                        }
                        else -> {
                            // Legacy single-KV fallback
                            putFloat(name, contextKv.legacyFlat, longArrayOf(1L, contextKv.legacyFlat.size.toLong()))
                        }
                    }
                }

                session.run(feed).use { result ->
                    extractTensorFloats(result[0])
                }
            } catch (t: Throwable) {
                throw IllegalStateException("runDitStep failed: ${t.message} | ${describeSession("dit", session)}", t)
            } finally {
                created.forEach { runCatching { it.close() } }
            }
        }
    }

    override fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int): FloatArray {
        val ortEnv = checkNotNull(env)
        return runWithQnnFallback("dec") {
            val session = checkNotNull(decoderSession)
            val inputName = session.inputNames.first()
            val inputShape = (session.inputInfo[inputName]?.info as? TensorInfo)?.shape
            val channelsFirst = inputShape != null && inputShape.size == 3 &&
                inputShape[1] == latentDim.toLong() && inputShape[2] != latentDim.toLong()
            val fixedTimeFrames = if (inputShape != null && inputShape.size == 3) {
                val tDim = if (channelsFirst) inputShape[2] else inputShape[1]
                if (tDim > 0L) tDim.toInt() else -1
            } else {
                -1
            }

            fun runSingleDecode(bufLatents: FloatArray, numFrames: Int): FloatArray {
                val tensorData = if (channelsFirst) {
                    FloatArray(numFrames * latentDim).also { dst ->
                        for (f in 0 until numFrames) {
                            for (d in 0 until latentDim) {
                                dst[d * numFrames + f] = bufLatents[f * latentDim + d]
                            }
                        }
                    }
                } else {
                    bufLatents
                }
                val tensorShape = if (channelsFirst) {
                    longArrayOf(1L, latentDim.toLong(), numFrames.toLong())
                } else {
                    longArrayOf(1L, numFrames.toLong(), latentDim.toLong())
                }
                return createFloatTensorForInput(ortEnv, session, inputName, tensorData, tensorShape).use { tensor ->
                    session.run(mapOf(inputName to tensor)).use { result ->
                        extractTensorFloats(result[0])
                    }
                }
            }

            try {
                if (fixedTimeFrames <= 0 || frames == fixedTimeFrames) {
                    return@runWithQnnFallback runSingleDecode(latents, frames)
                }

                // Fixed-length decoder (e.g. dacvae_decode_qnn_fp16_f64.onnx with T=64)
                val sr = loadedFiles?.effectiveSampleRate ?: loadedManifest.sampleRate
                val samplesPerFrame = (sr / loadedManifest.latentFrameRateHz).roundToInt().coerceAtLeast(1)
                if (frames < fixedTimeFrames) {
                    val padded = FloatArray(fixedTimeFrames * latentDim)
                    System.arraycopy(latents, 0, padded, 0, min(latents.size, frames * latentDim))
                    val decoded = runSingleDecode(padded, fixedTimeFrames)
                    val want = min(decoded.size, frames * samplesPerFrame)
                    return@runWithQnnFallback decoded.copyOfRange(0, want)
                }

                // Sliding fixed-frame windows with overlap + Hann crossfade
                val overlap = min(6, fixedTimeFrames / 4).coerceAtLeast(1)
                val step = (fixedTimeFrames - overlap * 2).coerceAtLeast(1)
                val totalSamples = frames * samplesPerFrame
                val out = FloatArray(totalSamples)
                val fadeSamples = max(1, (sr * 20) / 1000)
                var frameStart = 0
                var writtenEnd = 0
                while (frameStart < frames) {
                    val validEndFrame = min(frames, frameStart + step)
                    val ctxStart = max(0, frameStart - overlap)
                    val availFrames = min(fixedTimeFrames, frames - ctxStart)
                    val padded = FloatArray(fixedTimeFrames * latentDim)
                    System.arraycopy(latents, ctxStart * latentDim, padded, 0, availFrames * latentDim)
                    val decoded = runSingleDecode(padded, fixedTimeFrames)

                    val trimLeft = (frameStart - ctxStart) * samplesPerFrame
                    val targetOutStart = frameStart * samplesPerFrame
                    val targetOutEnd = min(totalSamples, validEndFrame * samplesPerFrame)
                    val copyLen = min(targetOutEnd - targetOutStart, decoded.size - trimLeft).coerceAtLeast(0)

                    if (frameStart == 0 || writtenEnd <= targetOutStart) {
                        System.arraycopy(decoded, trimLeft, out, targetOutStart, copyLen)
                    } else {
                        val blendStart = max(0, targetOutStart - fadeSamples)
                        val blendLen = min(fadeSamples, targetOutStart - blendStart).coerceAtMost(trimLeft)
                        val srcBlendStart = trimLeft - blendLen
                        for (i in 0 until blendLen) {
                            val w = (0.5 * (1.0 - cos(PI * i.toDouble() / blendLen.toDouble()))).toFloat()
                            out[blendStart + i] = out[blendStart + i] * (1.0f - w) + decoded[srcBlendStart + i] * w
                        }
                        System.arraycopy(decoded, trimLeft, out, targetOutStart, copyLen)
                    }
                    writtenEnd = targetOutStart + copyLen
                    if (validEndFrame >= frames) break
                    frameStart = validEndFrame
                }
                out
            } catch (t: Throwable) {
                throw IllegalStateException("decodeWaveform failed: ${t.message} | ${describeSession("dec", session)}", t)
            }
        }
    }

    private fun extractTensorFloats(onnxValue: ai.onnxruntime.OnnxValue): FloatArray {
        val tensor = onnxValue as? OnnxTensor
        if (tensor != null) {
            if (tensor.info?.type == OnnxJavaType.FLOAT16) {
                val sb = tensor.shortBuffer
                if (sb != null) {
                    val dup = sb.duplicate()
                    val out = FloatArray(dup.remaining())
                    for (i in out.indices) {
                        out[i] = halfToFloat(dup.get())
                    }
                    return out
                }
            }
            val fb = tensor.floatBuffer
            if (fb != null) {
                val copy = FloatArray(fb.remaining())
                fb.duplicate().get(copy)
                return copy
            }
        }
        return extractFlatFloatArray(onnxValue.value)
    }

    override fun close() {
        runCatching { textEncoderSession?.close() }
        runCatching { styleFrontendSession?.close() }
        runCatching { voiceFrontendSession?.close() }
        runCatching { prefixEncoderSession?.close() }
        runCatching { durationSession?.close() }
        runCatching { contextKvSession?.close() }
        runCatching { ditSession?.close() }
        runCatching { speakerEncoderSession?.close() }
        runCatching { decoderSession?.close() }
        textEncoderSession = null
        styleFrontendSession = null
        voiceFrontendSession = null
        prefixEncoderSession = null
        durationSession = null
        contextKvSession = null
        ditSession = null
        speakerEncoderSession = null
        decoderSession = null
        _submodelProviders.clear()
        ioSummary = ""
        _diagnostics = "Closed"
    }

    private fun floatToHalf(value: Float): Short {
        val bits = java.lang.Float.floatToIntBits(value)
        val sign = (bits ushr 16) and 0x8000
        var exp = ((bits ushr 23) and 0xFF) - 127 + 15
        var frac = bits and 0x007FFFFF
        if (exp <= 0) {
            if (exp < -10) return sign.toShort()
            frac = (frac or 0x00800000) ushr (1 - exp)
            return (sign or ((frac + 0x1000) ushr 13)).toShort()
        } else if (exp >= 31) {
            return if (exp == 143 && frac != 0) {
                (sign or 0x7E00).toShort() // NaN
            } else {
                (sign or 0x7C00).toShort() // Inf
            }
        }
        val rounded = frac + 0x1000
        if ((rounded and 0x00800000) != 0) {
            exp += 1
            if (exp >= 31) return (sign or 0x7C00).toShort()
            return (sign or (exp shl 10)).toShort()
        }
        return (sign or (exp shl 10) or (rounded ushr 13)).toShort()
    }

    private fun halfToFloat(halfBits: Short): Float {
        val h = halfBits.toInt() and 0xFFFF
        val sign = (h and 0x8000) shl 16
        val exp = (h ushr 10) and 0x1F
        val mant = h and 0x03FF
        val bits = when (exp) {
            0 -> {
                if (mant == 0) {
                    sign
                } else {
                    var m = mant
                    var e = -1
                    while ((m and 0x0400) == 0) {
                        m = m shl 1
                        e -= 1
                    }
                    m = m and 0x03FF
                    sign or ((127 - 15 + 1 + e) shl 23) or (m shl 13)
                }
            }
            31 -> sign or 0x7F800000 or (mant shl 13)
            else -> sign or ((exp - 15 + 127) shl 23) or (mant shl 13)
        }
        return java.lang.Float.intBitsToFloat(bits)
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
    private var tokenizer: HuggingFaceUnigramTokenizer? = null

    @Volatile
    private var runtimeConfig: EngineRuntimeConfig = EngineRuntimeConfig(preferredBackend = EngineBackend.QNN_HTP)

    @Volatile
    private var cachedSpeakerLatent: FloatArray? = null

    @Volatile
    private var autoSessionSpeaker: IrodoriSpeakerEncoding? = null

    @Volatile
    private var autoSessionSpeakerKey: String? = null

    @Volatile
    private var activeVoicePresetId: String = EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID

    @Volatile
    private var activeStyleCaption: String? = null

    @Volatile
    private var cachedVoiceId: String? = null

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var _lastStageProfile: IrodoriStageProfile? = null

    @Volatile
    private var lastStageSummary: String = ""

    private val captionEncodingCache = ConcurrentHashMap<String, IrodoriTextEncoding>()
    private val styleEncodingCache = ConcurrentHashMap<String, IrodoriTextEncoding>()
    private val sessionGeneration = AtomicLong(0L)
    private var backgroundScope: CoroutineScope? = null

    val lastStageProfile: IrodoriStageProfile?
        get() = _lastStageProfile

    val activeExecutionMode: IrodoriExecutionMode
        get() = backend.activeMode

    val runtimeDiagnostics: String
        get() = if (lastStageSummary.isNotBlank()) {
            "${backend.diagnostics}\n$lastStageSummary"
        } else {
            backend.diagnostics
        }

    fun setActiveVoiceAndStyle(voiceId: String?, styleInstruct: String?) {
        val nextVoice = voiceId?.trim()?.takeIf {
            it.isNotEmpty() && it != "default" && it != VoiceProfileStore.DEFAULT_MOCK_VOICE_ID
        } ?: EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID
        val nextCaption = styleInstruct?.trim()?.takeIf { it.isNotEmpty() }
            ?: EngineVoiceCatalog.resolveIrodoriCaption(nextVoice, "")
        val nextKey = "$nextVoice|${nextCaption.orEmpty()}"
        if (autoSessionSpeakerKey != nextKey) {
            autoSessionSpeaker = null
            autoSessionSpeakerKey = nextKey
        }
        activeVoicePresetId = nextVoice
        activeStyleCaption = nextCaption
    }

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
            decoderOverride = config.irodoriDecoderOverride,
            modelFileOverrides = config.irodoriModelFileOverrides,
        )
        val qnnCacheDir = config.gpuCacheDir?.let { File(it, "irodori_qnn_cache_${config.irodoriVariantId}") }

        sessionGeneration.incrementAndGet()
        runCatching { backgroundScope?.cancel() }
        backgroundScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

        backend.loadWithConfig(
            files = files,
            config = config,
            qnnCacheDir = qnnCacheDir,
        )
        tokenizer = files.tokenizerFile?.takeIf { it.isFile }?.let { tokFile ->
            val base = HuggingFaceUnigramTokenizer.fromFile(tokFile)
            val splits = IrodoriV5TokenSplits.currentSplits()
            if (splits.isNotEmpty() && files.manifest.modelVersion.contains("v5", ignoreCase = true)) {
                base.withTokenSplits(splits)
            } else {
                base
            }
        }
        autoSessionSpeaker = null
        autoSessionSpeakerKey = null
        captionEncodingCache.clear()
        styleEncodingCache.clear()
        _lastStageProfile = null
        lastStageSummary = ""
        resolvedFiles = files
        runtimeConfig = config
        setActiveVoiceAndStyle(config.defaultVoiceId, config.defaultStyleInstruct)
        initialized = true
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) = withContext(Dispatchers.IO) {
        check(initialized) { "$ENGINE_ID must be initialized before loading a voice profile" }
        autoSessionSpeaker = null
        autoSessionSpeakerKey = null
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
        val cfg = runtimeConfig
        val pipelineStartNs = System.nanoTime()

        if (cancelFlag.get()) return@flow

        val effectiveVoiceId = request.voiceId.trim().takeIf {
            it.isNotEmpty() && it != "default" && it != VoiceProfileStore.DEFAULT_MOCK_VOICE_ID
        } ?: activeVoicePresetId
        val styleCaption = request.styleInstruct?.trim()?.takeIf { it.isNotEmpty() }
            ?: EngineVoiceCatalog.resolveIrodoriCaption(effectiveVoiceId, activeStyleCaption.orEmpty())
            ?: activeStyleCaption?.trim()?.takeIf { it.isNotEmpty() }
            ?: ""

        val speakerKey = "$effectiveVoiceId|$styleCaption"
        if (autoSessionSpeakerKey != speakerKey) {
            autoSessionSpeaker = null
            autoSessionSpeakerKey = speakerKey
        }

        val isV5EightModel = files.graphLayout == IrodoriGraphLayout.V5_EIGHT_MODEL
        val tokStartNs = System.nanoTime()
        val preparedText = prepareInputText(
            rawText = request.text,
            styleInstruct = if (isV5EightModel) null else styleCaption.ifEmpty { null },
            enableNormalization = cfg.enableJapaneseNormalization,
            supportsV5Tags = !isV5EightModel && manifest.modelVersion.contains("v5", ignoreCase = true),
        )

        val activeTokenizer = tokenizer
        val isV5Model = manifest.modelVersion.contains("v5", ignoreCase = true)
        val tokenIds = if (activeTokenizer != null) {
            activeTokenizer.encode(
                preparedText,
                addBos = manifest.textAddBos,
                applyTokenSplits = isV5Model,
            )
        } else {
            tokenizeFallbackUtf8(preparedText)
        }
        val attentionMask = LongArray(tokenIds.size) { 1L }
        val tokMs = (System.nanoTime() - tokStartNs) / 1_000_000L

        val textStartNs = System.nanoTime()
        val textEncoding = backend.encodeTextRich(tokenIds, attentionMask)
        val textMs = (System.nanoTime() - textStartNs) / 1_000_000L
        if (cancelFlag.get()) return@flow

        var capMs = 0L
        var capCached = false
        val captionEncoding = if (
            manifest.hasCaption &&
            styleCaption.isNotEmpty() &&
            (isV5EightModel || !manifest.modelVersion.contains("v5", ignoreCase = true))
        ) {
            val cached = if (cfg.irodoriCacheCaption) captionEncodingCache[styleCaption] else null
            if (cached != null) {
                capCached = true
                cached
            } else {
                val capStartNs = System.nanoTime()
                val capIds = if (activeTokenizer != null) {
                    activeTokenizer.encode(styleCaption, addBos = manifest.textAddBos)
                } else {
                    tokenizeFallbackUtf8(styleCaption)
                }
                val encoded = if (isV5EightModel) {
                    backend.encodeVoiceCaptionRich(capIds, LongArray(capIds.size) { 1L })
                } else {
                    backend.encodeTextRich(capIds, LongArray(capIds.size) { 1L })
                }
                capMs = (System.nanoTime() - capStartNs) / 1_000_000L
                if (cfg.irodoriCacheCaption) {
                    captionEncodingCache[styleCaption] = encoded
                }
                encoded
            }
        } else {
            null
        }
        val styleEncoding = if (isV5EightModel && files.styleFrontend != null && request.styleInstruct?.contains("style:", ignoreCase = true) == true) {
            val styText = request.styleInstruct.lineSequence()
                .firstOrNull { it.startsWith("style:", ignoreCase = true) }
                ?.substringAfter(':')?.trim().orEmpty()
            if (styText.isNotEmpty()) {
                val cached = if (cfg.irodoriCacheCaption) styleEncodingCache[styText] else null
                cached ?: run {
                    val styIds = if (activeTokenizer != null) {
                        activeTokenizer.encode(styText, addBos = manifest.textAddBos)
                    } else {
                        tokenizeFallbackUtf8(styText)
                    }
                    backend.encodeStyleInstructRich(styIds, LongArray(styIds.size) { 1L })?.also {
                        if (cfg.irodoriCacheCaption) styleEncodingCache[styText] = it
                    }
                }
            } else {
                null
            }
        } else {
            null
        }
        if (cancelFlag.get()) return@flow

        val activeSpeakerEncoding = if (cachedSpeakerLatent == null) autoSessionSpeaker else null
        val boundedMaxFrames = maxReasonableFramesForText(
            text = preparedText,
            latentFrameRateHz = manifest.latentFrameRateHz,
            requestedMaxFrames = request.maxFrames.coerceAtLeast(32),
        )

        val durStartNs = System.nanoTime()
        val frames = backend.predictLatentFramesRich(
            textEncoding = textEncoding,
            captionEncoding = captionEncoding,
            speakerLatent = cachedSpeakerLatent,
            maxFrames = boundedMaxFrames,
            speakerEncoding = activeSpeakerEncoding,
            styleEncoding = styleEncoding,
        )
        val durMs = (System.nanoTime() - durStartNs) / 1_000_000L

        val ctxStartNs = System.nanoTime()
        val contextKv = backend.buildContextKvRich(
            textEncoding = textEncoding,
            captionEncoding = captionEncoding,
            speakerLatent = cachedSpeakerLatent,
            speakerEncoding = activeSpeakerEncoding,
            styleEncoding = styleEncoding,
        )
        val ctxMs = (System.nanoTime() - ctxStartNs) / 1_000_000L
        if (cancelFlag.get()) return@flow

        val latentDim = manifest.latentDim
        val latentSize = frames * latentDim
        val voiceSeedOffset = if (
            effectiveVoiceId == EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID && styleCaption.isEmpty()
        ) {
            0L
        } else {
            (speakerKey.hashCode().toLong() and 0x7FFF_FFFFL) * 31L
        }
        val latents = sampleGaussian(latentSize, randomSeed + voiceSeedOffset + request.segIndex)

        val ditStartNs = System.nanoTime()
        val executedSteps: Int
        if (files.samplerType == IrodoriSamplerType.PDD) {
            // DeNA Parallel Decoding Distillation (PDD): cosine time grid + per-step multi-head velocity
            val steps = manifest.defaultSteps.coerceIn(1, 8)
            executedSteps = steps
            val times = pddTimeSchedule(steps)
            for (step in 0 until steps) {
                if (cancelFlag.get()) return@flow
                val tStart = times[step]
                val tEnd = times[step + 1]
                val deltaT = tEnd - tStart // negative (moving from t=1 noise -> t=0 data)
                val rawOut = backend.runDitStepRich(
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
            // Aratako official MeanFlow few-step Euler integration from Gaussian noise (t = 1 -> 0).
            // When UI defaults to a PDD 2-step preset while a MeanFlow 4-step checkpoint is loaded,
            // enforce manifest.defaultSteps so MeanFlow does not under-denoise and hallucinate.
            val configuredSteps = cfg.irodoriSteps.coerceIn(1, 40)
            val steps = if (
                cfg.irodoriVariantId.contains("pdd", ignoreCase = true) &&
                configuredSteps < manifest.defaultSteps
            ) {
                manifest.defaultSteps.coerceIn(1, 40)
            } else {
                configuredSteps
            }
            executedSteps = steps
            for (step in 0 until steps) {
                if (cancelFlag.get()) return@flow
                val tStart = 1.0f - (step.toFloat() / steps.toFloat())
                val tEnd = 1.0f - ((step + 1).toFloat() / steps.toFloat())
                val dt = tStart - tEnd
                val velocity = backend.runDitStepRich(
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
        val ditTotalMs = (System.nanoTime() - ditStartNs) / 1_000_000L
        if (cancelFlag.get()) return@flow

        val sampleRate = files.effectiveSampleRate
        val chunkSamples = max(1, (sampleRate * CHUNK_DURATION_MS) / 1000)
        val fadeSamples = max(1, (sampleRate * STREAM_CROSSFADE_MS) / 1000)
        var seqNo = 0
        var emittedTotalSamples = 0
        var decFirstWindowMs = 0L
        var decTotalMs = 0L
        var decWindows = 0

        val streamChunkFrames = cfg.irodoriStreamChunkFrames.coerceIn(10, 80)
        val streamOverlapFrames = cfg.irodoriStreamOverlapFrames.coerceIn(1, 12)
        val usingStreamingDecode = cfg.enableStreamingDecode && frames > streamChunkFrames
        if (usingStreamingDecode) {
            // Stream-decode latent windows with configurable overlap context and Hann crossfade
            // so decoder receptive fields stay coherent and window boundaries are click-free.
            val samplesPerFrame = (sampleRate / manifest.latentFrameRateHz).roundToInt().coerceAtLeast(1)
            var frameStart = 0
            var pendingTail: FloatArray? = null
            while (frameStart < frames && !cancelFlag.get()) {
                val frameEnd = min(frames, frameStart + streamChunkFrames)
                val ctxStart = max(0, frameStart - streamOverlapFrames)
                val ctxEnd = min(frames, frameEnd + streamOverlapFrames)
                val ctxFrames = ctxEnd - ctxStart
                val subLatents = sliceLatentFrames(latents, ctxStart, ctxEnd, latentDim)
                val winStartNs = System.nanoTime()
                val decoded = backend.decodeWaveform(subLatents, ctxFrames, latentDim)
                val winMs = (System.nanoTime() - winStartNs) / 1_000_000L
                if (decWindows == 0) decFirstWindowMs = winMs
                decTotalMs += winMs
                decWindows++
                if (decoded.isEmpty() || cancelFlag.get()) break

                val trimLeft = ((frameStart - ctxStart) * samplesPerFrame).coerceIn(0, decoded.size)
                val trimRight = ((ctxEnd - frameEnd) * samplesPerFrame).coerceIn(0, decoded.size - trimLeft)
                val validEnd = (decoded.size - trimRight).coerceAtLeast(trimLeft)
                val isFinalWindow = frameEnd >= frames

                // When blending with the held tail of the previous window, start fadeSamples earlier
                // in the decoded context so both halves represent the exact same time span.
                val prevTail = pendingTail
                val alignedLeft = if (prevTail != null && prevTail.isNotEmpty()) {
                    (trimLeft - prevTail.size).coerceAtLeast(0)
                } else {
                    trimLeft
                }
                var windowAudio = decoded.copyOfRange(alignedLeft, validEnd)
                if (isFinalWindow) {
                    windowAudio = trimTrailingSilence(windowAudio, sampleRate)
                }

                // Hann crossfade the boundary with the held tail of the previous window
                if (prevTail != null && prevTail.isNotEmpty() && windowAudio.isNotEmpty()) {
                    val blendLen = min(prevTail.size, windowAudio.size)
                    for (i in 0 until blendLen) {
                        val w = (0.5 * (1.0 - cos(PI * i.toDouble() / blendLen.toDouble()))).toFloat()
                        windowAudio[i] = prevTail[i] * (1.0f - w) + windowAudio[i] * w
                    }
                    pendingTail = null
                } else if (prevTail != null && prevTail.isNotEmpty()) {
                    windowAudio = prevTail
                    pendingTail = null
                }

                val emitLimit = if (!isFinalWindow && windowAudio.size > fadeSamples) {
                    pendingTail = windowAudio.copyOfRange(windowAudio.size - fadeSamples, windowAudio.size)
                    windowAudio.size - fadeSamples
                } else {
                    windowAudio.size
                }

                val winGain = computePeakGuardGain(windowAudio, 0, emitLimit)
                var offset = 0
                while (offset < emitLimit && !cancelFlag.get()) {
                    val end = min(emitLimit, offset + chunkSamples)
                    emit(
                        PcmAudioChunk(
                            seqNo = seqNo++,
                            sampleRate = sampleRate,
                            pcmBytes = floatToPcm16Le(windowAudio, offset, end, winGain),
                            isLast = isFinalWindow && end >= emitLimit,
                        ),
                    )
                    emittedTotalSamples += (end - offset)
                    offset = end
                }
                frameStart = frameEnd
            }
        } else {
            // Batch decode all latent frames in one shot
            val decStartNs = System.nanoTime()
            val rawWaveform = backend.decodeWaveform(latents, frames, latentDim)
            val decMs = (System.nanoTime() - decStartNs) / 1_000_000L
            decFirstWindowMs = decMs
            decTotalMs = decMs
            decWindows = 1
            if (rawWaveform.isEmpty() || cancelFlag.get()) return@flow

            val rms = computeRms(rawWaveform)
            check(rms >= DIGITAL_SILENCE_RMS_THRESHOLD) {
                "Irodori-TTS produced near-zero digital silence (rms=$rms, mode=${backend.activeMode})"
            }

            val waveform = trimTrailingSilence(rawWaveform, sampleRate)
            val fullGain = computePeakGuardGain(waveform, 0, waveform.size)
            var offset = 0
            while (offset < waveform.size && !cancelFlag.get()) {
                val end = min(waveform.size, offset + chunkSamples)
                emit(
                    PcmAudioChunk(
                        seqNo = seqNo++,
                        sampleRate = sampleRate,
                        pcmBytes = floatToPcm16Le(waveform, offset, end, fullGain),
                        isLast = end >= waveform.size,
                    ),
                )
                emittedTotalSamples += (end - offset)
                offset = end
            }
        }

        // Lock speaker identity across subsequent sentences/utterances using the first
        // generated clip's active speech latents via speaker_encoder.onnx (no WAV codec needed).
        var spkLockMs = 0L
        if (!cancelFlag.get() && cachedSpeakerLatent == null && autoSessionSpeaker == null && frames >= 4) {
            val samplesPerFrame = (sampleRate / manifest.latentFrameRateHz).roundToInt().coerceAtLeast(1)
            val activeFrames = if (emittedTotalSamples > 0) {
                (emittedTotalSamples / samplesPerFrame).coerceIn(4, frames)
            } else {
                frames
            }
            if (cfg.irodoriAsyncSpeakerLock) {
                val gen = sessionGeneration.get()
                val latentsSnapshot = latents.copyOf()
                val keySnapshot = speakerKey
                backgroundScope?.launch {
                    if (sessionGeneration.get() == gen && initialized && autoSessionSpeakerKey == keySnapshot && autoSessionSpeaker == null) {
                        val enc = runCatching {
                            backend.encodeSpeakerFromLatents(latentsSnapshot, activeFrames, latentDim)
                        }.getOrNull()
                        if (enc != null && sessionGeneration.get() == gen && autoSessionSpeakerKey == keySnapshot) {
                            autoSessionSpeaker = enc
                        }
                    }
                }
            } else {
                val spkStartNs = System.nanoTime()
                autoSessionSpeaker = backend.encodeSpeakerFromLatents(latents, activeFrames, latentDim)
                spkLockMs = (System.nanoTime() - spkStartNs) / 1_000_000L
            }
        }

        val totalPipelineMs = (System.nanoTime() - pipelineStartNs) / 1_000_000L
        val audioMs = if (sampleRate > 0) (emittedTotalSamples.toLong() * 1_000L) / sampleRate else 0L
        val profile = IrodoriStageProfile(
            uttId = request.uttId,
            segIndex = request.segIndex,
            textChars = preparedText.length,
            tokenCount = tokenIds.size,
            predictedFrames = frames,
            steps = executedSteps,
            streamingDecode = usingStreamingDecode,
            streamChunkFrames = streamChunkFrames,
            streamOverlapFrames = streamOverlapFrames,
            tokMs = tokMs,
            textMs = textMs,
            capMs = capMs,
            capCached = capCached,
            durMs = durMs,
            ctxMs = ctxMs,
            ditTotalMs = ditTotalMs,
            decFirstWindowMs = decFirstWindowMs,
            decTotalMs = decTotalMs,
            decWindows = decWindows,
            spkLockMs = spkLockMs,
            spkLockedUsed = activeSpeakerEncoding != null,
            totalPipelineMs = totalPipelineMs,
            audioMs = audioMs,
            sampleRate = sampleRate,
            decoderLabel = files.decoderLabel,
            submodelProviders = backend.submodelProviders,
        )
        _lastStageProfile = profile
        lastStageSummary =
            "Stage[S${request.segIndex} ${"%.2f".format(audioMs / 1000.0)}s,F=$frames,st=$executedSteps,${files.decoderLabel}]: " +
                "tok=${tokMs}ms text=${textMs}ms cap=${capMs}ms${if (capCached) "(hit)" else ""} " +
                "dur=${durMs}ms ctx=${ctxMs}ms dit=${ditTotalMs}ms " +
                "dec=${decTotalMs}ms(1st=${decFirstWindowMs}ms,w=$decWindows) spk=${spkLockMs}ms total=${totalPipelineMs}ms"
    }.flowOn(Dispatchers.Default)

    override suspend fun release() = withContext(Dispatchers.IO) {
        sessionGeneration.incrementAndGet()
        runCatching { backgroundScope?.cancel() }
        backgroundScope = null
        initialized = false
        cachedSpeakerLatent = null
        autoSessionSpeaker = null
        autoSessionSpeakerKey = null
        captionEncodingCache.clear()
        styleEncodingCache.clear()
        _lastStageProfile = null
        lastStageSummary = ""
        activeVoicePresetId = EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID
        activeStyleCaption = null
        cachedVoiceId = null
        resolvedFiles = null
        tokenizer = null
        backend.close()
    }

    companion object {
        const val ENGINE_ID = "irodori-tts-onnx"
        const val NATIVE_SAMPLE_RATE = 48_000
        private const val CHUNK_DURATION_MS = 80
        internal const val STREAM_DECODE_CHUNK_FRAMES = 25 // ~1.0s at 25 Hz latent rate
        private const val STREAM_DECODE_OVERLAP_FRAMES = 6 // 240ms DACVAE context overlap
        private const val STREAM_CROSSFADE_MS = 20 // 20ms Hann crossfade across windows
        private const val TRIM_TAIL_RMS_THRESHOLD = 0.008
        private const val TRIM_TAIL_KEEP_MS = 120
        private const val TRIM_TAIL_FADE_OUT_MS = 12
        private const val DIGITAL_SILENCE_RMS_THRESHOLD = 1e-4
        private val INLINE_TAG_REGEX = Regex("\\[[^\\]]*]")

        private val json = Json { ignoreUnknownKeys = true }

        /**
         * Guards against overlong `duration.onnx` predictions on short Japanese utterances
         * (e.g. 7 chars predicted as >4s, which causes hallucinated words in the extra tail).
         * Estimates an upper bound from effective mora units (Kanji counted as 2 units) at
         * a generous ~0.24s/unit plus 0.80s pause margin, clamped to `[32, requestedMaxFrames]`.
         */
        internal fun maxReasonableFramesForText(
            text: String,
            latentFrameRateHz: Float,
            requestedMaxFrames: Int,
        ): Int {
            val ceiling = requestedMaxFrames.coerceAtLeast(32)
            val stripped = text.replace(INLINE_TAG_REGEX, "")
            var charCount = 0
            var kanjiCount = 0
            for (ch in stripped) {
                if (ch.isWhitespace() || ch in "。、！？!?,.;:・…—―「」『』()（）\"'") continue
                charCount++
                val block = Character.UnicodeBlock.of(ch)
                if (block == Character.UnicodeBlock.CJK_UNIFIED_IDEOGRAPHS ||
                    block == Character.UnicodeBlock.CJK_UNIFIED_IDEOGRAPHS_EXTENSION_A ||
                    block == Character.UnicodeBlock.CJK_COMPATIBILITY_IDEOGRAPHS
                ) {
                    kanjiCount++
                }
            }
            val effectiveUnits = (charCount + kanjiCount).coerceAtLeast(1)
            val maxSeconds = effectiveUnits * 0.24f + 0.80f
            val rate = latentFrameRateHz.coerceAtLeast(1.0f)
            return (maxSeconds * rate).roundToInt().coerceIn(32, ceiling)
        }

        internal fun trimTrailingSilence(waveform: FloatArray, sampleRate: Int): FloatArray {
            if (waveform.isEmpty() || sampleRate <= 0) return waveform
            val winSamples = max(1, (sampleRate * 20) / 1000) // 20ms analysis frames
            if (waveform.size <= winSamples * 2) return waveform

            var lastActiveEnd = 0
            var pos = 0
            while (pos < waveform.size) {
                val end = min(waveform.size, pos + winSamples)
                var sumSq = 0.0
                for (i in pos until end) {
                    val v = waveform[i].toDouble()
                    sumSq += v * v
                }
                val rms = sqrt(sumSq / (end - pos))
                if (rms >= TRIM_TAIL_RMS_THRESHOLD) {
                    lastActiveEnd = end
                }
                pos = end
            }
            if (lastActiveEnd <= 0) return waveform

            val keepSamples = (sampleRate * TRIM_TAIL_KEEP_MS) / 1000
            val newLen = min(waveform.size, lastActiveEnd + keepSamples)
            if (newLen >= waveform.size) return waveform

            val trimmed = waveform.copyOfRange(0, newLen)
            val fadeLen = min(trimmed.size, (sampleRate * TRIM_TAIL_FADE_OUT_MS) / 1000)
            for (i in 0 until fadeLen) {
                val idx = trimmed.size - fadeLen + i
                val gain = (0.5 * (1.0 + cos(PI * i.toDouble() / fadeLen.toDouble()))).toFloat()
                trimmed[idx] *= gain
            }
            return trimmed
        }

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
            decoderOverride: String = "",
            modelFileOverrides: Map<String, String> = emptyMap(),
        ): ResolvedIrodoriModelFiles {
            val variantDir = variantId?.let { File(modelDir, it) }?.takeIf { it.isDirectory }
            val activeDir = variantDir ?: modelDir

            val manifestFile = File(activeDir, "irodori_manifest.json")
            val configJsonFile = File(activeDir, "config.json").takeIf { it.isFile }
                ?: File(modelDir, "config.json").takeIf { it.isFile }
            val manifest = when {
                manifestFile.isFile ->
                    json.decodeFromString(IrodoriModelPackManifest.serializer(), manifestFile.readText())
                configJsonFile != null -> {
                    val cfg = json.decodeFromString(IrodoriExportConfigJson.serializer(), configJsonFile.readText())
                    val flowParam = (cfg.export.flowParameterization ?: cfg.model.flowParameterization).lowercase()
                    val sr = cfg.export.sampleRate.coerceAtLeast(8_000)
                    val hop = cfg.export.hopLength.coerceAtLeast(1)
                    IrodoriModelPackManifest(
                        modelVersion = if (flowParam == "meanflow") "v4.1-mf" else IrodoriModelVariant.fromId(variantId).id,
                        samplerType = if (flowParam == "pdd") "pdd" else "meanflow",
                        sampleRate = sr,
                        latentDim = cfg.export.latentDim ?: cfg.model.latentDim,
                        latentFrameRateHz = sr.toFloat() / hop.toFloat(),
                        defaultSteps = cfg.export.defaultNumSteps.coerceIn(1, 40),
                        textAddBos = cfg.model.textAddBos,
                        textDim = cfg.model.textDim,
                        speakerDim = cfg.model.speakerDim,
                        captionDim = cfg.model.captionDim,
                        numLayers = cfg.export.numLayers ?: cfg.model.numLayers,
                        hasCaption = cfg.export.hasCaption ?: cfg.model.useCaptionCondition,
                    )
                }
                else -> {
                    val variant = IrodoriModelVariant.fromId(variantId)
                    IrodoriModelPackManifest(
                        modelVersion = variant.id,
                        samplerType = if (variant.defaultSampler == IrodoriSamplerType.PDD) "pdd" else "meanflow",
                        defaultSteps = variant.defaultSteps,
                    )
                }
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

            val isV5EightModel = optionalModel("text_frontend.int8.onnx") != null ||
                optionalModel("dit.int8_dyn.onnx") != null

            val effectiveManifest = if (isV5EightModel && !manifestFile.isFile) {
                manifest.copy(
                    modelVersion = if (manifest.samplerType.equals("pdd", ignoreCase = true)) "v5-pdd-2step" else "v5-small-mf",
                    hasCaption = true,
                    textEncoderFile = "text_frontend.int8.onnx",
                    styleFrontendFile = "style_frontend.int8.onnx",
                    voiceFrontendFile = "voice_frontend.int8.onnx",
                    prefixEncoderFile = "prefix_encoder.int8.onnx",
                    durationFile = "duration.int8.onnx",
                    ditStepFile = "dit.int8_dyn.onnx",
                    speakerEncoderFile = "speaker_encoder.int8.onnx",
                    decoderFile = "dacvae_decoder.fp32_dyn.onnx",
                )
            } else {
                manifest
            }

            val textEncoder = modelFileOverrides["text"]?.let { optionalModel(it) }
                ?: if (isV5EightModel) {
                    requireModel(effectiveManifest.textEncoderFile, "text_frontend.onnx")
                } else {
                    requireModel(effectiveManifest.textEncoderFile, "text_encoder.onnx")
                }
            val styleFrontend = if (isV5EightModel) {
                modelFileOverrides["style"]?.let { optionalModel(it) } ?: optionalModel(effectiveManifest.styleFrontendFile)
            } else {
                null
            }
            val voiceFrontend = if (isV5EightModel) {
                modelFileOverrides["voice"]?.let { optionalModel(it) } ?: optionalModel(effectiveManifest.voiceFrontendFile)
            } else {
                null
            }
            val prefixEncoder = if (isV5EightModel) {
                modelFileOverrides["prefix"]?.let { optionalModel(it) } ?: optionalModel(effectiveManifest.prefixEncoderFile)
            } else {
                null
            }
            val duration = modelFileOverrides["dur"]?.let { optionalModel(it) }
                ?: requireModel(effectiveManifest.durationFile, "duration.onnx")
            val contextKv = if (isV5EightModel) {
                modelFileOverrides["ctx"]?.let { optionalModel(it) } ?: optionalModel(effectiveManifest.contextKvFile)
            } else {
                modelFileOverrides["ctx"]?.let { optionalModel(it) } ?: requireModel(effectiveManifest.contextKvFile)
            }
            val ditOverride = modelFileOverrides["dit"]?.let { optionalModel(it) }
            val ditQdq = if (ditOverride == null && preferredBackend == EngineBackend.QNN_HTP) {
                optionalModel(effectiveManifest.ditQdqFile)
            } else {
                null
            }
            val ditStep = ditOverride ?: ditQdq ?: if (isV5EightModel) {
                requireModel(effectiveManifest.ditStepFile, "dit.onnx")
            } else {
                requireModel(effectiveManifest.ditStepFile, "dit_step.onnx")
            }
            val speakerEncoder = modelFileOverrides["spk"]?.let { optionalModel(it) }
                ?: optionalModel(effectiveManifest.speakerEncoderFile)

            // Resolve decoder honoring explicit override first, then fast/distilled decoder if enabled
            val decOverrideClean = (modelFileOverrides["dec"] ?: decoderOverride).trim()
            val (decoder, effectiveSr, decoderLabel, usingLight) = when {
                decOverrideClean.equals("dacvae", ignoreCase = true) ->
                    Quad(requireModel(effectiveManifest.decoderFile, "dacvae_decode.onnx"), effectiveManifest.sampleRate, "dacvae", false)
                decOverrideClean.equals("fast_24k", ignoreCase = true) ->
                    Quad(requireModel(effectiveManifest.fastDecoderFile ?: "fast_decoder_24k.onnx"), effectiveManifest.fastDecoderSampleRate, "fast-24k", true)
                decOverrideClean.equals("qnn_fp16_f64", ignoreCase = true) ->
                    Quad(requireModel(effectiveManifest.qnnFp16DecoderFile ?: "dacvae_decode_qnn_fp16_f64.onnx"), effectiveManifest.sampleRate, "dacvae-qnn-fp16", false)
                decOverrideClean.equals("dacvae_int8", ignoreCase = true) ->
                    Quad(requireModel("dacvae_decode_int8.onnx"), effectiveManifest.sampleRate, "dacvae-int8", false)
                decOverrideClean.equals("distilled", ignoreCase = true) ->
                    Quad(requireModel(effectiveManifest.distilledDecoderFile ?: "distilled_decoder.onnx"), effectiveManifest.distilledDecoderSampleRate, "dena-distilled", true)
                decOverrideClean.isNotEmpty() -> {
                    val customFile = requireModel(decOverrideClean)
                    val sr = if (customFile.name.contains("24k", ignoreCase = true)) 24_000 else effectiveManifest.sampleRate
                    Quad(customFile, sr, customFile.nameWithoutExtension, sr < effectiveManifest.sampleRate)
                }
                else -> {
                    val distilledDec = if (preferDistilledDecoder) optionalModel(effectiveManifest.distilledDecoderFile) else null
                    val fastDec = if (preferDistilledDecoder) optionalModel(effectiveManifest.fastDecoderFile) else null
                    val vocosDec = if (preferDistilledDecoder) optionalModel(effectiveManifest.lightDecoderFile) else null
                    when {
                        distilledDec != null -> Quad(distilledDec, effectiveManifest.distilledDecoderSampleRate, "dena-distilled", true)
                        fastDec != null -> Quad(fastDec, effectiveManifest.fastDecoderSampleRate, "fast-24k", true)
                        vocosDec != null -> Quad(vocosDec, effectiveManifest.sampleRate, "vocos-light", true)
                        else -> Quad(requireModel(effectiveManifest.decoderFile, "dacvae_decode.onnx"), effectiveManifest.sampleRate, "dacvae", false)
                    }
                }
            }

            val samplerType = if (effectiveManifest.samplerType.equals("pdd", ignoreCase = true)) {
                IrodoriSamplerType.PDD
            } else {
                IrodoriSamplerType.MEANFLOW
            }
            val tokenizerFile = optionalModel(effectiveManifest.tokenizerFile) ?: optionalModel("tokenizer.json")

            return ResolvedIrodoriModelFiles(
                manifest = effectiveManifest,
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
                tokenizerFile = tokenizerFile,
                graphLayout = if (isV5EightModel) IrodoriGraphLayout.V5_EIGHT_MODEL else IrodoriGraphLayout.V4_SIX_MODEL,
                styleFrontend = styleFrontend,
                voiceFrontend = voiceFrontend,
                prefixEncoder = prefixEncoder,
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

        /**
         * Aratako/Irodori-TTS #92: scale full-scale overshoots uniformly by peak instead of
         * hard-clipping samples so generated PCM avoids clipping distortion and volume steps.
         */
        internal fun computePeakGuardGain(samples: FloatArray, start: Int = 0, end: Int = samples.size): Float {
            var peak = 0.0f
            for (i in start until end) {
                val a = kotlin.math.abs(samples[i])
                if (a.isFinite() && a > peak) peak = a
            }
            return if (peak > 1.0f) 1.0f / peak else 1.0f
        }

        internal fun floatToPcm16Le(
            samples: FloatArray,
            start: Int,
            end: Int,
            gain: Float = computePeakGuardGain(samples, start, end),
        ): ByteArray {
            val count = end - start
            val out = ByteArray(count * 2)
            val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
            for (i in start until end) {
                val raw = samples[i]
                val scaled = if (raw.isFinite()) (raw * gain).coerceIn(-1.0f, 1.0f) else 0.0f
                bb.putShort((scaled * 32767.0f).roundToInt().toShort())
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
