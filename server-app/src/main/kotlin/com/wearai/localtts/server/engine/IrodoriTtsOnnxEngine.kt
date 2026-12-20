package com.wearai.localtts.server.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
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
    val contextKv: File,
    val ditStep: File,
    val speakerEncoder: File?,
    val decoder: File,
    val usingLightDecoder: Boolean,
    val tokenizerFile: File? = null,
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
    ): Int = predictLatentFrames(textEncoding.textState, textEncoding.tokenCount, maxFrames)

    fun buildContextKvRich(
        textEncoding: IrodoriTextEncoding,
        captionEncoding: IrodoriTextEncoding?,
        speakerLatent: FloatArray?,
        speakerEncoding: IrodoriSpeakerEncoding? = null,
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
    private var env: OrtEnvironment? = null
    private var loadedManifest: IrodoriModelPackManifest = IrodoriModelPackManifest()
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
        loadedManifest = files.manifest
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

    override fun encodeSpeakerFromLatents(
        latents: FloatArray,
        frames: Int,
        latentDim: Int,
    ): IrodoriSpeakerEncoding? {
        val ortEnv = env ?: return null
        val session = speakerEncoderSession ?: return null
        val inputNames = session.inputNames.toList()
        if (inputNames.none { it.contains("latent", ignoreCase = true) }) {
            return null
        }
        // Align to speaker_patch_size=4 and cap at export ref_len=100 frames (~4.0s)
        val usableFrames = ((frames.coerceAtMost(100)) / 4) * 4
        if (usableFrames < 4) return null

        val refData = if (usableFrames * latentDim <= latents.size) {
            latents.copyOfRange(0, usableFrames * latentDim)
        } else {
            return null
        }
        val refMask = FloatArray(usableFrames) { 1.0f }
        val created = ArrayList<OnnxTensor>(2)
        return try {
            val feed = LinkedHashMap<String, OnnxTensor>()
            val refName = inputNames.first { it.contains("latent", ignoreCase = true) }
            val refTensor = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(refData),
                longArrayOf(1L, usableFrames.toLong(), latentDim.toLong()),
            )
            created.add(refTensor)
            feed[refName] = refTensor

            val maskName = inputNames.firstOrNull { it != refName }
            if (maskName != null) {
                val maskTensor = OnnxTensor.createTensor(
                    ortEnv,
                    FloatBuffer.wrap(refMask),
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
        } catch (_: Throwable) {
            null
        } finally {
            created.forEach { runCatching { it.close() } }
        }
    }

    override fun encodeText(tokenIds: LongArray, attentionMask: LongArray): FloatArray =
        encodeTextRich(tokenIds, attentionMask).textState

    override fun encodeTextRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(textEncoderSession)
        val inputInfos = session.inputInfo
        val names = session.inputNames.toList()
        val maskFloats = FloatArray(tokenIds.size) { i ->
            if (attentionMask.getOrElse(i) { 1L } != 0L) 1.0f else 0.0f
        }
        val created = ArrayList<OnnxTensor>(2)
        return try {
            val idName = names.firstOrNull { it.contains("id", ignoreCase = true) } ?: names.getOrElse(0) { "input_ids" }
            val idTensor = OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(tokenIds), longArrayOf(1L, tokenIds.size.toLong()))
            created.add(idTensor)

            val feed = LinkedHashMap<String, OnnxTensor>()
            feed[idName] = idTensor

            val maskName = names.firstOrNull { it != idName }
            if (maskName != null) {
                val maskInfo = inputInfos[maskName]?.info as? TensorInfo
                val maskTensor = when (maskInfo?.type) {
                    ai.onnxruntime.OnnxJavaType.FLOAT ->
                        OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(maskFloats), longArrayOf(1L, maskFloats.size.toLong()))
                    else ->
                        OnnxTensor.createTensor(ortEnv, LongBuffer.wrap(attentionMask), longArrayOf(1L, attentionMask.size.toLong()))
                }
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
                    (textData.size / tokenIds.size.coerceAtLeast(1)).coerceAtLeast(1)
                }
                val captionData = if (result.size() > 1) extractTensorFloats(result[1]) else null
                IrodoriTextEncoding(
                    textState = textData,
                    captionState = captionData,
                    tokenCount = tokenIds.size,
                    hiddenDim = hiddenDim,
                    mask = maskFloats,
                )
            }
        } catch (t: Throwable) {
            throw IllegalStateException("encodeText failed: ${t.message} | ${describeSession("text", session)}", t)
        } finally {
            created.forEach { runCatching { it.close() } }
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
    ): Int {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(durationSession)
        val inputNames = session.inputNames.toSet()
        val outputName = session.outputNames.firstOrNull().orEmpty()
        val created = ArrayList<OnnxTensor>(8)
        return try {
            val feed = LinkedHashMap<String, OnnxTensor>()
            fun addFloat(name: String, data: FloatArray, shape: LongArray) {
                if (name in inputNames) {
                    val t = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(data), shape)
                    created.add(t)
                    feed[name] = t
                }
            }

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
    ): IrodoriRichContextKv {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(contextKvSession)
        val inputNames = session.inputNames.toList()
        val created = ArrayList<OnnxTensor>(4)
        return try {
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
                    val t = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(data), shape)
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
                        val t = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(spkData), longArrayOf(1L, spkData.size.toLong()))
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
        val session = checkNotNull(ditSession)
        val inputInfos = session.inputInfo
        val names = session.inputNames.toList()
        val created = ArrayList<OnnxTensor>(names.size)
        return try {
            val feed = LinkedHashMap<String, OnnxTensor>(names.size)
            fun putFloat(name: String, data: FloatArray, shape: LongArray) {
                val t = OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(data), shape)
                created.add(t)
                feed[name] = t
            }

            val deltaT = (tStart - tEnd).coerceAtLeast(0.0f)
            for (name in names) {
                val kvEntry = contextKv.tensors[name]
                when {
                    kvEntry != null -> putFloat(name, kvEntry.data, kvEntry.shape)
                    name == "x_t" || name == "x" || name == "latents" ->
                        putFloat(name, latents, longArrayOf(1L, frames.toLong(), latentDim.toLong()))
                    name == "t" || name == "timestep" ->
                        putFloat(name, floatArrayOf(tStart), longArrayOf(1L))
                    name == "delta_t" || name == "dt" ->
                        putFloat(name, floatArrayOf(deltaT), longArrayOf(1L))
                    name == "r" || name == "t_end" ->
                        putFloat(name, floatArrayOf(tEnd), longArrayOf(1L))
                    name == "text_mask" ->
                        putFloat(name, contextKv.textMask, longArrayOf(1L, contextKv.textMask.size.toLong()))
                    name == "speaker_mask" ->
                        putFloat(name, contextKv.speakerMask, longArrayOf(1L, contextKv.speakerMask.size.toLong()))
                    name == "caption_mask" ->
                        putFloat(name, contextKv.captionMask, longArrayOf(1L, contextKv.captionMask.size.toLong()))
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

    override fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int): FloatArray {
        val ortEnv = checkNotNull(env)
        val session = checkNotNull(decoderSession)
        val inputName = session.inputNames.first()
        val inputShape = (session.inputInfo[inputName]?.info as? TensorInfo)?.shape
        // Check if ONNX expects [B, T, D] (e.g. [-1, -1, 32]) or [B, D, T] (e.g. [-1, 32, -1])
        val channelsFirst = inputShape != null && inputShape.size == 3 &&
            inputShape[1] == latentDim.toLong() && inputShape[2] != latentDim.toLong()
        val tensorData = if (channelsFirst) {
            FloatArray(frames * latentDim).also { dst ->
                for (f in 0 until frames) {
                    for (d in 0 until latentDim) {
                        dst[d * frames + f] = latents[f * latentDim + d]
                    }
                }
            }
        } else {
            latents
        }
        val tensorShape = if (channelsFirst) {
            longArrayOf(1L, latentDim.toLong(), frames.toLong())
        } else {
            longArrayOf(1L, frames.toLong(), latentDim.toLong())
        }
        return try {
            OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(tensorData),
                tensorShape,
            ).use { tensor ->
                session.run(mapOf(inputName to tensor)).use { result ->
                    extractTensorFloats(result[0])
                }
            }
        } catch (t: Throwable) {
            throw IllegalStateException("decodeWaveform failed: ${t.message} | ${describeSession("dec", session)}", t)
        }
    }

    private fun extractTensorFloats(onnxValue: ai.onnxruntime.OnnxValue): FloatArray {
        val tensor = onnxValue as? OnnxTensor
        if (tensor != null) {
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

    val activeExecutionMode: IrodoriExecutionMode
        get() = backend.activeMode

    val runtimeDiagnostics: String
        get() = backend.diagnostics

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
        )
        val qnnCacheDir = config.gpuCacheDir?.let { File(it, "irodori_qnn_cache_${config.irodoriVariantId}") }

        backend.load(
            files = files,
            requestedBackend = config.preferredBackend,
            cpuThreads = config.cpuThreads,
            qnnCacheDir = qnnCacheDir,
        )
        tokenizer = files.tokenizerFile?.takeIf { it.isFile }?.let { tokFile ->
            HuggingFaceUnigramTokenizer.fromFile(tokFile)
        }
        autoSessionSpeaker = null
        autoSessionSpeakerKey = null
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

        val preparedText = prepareInputText(
            rawText = request.text,
            styleInstruct = styleCaption.ifEmpty { null },
            enableNormalization = runtimeConfig.enableJapaneseNormalization,
            supportsV5Tags = manifest.modelVersion.contains("v5", ignoreCase = true),
        )

        val activeTokenizer = tokenizer
        val tokenIds = if (activeTokenizer != null) {
            activeTokenizer.encode(preparedText, addBos = manifest.textAddBos)
        } else {
            tokenizeFallbackUtf8(preparedText)
        }
        val attentionMask = LongArray(tokenIds.size) { 1L }
        val textEncoding = backend.encodeTextRich(tokenIds, attentionMask)
        if (cancelFlag.get()) return@flow

        val captionEncoding = if (
            manifest.hasCaption &&
            styleCaption.isNotEmpty() &&
            !manifest.modelVersion.contains("v5", ignoreCase = true)
        ) {
            val capIds = if (activeTokenizer != null) {
                activeTokenizer.encode(styleCaption, addBos = manifest.textAddBos)
            } else {
                tokenizeFallbackUtf8(styleCaption)
            }
            backend.encodeTextRich(capIds, LongArray(capIds.size) { 1L })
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
        val frames = backend.predictLatentFramesRich(
            textEncoding = textEncoding,
            captionEncoding = captionEncoding,
            speakerLatent = cachedSpeakerLatent,
            maxFrames = boundedMaxFrames,
            speakerEncoding = activeSpeakerEncoding,
        )
        val contextKv = backend.buildContextKvRich(
            textEncoding = textEncoding,
            captionEncoding = captionEncoding,
            speakerLatent = cachedSpeakerLatent,
            speakerEncoding = activeSpeakerEncoding,
        )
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

        if (files.samplerType == IrodoriSamplerType.PDD) {
            // DeNA Parallel Decoding Distillation (PDD): cosine time grid + per-step multi-head velocity
            val steps = manifest.defaultSteps.coerceIn(1, 8)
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
            val configuredSteps = runtimeConfig.irodoriSteps.coerceIn(1, 40)
            val steps = if (
                runtimeConfig.irodoriVariantId.contains("pdd", ignoreCase = true) &&
                configuredSteps < manifest.defaultSteps
            ) {
                manifest.defaultSteps.coerceIn(1, 40)
            } else {
                configuredSteps
            }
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
        if (cancelFlag.get()) return@flow

        val sampleRate = files.effectiveSampleRate
        val chunkSamples = max(1, (sampleRate * CHUNK_DURATION_MS) / 1000)
        val fadeSamples = max(1, (sampleRate * STREAM_CROSSFADE_MS) / 1000)
        var seqNo = 0
        var emittedTotalSamples = 0

        val streamChunkFrames = runtimeConfig.irodoriStreamChunkFrames.coerceIn(10, 80)
        if (runtimeConfig.enableStreamingDecode && frames > streamChunkFrames) {
            // Stream-decode latent windows with wider overlap context and Hann crossfade
            // so DACVAE receptive fields stay coherent and 1s window boundaries are click-free.
            val samplesPerFrame = (sampleRate / manifest.latentFrameRateHz).roundToInt().coerceAtLeast(1)
            var frameStart = 0
            var pendingTail: FloatArray? = null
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

                var offset = 0
                while (offset < emitLimit && !cancelFlag.get()) {
                    val end = min(emitLimit, offset + chunkSamples)
                    emit(
                        PcmAudioChunk(
                            seqNo = seqNo++,
                            sampleRate = sampleRate,
                            pcmBytes = floatToPcm16Le(windowAudio, offset, end),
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
            val rawWaveform = backend.decodeWaveform(latents, frames, latentDim)
            if (rawWaveform.isEmpty() || cancelFlag.get()) return@flow

            val rms = computeRms(rawWaveform)
            check(rms >= DIGITAL_SILENCE_RMS_THRESHOLD) {
                "Irodori-TTS produced near-zero digital silence (rms=$rms, mode=${backend.activeMode})"
            }

            val waveform = trimTrailingSilence(rawWaveform, sampleRate)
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
                emittedTotalSamples += (end - offset)
                offset = end
            }
        }

        // Lock speaker identity across subsequent sentences/utterances using the first
        // generated clip's active speech latents via speaker_encoder.onnx (no WAV codec needed).
        if (!cancelFlag.get() && cachedSpeakerLatent == null && autoSessionSpeaker == null && frames >= 4) {
            val samplesPerFrame = (sampleRate / manifest.latentFrameRateHz).roundToInt().coerceAtLeast(1)
            val activeFrames = if (emittedTotalSamples > 0) {
                (emittedTotalSamples / samplesPerFrame).coerceIn(4, frames)
            } else {
                frames
            }
            autoSessionSpeaker = backend.encodeSpeakerFromLatents(latents, activeFrames, latentDim)
        }
    }.flowOn(Dispatchers.Default)

    override suspend fun release() = withContext(Dispatchers.IO) {
        initialized = false
        cachedSpeakerLatent = null
        autoSessionSpeaker = null
        autoSessionSpeakerKey = null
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
            val tokenizerFile = optionalModel(manifest.tokenizerFile) ?: optionalModel("tokenizer.json")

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
                tokenizerFile = tokenizerFile,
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
