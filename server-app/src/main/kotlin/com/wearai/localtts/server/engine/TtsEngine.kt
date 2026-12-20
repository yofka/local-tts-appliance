package com.wearai.localtts.server.engine

import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.protocol.VoiceInfo
import kotlinx.coroutines.flow.Flow
import kotlinx.serialization.Serializable
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

@Serializable
enum class EngineBackend {
    OPENCL,
    CPU,
    QNN_HTP,
}

@Serializable
enum class SeedVcCfgMode(val batchSize: Int, val label: String, val tag: String) {
    FAST_NO_CFG(1, "最速 (CFGなし・1x)", "cfg1"),
    BALANCED_SINGLE(2, "バランス (単条件CFG・2x)", "cfg2"),
    HIGH_QUALITY_DUAL(3, "高音質 (2条件CFG・3x)", "cfg3"),
}

@Serializable
data class SamplingConfig(
    val temperature: Float = 0.9f,
    val topK: Int = 50,
    val topP: Float = 1.0f,
    val repetitionPenalty: Float = 1.05f,
)

data class EngineRuntimeConfig(
    val preferredBackend: EngineBackend = EngineBackend.QNN_HTP,
    val cpuThreads: Int = 4,
    val gpuCacheDir: File? = null,
    val useMmap: Boolean = true,
    val sampling: SamplingConfig = SamplingConfig(),
    val enableJapaneseNormalization: Boolean = true,
    // Irodori-TTS specific
    val irodoriSteps: Int = 2,
    val irodoriVariantId: String = "v5-pdd-2step",
    val preferDistilledDecoder: Boolean = true,
    val enableStreamingDecode: Boolean = true,
    val irodoriStreamChunkFrames: Int = 25,
    val irodoriCfgScale: Float = 2.0f,
    // Google TTS + Seed-VC specific
    val enableVcFilter: Boolean = true,
    val vcPreserveF0: Boolean = false,
    val vcSteps: Int = 6,
    val vcCfgMode: SeedVcCfgMode = SeedVcCfgMode.BALANCED_SINGLE,
    val vcMaxPromptSec: Float = 2.0f,
    val vcPreferFp16Vocoder: Boolean = true,
    val vcSpeechRate: Float = 1.0f,
    val vcPitch: Float = 1.0f,
    // Gradium Phonon specific
    val phononLanguage: String = "ja",
    val phononTemperature: Float = 0.7f,
    val phononSpeed: Float = 1.0f,
    // Voice / speaker selection (applied live without restart when supported)
    val defaultVoiceId: String = "",
    val defaultStyleInstruct: String = "",
    val vcReferenceVoiceId: String = "",
)

/**
 * Serializable snapshot of all user-configurable engine & model-specific parameters
 * passed between UI, [com.wearai.localtts.server.service.TtsForegroundService], and engines.
 */
@Serializable
data class EngineLaunchParams(
    val engineId: String = "mock-pcm",
    val backend: EngineBackend = EngineBackend.QNN_HTP,
    val cpuThreads: Int = 4,
    val useMmap: Boolean = true,
    val enableJapaneseNormalization: Boolean = true,
    // Irodori-TTS (v4.1-Small-MF 4-step + batch DACVAE decode for highest clarity and ~0.78 RTF)
    val irodoriVariantId: String = "v4.1-mf",
    val irodoriSteps: Int = 4,
    val preferDistilledDecoder: Boolean = true,
    val streamingDecodeEnabled: Boolean = false,
    val irodoriStreamChunkFrames: Int = 25,
    val irodoriCfgScale: Float = 2.0f,
    // Google TTS + Seed-VC
    val vcFilterEnabled: Boolean = true,
    val vcPreserveF0: Boolean = false,
    val vcSteps: Int = 6,
    val vcCfgMode: SeedVcCfgMode = SeedVcCfgMode.BALANCED_SINGLE,
    val vcMaxPromptSec: Float = 2.0f,
    val vcPreferFp16Vocoder: Boolean = true,
    val vcSpeechRate: Float = 1.0f,
    val vcPitch: Float = 1.0f,
    // Phonon TTS
    val phononLanguage: String = "ja",
    val phononTemperature: Float = 0.7f,
    val phononSpeed: Float = 1.0f,
    // Qwen3 / Autoregressive LLM-TTS sampling
    val sampling: SamplingConfig = SamplingConfig(),
    // Initial voice / speaker selection
    val selectedVoiceId: String = "",
    val customVoicePrompt: String = "",
    val vcReferenceVoiceId: String = "",
) {
    /**
     * Returns a copy stripping live-switchable voice fields so changing a voice does not
     * force a full neural model reload / server restart.
     */
    fun withoutVoiceSelection(): EngineLaunchParams = copy(
        selectedVoiceId = "",
        customVoicePrompt = "",
        vcReferenceVoiceId = "",
    )

    fun toRuntimeConfig(gpuCacheDir: File? = null): EngineRuntimeConfig = EngineRuntimeConfig(
        preferredBackend = backend,
        cpuThreads = cpuThreads.coerceIn(1, 12),
        gpuCacheDir = gpuCacheDir,
        useMmap = useMmap,
        sampling = sampling,
        enableJapaneseNormalization = enableJapaneseNormalization,
        irodoriSteps = irodoriSteps.coerceIn(1, 40),
        irodoriVariantId = irodoriVariantId,
        preferDistilledDecoder = preferDistilledDecoder,
        enableStreamingDecode = streamingDecodeEnabled,
        irodoriStreamChunkFrames = irodoriStreamChunkFrames.coerceIn(10, 80),
        irodoriCfgScale = irodoriCfgScale.coerceIn(1.0f, 5.0f),
        enableVcFilter = vcFilterEnabled,
        vcPreserveF0 = vcPreserveF0,
        vcSteps = vcSteps.coerceIn(2, 30),
        vcCfgMode = vcCfgMode,
        vcMaxPromptSec = vcMaxPromptSec.coerceIn(1.0f, 10.0f),
        vcPreferFp16Vocoder = vcPreferFp16Vocoder,
        vcSpeechRate = vcSpeechRate.coerceIn(0.5f, 1.8f),
        vcPitch = vcPitch.coerceIn(0.6f, 1.5f),
        phononLanguage = phononLanguage,
        phononTemperature = phononTemperature.coerceIn(0.1f, 1.5f),
        phononSpeed = phononSpeed.coerceIn(0.5f, 1.8f),
        defaultVoiceId = selectedVoiceId,
        defaultStyleInstruct = customVoicePrompt,
        vcReferenceVoiceId = vcReferenceVoiceId,
    )

    /**
     * Concise parameter tag attached to history & timeline runs so different parameter
     * presets of the same engine can be compared side-by-side.
     */
    fun compactTag(): String = buildString {
        append(backend.name)
        when (engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID -> {
                append("/").append(irodoriVariantId)
                append("/s").append(irodoriSteps)
                append("/cfg").append("%.1f".format(irodoriCfgScale))
                if (preferDistilledDecoder) append("/24k") else append("/48k")
                if (streamingDecodeEnabled) append("/win").append(irodoriStreamChunkFrames)
            }
            GoogleTtsSeedVcEngine.ENGINE_ID -> {
                if (vcFilterEnabled) {
                    append("/VC/s").append(vcSteps)
                    append("/").append(vcCfgMode.tag)
                    append(if (vcPreferFp16Vocoder) "/vFP16" else "/vINT8")
                    append(if (vcPreserveF0) "/F0on" else "/F0off")
                    if (cpuThreads != 4) append("/T").append(cpuThreads)
                } else {
                    append("/RAW")
                }
                if (kotlin.math.abs(vcSpeechRate - 1.0f) >= 0.05f) {
                    append("/r").append("%.1fx".format(vcSpeechRate))
                }
            }
            PhononTtsEngine.ENGINE_ID -> {
                append("/").append(phononLanguage)
                append("/T").append("%.1f".format(phononTemperature))
                if (kotlin.math.abs(phononSpeed - 1.0f) >= 0.05f) {
                    append("/").append("%.1fx".format(phononSpeed))
                }
            }
            "qwen3-tts-mnn", "zonos3-mini-ggml", "cosyvoice3-mnn" -> {
                append("/T").append("%.2f".format(sampling.temperature))
                append("/K").append(sampling.topK)
                append("/P").append("%.2f".format(sampling.topP))
            }
        }
    }
}

data class EngineCapabilities(
    val supportedLanguages: Set<String>,
    val nativeSampleRate: Int = TtsProtocolConstants.DEFAULT_SAMPLE_RATE,
    val supportsStyleInstruct: Boolean = false,
    val supportsStreaming: Boolean = true,
    val requiresReferenceAudio: Boolean = true,
)

data class VoiceProfile(
    val id: String,
    val displayName: String,
    val language: String,
    val referenceWavPath: File?,
    val referenceTranscript: String? = null,
    val cachedEmbeddingPath: File? = null,
) {
    fun toVoiceInfo(ready: Boolean = true): VoiceInfo = VoiceInfo(
        id = id,
        displayName = displayName,
        language = language,
        ready = ready,
    )
}

data class EngineSynthesisRequest(
    val uttId: String,
    val segIndex: Int,
    val text: String,
    val language: String = "auto",
    val voiceId: String = "default",
    val styleInstruct: String? = null,
    val maxFrames: Int = 256,
)

data class PcmAudioChunk(
    val seqNo: Int,
    val sampleRate: Int,
    val pcmBytes: ByteArray,
    val isLast: Boolean = false,
)

/**
 * Pluggable TTS inference SPI allowing Qwen3-TTS (MNN), ZONOS3-Mini (ggml),
 * Fun-CosyVoice 3.0 (MNN), and MockPcmTtsEngine to be swapped cleanly without
 * changing transport, scheduling, or client layers.
 */
interface TtsEngine {
    val id: String
    val capabilities: EngineCapabilities
    val isReady: Boolean

    suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig)

    /**
     * Pre-computes and caches speaker embeddings / KV prefix in memory so
     * per-utterance TTFA avoids repeated reference audio encoding.
     */
    suspend fun loadVoiceProfile(profile: VoiceProfile)

    fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk>

    suspend fun release()
}
