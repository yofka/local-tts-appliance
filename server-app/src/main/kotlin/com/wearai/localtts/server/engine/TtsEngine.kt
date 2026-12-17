package com.wearai.localtts.server.engine

import com.wearai.localtts.protocol.TtsProtocolConstants
import com.wearai.localtts.protocol.VoiceInfo
import kotlinx.coroutines.flow.Flow
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

enum class EngineBackend {
    OPENCL,
    CPU,
    QNN_HTP,
}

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
    val irodoriSteps: Int = 4,
    val irodoriVariantId: String = "v5-pdd-2step",
    val preferDistilledDecoder: Boolean = true,
    val enableStreamingDecode: Boolean = true,
    val enableVcFilter: Boolean = true,
    val vcPreserveF0: Boolean = false,
    val vcSteps: Int = 10,
)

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
