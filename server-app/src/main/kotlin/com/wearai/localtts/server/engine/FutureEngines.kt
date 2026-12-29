package com.wearai.localtts.server.engine

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.emptyFlow
import kotlinx.serialization.Serializable
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Unified on-disk model manifest placed inside each model directory on Terminal B
 * (`model_manifest.json`) so EngineRegistry can auto-select the appropriate SPI implementation.
 */
@Serializable
data class ModelManifest(
    val engineId: String, // "qwen3-tts-mnn", "zonos3-mini-ggml", "cosyvoice3-mnn", "mock-pcm"
    val modelName: String,
    val quantization: String, // e.g. "INT8", "INT4-b128", "Q8_0", "FP16"
    val nativeSampleRate: Int = 24_000,
    val defaultBackend: String = "opencl",
)

/**
 * Extension point for Zyphra ZONOS3-Mini (~100M active MoE / 43 languages / 44.1 kHz ZAC-1 codec)
 * running via ggml/GGUF native runtime.
 */
class Zonos3MiniGgmlEngine : TtsEngine {
    override val id: String = "zonos3-mini-ggml"
    override val capabilities: EngineCapabilities = EngineCapabilities(
        supportedLanguages = setOf("auto", "ja", "en", "zh", "ko", "fr", "de", "es"),
        nativeSampleRate = 44_100,
        supportsStyleInstruct = false,
        supportsStreaming = true,
        requiresReferenceAudio = true,
    )
    override val isReady: Boolean = false

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) {
        throw UnsupportedOperationException(
            "Zonos3MiniGgmlEngine is a Phase 2+ pluggable slot. Link libzonos3_ggml_jni.so to enable.",
        )
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) = Unit

    override fun synthesizeStream(request: EngineSynthesisRequest, cancelFlag: AtomicBoolean): Flow<PcmAudioChunk> =
        emptyFlow()

    override suspend fun release() = Unit
}

/**
 * Extension point for Fun-CosyVoice 3.0 (0.5B LLM + Flow Matching + HiFT via MNN OpenCL/CPU)
 * referencing SM8850 (Snapdragon 8 Elite Gen 5) Android deployment architecture.
 */
class CosyVoice3MnnEngine : TtsEngine {
    override val id: String = "cosyvoice3-mnn"
    override val capabilities: EngineCapabilities = EngineCapabilities(
        supportedLanguages = setOf("auto", "ja", "en", "zh", "ko"),
        nativeSampleRate = 24_000,
        supportsStyleInstruct = true,
        supportsStreaming = true,
        requiresReferenceAudio = true,
    )
    override val isReady: Boolean = false

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) {
        throw UnsupportedOperationException(
            "CosyVoice3MnnEngine is a Phase 2+ pluggable slot. Link libcosyvoice3_mnn_jni.so to enable.",
        )
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) = Unit

    override fun synthesizeStream(request: EngineSynthesisRequest, cancelFlag: AtomicBoolean): Flow<PcmAudioChunk> =
        emptyFlow()

    override suspend fun release() = Unit
}

class EngineRegistry(
    private val factories: Map<String, () -> TtsEngine>,
) {
    constructor(
        guideTtsFactory: (() -> GuideTtsSource)? = null,
        phononBackendFactory: (() -> PhononRuntimeBackend)? = null,
        neuTtsBackendFactory: (() -> NeuTtsRuntimeBackend)? = null,
        pokkaBackendFactory: (() -> PokkaRuntimeBackend)? = null,
        chibiBackendFactory: (() -> ChibiRuntimeBackend)? = null,
        serifuBackendFactory: (() -> SerifuInferenceBackend)? = null,
        irodoriCpuBackendFactory: (() -> IrodoriCpuRuntimeBackend)? = null,
        llamaCppBackendFactory: (() -> LlamaCppTtsRuntimeBackend)? = null,
        qwen3ReadingConverterFactory: (() -> JapaneseKanaReadingConverter)? = null,
    ) : this(
        buildMap {
            put("mock-pcm") { MockPcmTtsEngine() }
            if (guideTtsFactory != null) {
                put(GoogleTtsSeedVcEngine.ENGINE_ID) { GoogleTtsSeedVcEngine(guideTts = guideTtsFactory()) }
            }
            put(IrodoriTtsOnnxEngine.ENGINE_ID) { IrodoriTtsOnnxEngine() }
            put(IrodoriCpuNativeEngine.ENGINE_ID) {
                IrodoriCpuNativeEngine(backend = irodoriCpuBackendFactory?.invoke() ?: NativeIrodoriCpuRuntimeBackend())
            }
            put(RemoteIrodoriServerEngine.ENGINE_ID) { RemoteIrodoriServerEngine() }
            put(PhononTtsEngine.ENGINE_ID) {
                PhononTtsEngine(backend = phononBackendFactory?.invoke() ?: NativePhononRuntimeBackend())
            }
            put(NeuTtsMiniEngine.ENGINE_ID) {
                NeuTtsMiniEngine(backend = neuTtsBackendFactory?.invoke() ?: NativeNeuTtsRuntimeBackend())
            }
            put(PokkaTtsEngine.ENGINE_ID) {
                PokkaTtsEngine(
                    backend = pokkaBackendFactory?.invoke() ?: NativePokkaRuntimeBackend(),
                    readingConverter = qwen3ReadingConverterFactory?.invoke(),
                )
            }
            put(Lfm3AudioGgufEngine.ENGINE_ID) {
                Lfm3AudioGgufEngine(backend = llamaCppBackendFactory?.invoke() ?: NativeLlamaCppTtsRuntimeBackend())
            }
            if (chibiBackendFactory != null) {
                put(ChibiTtsEngine.ENGINE_ID) { ChibiTtsEngine(backend = chibiBackendFactory()) }
            }
            put(SerifuTtsEngine.ENGINE_ID) {
                SerifuTtsEngine(
                    backend = serifuBackendFactory?.invoke() ?: OnnxSerifuInferenceBackend(),
                    readingConverter = qwen3ReadingConverterFactory?.invoke(),
                )
            }
            put(Qwen3TtsMnnEngine.ENGINE_ID) {
                Qwen3TtsMnnEngine(readingConverter = qwen3ReadingConverterFactory?.invoke())
            }
            put(Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID) {
                Qwen3TtsMnnEngine(
                    readingConverter = qwen3ReadingConverterFactory?.invoke(),
                    id = Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID,
                    customVoiceOnly = true,
                    displayLabel = "LongTail-TTS 1.7B MNN",
                )
            }
            put("zonos3-mini-ggml") { Zonos3MiniGgmlEngine() }
            put("cosyvoice3-mnn") { CosyVoice3MnnEngine() }
        },
    )

    fun availableEngineIds(): List<String> = factories.keys.toList()

    fun create(engineId: String): TtsEngine {
        val factory = factories[engineId]
            ?: throw IllegalArgumentException("Unknown TTS engine '$engineId'. Available: ${factories.keys}")
        return factory()
    }
}
