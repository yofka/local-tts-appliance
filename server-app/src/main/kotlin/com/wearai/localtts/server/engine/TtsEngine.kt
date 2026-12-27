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
enum class RoutingLoadPolicy(
    val label: String,
    val shortLabel: String,
    val tag: String,
) {
    EAGER("案A: 起動時に両方ロード (切替0ms)", "起動時同時ロード", "eager"),
    LAZY("案B: 英・西は初回時に遅延ロード (省メモリ)", "初回遅延ロード", "lazy"),
}

@Serializable
enum class LanguageDetectionMode(
    val label: String,
    val shortLabel: String,
    val tag: String,
) {
    PURE_KOTLIN("案A: 純Kotlin判別 (超軽量・外部依存なし)", "案A: 純Kotlin", "kt"),
    ML_KIT("案B: ML Kit Language ID (高精度・オンデバイス)", "案B: ML Kit", "mlkit"),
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
    val irodoriStreamOverlapFrames: Int = 4,
    val irodoriCfgScale: Float = 2.0f,
    val irodoriUseXnnpack: Boolean = true,
    val irodoriAllowSpinning: Boolean = true,
    val irodoriCacheCaption: Boolean = true,
    val irodoriAsyncSpeakerLock: Boolean = true,
    val irodoriDecoderOverride: String = "",
    val irodoriSubmodelOverrides: Map<String, String> = emptyMap(),
    val irodoriModelFileOverrides: Map<String, String> = emptyMap(),
    // irodori-cpu native C++ GGUF specific
    val irodoriCpuPrecision: String = "int8,text=bf16",
    val irodoriCpuLowMemory: Boolean = false,
    // w-okada/irodori-tts-server remote engine specific
    val remoteIrodoriBaseUrl: String = "http://127.0.0.1:18889",
    val remoteIrodoriToken: String = "",
    val remoteIrodoriSpeed: Float = 1.0f,
    val remoteIrodoriSplit: Boolean = false,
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
    // Neuphonic NeuTTS Mini 1 specific
    val neuTtsLanguage: String = "ja",
    val neuTtsAutoThreads: Boolean = true,
    val neuTtsSeed: Long = 0L,
    // Pokka 1.0 / Pokka Mini (Rust NEON+DotProd Q8) specific
    val pokkaVariantId: String = PokkaModelVariant.MINI_Q8.id,
    val pokkaLanguage: String = "ja",
    val pokkaVariety: String = "",
    val pokkaTemperature: Float = PokkaTtsEngine.DEFAULT_TEMPERATURE,
    val pokkaChunkFrames: Int = PokkaTtsEngine.DEFAULT_CHUNK_FRAMES,
    val pokkaSeed: Long = 0L,
    val pokkaJaReadingMode: Qwen3JaReadingMode = Qwen3JaReadingMode.AUTO,
    // chibi-tts (Wasm/V8: chibi-yomi / Google Mecari) specific
    val chibiReaderMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
    val chibiUseInt8: Boolean = false,
    val chibiSpeed: Float = 1.0f,
    // Serifu TTS (erlidev/serifu-tts: ONNX CPU 24kHz, pitch-accent controllable) specific
    val serifuSpeed: Float = SerifuTtsEngine.DEFAULT_SPEED,
    val serifuSteps: Int = SerifuTtsEngine.DEFAULT_STEPS,
    val serifuSeed: Long = SerifuTtsEngine.DEFAULT_SEED,
    val serifuJaReadingMode: Qwen3JaReadingMode = Qwen3JaReadingMode.AUTO,
    // Qwen3-TTS MNN specific (4 = int4/, 8 = int8/)
    val qwen3QuantBits: Int = 4,
    val qwen3JaReadingMode: Qwen3JaReadingMode = Qwen3JaReadingMode.AUTO,
    // LFM3-Audio-2B GGUF (llama.cpp + libmtmd) specific
    val lfm3Language: String = "ja",
    val lfm3Temperature: Float = 1.0f,
    val lfm3Seed: Long = 0L,
    val lfm3GpuLayers: Int = 99,
    val lfm3MmprojUseGpu: Boolean = false,
    val lfm3BackboneFile: String = "",
    val lfm3MmprojFile: String = "",
    val lfm3KatakanaEnglish: Boolean = true,
    // Voice / speaker selection (applied live without restart when supported)
    val defaultVoiceId: String = "",
    val defaultStyleInstruct: String = "",
    val vcReferenceVoiceId: String = "",
    // Multilingual routing (Japanese primary engine + English/Spanish secondary engine)
    val multilingualRoutingEnabled: Boolean = false,
    val nonJaEngineId: String = NeuTtsMiniEngine.ENGINE_ID,
    val nonJaBackend: EngineBackend = EngineBackend.CPU,
    val routingLoadPolicy: RoutingLoadPolicy = RoutingLoadPolicy.EAGER,
    val languageDetectionMode: LanguageDetectionMode = LanguageDetectionMode.PURE_KOTLIN,
    val routingEnVoiceId: String = "",
    val routingEsVoiceId: String = "",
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
    // Irodori-TTS (v4.1-Small-MF 4-step + fast_decoder_24k + 15-frame streaming decode, ~0.18-0.22 RTF)
    val irodoriVariantId: String = "v4.1-mf",
    val irodoriSteps: Int = 4,
    val preferDistilledDecoder: Boolean = true,
    val streamingDecodeEnabled: Boolean = true,
    val irodoriStreamChunkFrames: Int = 15,
    val irodoriStreamOverlapFrames: Int = 4,
    val irodoriCfgScale: Float = 2.0f,
    val irodoriUseXnnpack: Boolean = true,
    val irodoriAllowSpinning: Boolean = true,
    val irodoriCacheCaption: Boolean = true,
    val irodoriAsyncSpeakerLock: Boolean = true,
    val irodoriDecoderOverride: String = "",
    val irodoriSubmodelOverrides: Map<String, String> = emptyMap(),
    val irodoriModelFileOverrides: Map<String, String> = emptyMap(),
    // irodori-cpu native C++ GGUF
    val irodoriCpuPrecision: String = "int8,text=bf16",
    val irodoriCpuLowMemory: Boolean = false,
    // w-okada/irodori-tts-server remote engine
    val remoteIrodoriBaseUrl: String = "http://127.0.0.1:18889",
    val remoteIrodoriToken: String = "",
    val remoteIrodoriSpeed: Float = 1.0f,
    val remoteIrodoriSplit: Boolean = false,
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
    // NeuTTS Mini 1
    val neuTtsLanguage: String = "ja",
    val neuTtsAutoThreads: Boolean = true,
    val neuTtsSeed: Long = 0L,
    // Pokka 1.0 / Pokka Mini
    val pokkaVariantId: String = PokkaModelVariant.MINI_Q8.id,
    val pokkaLanguage: String = "ja",
    val pokkaVariety: String = "",
    val pokkaTemperature: Float = PokkaTtsEngine.DEFAULT_TEMPERATURE,
    val pokkaChunkFrames: Int = PokkaTtsEngine.DEFAULT_CHUNK_FRAMES,
    val pokkaSeed: Long = 0L,
    val pokkaJaReadingMode: Qwen3JaReadingMode = Qwen3JaReadingMode.AUTO,
    // chibi-tts (chibi-yomi / Google Mecari)
    val chibiReaderMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
    val chibiUseInt8: Boolean = false,
    val chibiSpeed: Float = 1.0f,
    // Serifu TTS (erlidev/serifu-tts: ONNX CPU 24kHz, pitch-accent controllable)
    val serifuSpeed: Float = SerifuTtsEngine.DEFAULT_SPEED,
    val serifuSteps: Int = SerifuTtsEngine.DEFAULT_STEPS,
    val serifuSeed: Long = SerifuTtsEngine.DEFAULT_SEED,
    val serifuJaReadingMode: Qwen3JaReadingMode = Qwen3JaReadingMode.AUTO,
    // Qwen3 / Autoregressive LLM-TTS sampling
    val qwen3QuantBits: Int = 4,
    val qwen3JaReadingMode: Qwen3JaReadingMode = Qwen3JaReadingMode.AUTO,
    val sampling: SamplingConfig = SamplingConfig(),
    // LFM3-Audio-2B GGUF (llama.cpp + libmtmd)
    val lfm3Language: String = "ja",
    val lfm3Temperature: Float = 1.0f,
    val lfm3Seed: Long = 0L,
    val lfm3GpuLayers: Int = 99,
    val lfm3MmprojUseGpu: Boolean = false,
    val lfm3BackboneFile: String = "",
    val lfm3MmprojFile: String = "",
    val lfm3KatakanaEnglish: Boolean = true,
    // Initial voice / speaker selection
    val selectedVoiceId: String = "",
    val customVoicePrompt: String = "",
    val vcReferenceVoiceId: String = "",
    // Multilingual routing (Japanese primary engine + English/Spanish secondary engine)
    val multilingualRoutingEnabled: Boolean = false,
    val nonJaEngineId: String = NeuTtsMiniEngine.ENGINE_ID,
    val nonJaBackend: EngineBackend = EngineBackend.CPU,
    val routingLoadPolicy: RoutingLoadPolicy = RoutingLoadPolicy.EAGER,
    val languageDetectionMode: LanguageDetectionMode = LanguageDetectionMode.PURE_KOTLIN,
    val routingEnVoiceId: String = "",
    val routingEsVoiceId: String = "",
) {
    /**
     * Returns a copy stripping live-switchable voice fields so changing a voice does not
     * force a full neural model reload / server restart.
     */
    fun withoutVoiceSelection(): EngineLaunchParams = copy(
        selectedVoiceId = "",
        customVoicePrompt = "",
        vcReferenceVoiceId = "",
        routingEnVoiceId = "",
        routingEsVoiceId = "",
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
        irodoriStreamOverlapFrames = irodoriStreamOverlapFrames.coerceIn(1, 12),
        irodoriCfgScale = irodoriCfgScale.coerceIn(1.0f, 5.0f),
        irodoriUseXnnpack = irodoriUseXnnpack,
        irodoriAllowSpinning = irodoriAllowSpinning,
        irodoriCacheCaption = irodoriCacheCaption,
        irodoriAsyncSpeakerLock = irodoriAsyncSpeakerLock,
        irodoriDecoderOverride = irodoriDecoderOverride.trim(),
        irodoriSubmodelOverrides = irodoriSubmodelOverrides,
        irodoriModelFileOverrides = irodoriModelFileOverrides,
        irodoriCpuPrecision = irodoriCpuPrecision.trim().ifEmpty { "int8,text=bf16" },
        irodoriCpuLowMemory = irodoriCpuLowMemory,
        remoteIrodoriBaseUrl = remoteIrodoriBaseUrl.trim().ifEmpty { "http://127.0.0.1:18889" },
        remoteIrodoriToken = remoteIrodoriToken.trim(),
        remoteIrodoriSpeed = remoteIrodoriSpeed.coerceIn(0.5f, 2.0f),
        remoteIrodoriSplit = remoteIrodoriSplit,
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
        neuTtsLanguage = neuTtsLanguage.ifBlank { "ja" },
        neuTtsAutoThreads = neuTtsAutoThreads,
        neuTtsSeed = neuTtsSeed.coerceAtLeast(0L),
        pokkaVariantId = pokkaVariantId.ifBlank { PokkaModelVariant.MINI_Q8.id },
        pokkaLanguage = pokkaLanguage.ifBlank { "ja" },
        pokkaVariety = pokkaVariety.trim(),
        pokkaTemperature = pokkaTemperature.coerceIn(0.0f, 1.5f),
        pokkaChunkFrames = pokkaChunkFrames.coerceIn(1, 16),
        pokkaSeed = pokkaSeed.coerceAtLeast(0L),
        pokkaJaReadingMode = pokkaJaReadingMode,
        chibiReaderMode = chibiReaderMode,
        chibiUseInt8 = chibiUseInt8,
        chibiSpeed = chibiSpeed.coerceIn(0.5f, 1.8f),
        serifuSpeed = serifuSpeed.coerceIn(0.5f, 1.8f),
        serifuSteps = serifuSteps.coerceIn(1, 16),
        serifuSeed = serifuSeed.coerceAtLeast(0L),
        serifuJaReadingMode = serifuJaReadingMode,
        qwen3QuantBits = if (qwen3QuantBits == 8) 8 else 4,
        qwen3JaReadingMode = qwen3JaReadingMode,
        lfm3Language = lfm3Language.ifBlank { "ja" },
        lfm3Temperature = lfm3Temperature.coerceIn(0.0f, 1.5f),
        lfm3Seed = lfm3Seed.coerceAtLeast(0L),
        lfm3GpuLayers = lfm3GpuLayers.coerceIn(0, 99),
        lfm3MmprojUseGpu = lfm3MmprojUseGpu,
        lfm3BackboneFile = lfm3BackboneFile.trim(),
        lfm3MmprojFile = lfm3MmprojFile.trim(),
        lfm3KatakanaEnglish = lfm3KatakanaEnglish,
        defaultVoiceId = selectedVoiceId,
        defaultStyleInstruct = customVoicePrompt,
        vcReferenceVoiceId = vcReferenceVoiceId,
        multilingualRoutingEnabled = multilingualRoutingEnabled,
        nonJaEngineId = nonJaEngineId.trim().ifEmpty { NeuTtsMiniEngine.ENGINE_ID },
        nonJaBackend = nonJaBackend,
        routingLoadPolicy = routingLoadPolicy,
        languageDetectionMode = languageDetectionMode,
        routingEnVoiceId = routingEnVoiceId.trim(),
        routingEsVoiceId = routingEsVoiceId.trim(),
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
                if (irodoriDecoderOverride.isNotBlank()) {
                    append("/").append(irodoriDecoderOverride)
                } else if (preferDistilledDecoder) {
                    append("/24k")
                } else {
                    append("/48k")
                }
                if (streamingDecodeEnabled) {
                    append("/win").append(irodoriStreamChunkFrames)
                    if (irodoriStreamOverlapFrames != 4) append("o").append(irodoriStreamOverlapFrames)
                }
                if (!irodoriUseXnnpack) append("/mlas")
                if (cpuThreads != 4) append("/T").append(cpuThreads)
            }
            IrodoriCpuNativeEngine.ENGINE_ID -> {
                append("/").append(irodoriCpuPrecision.ifBlank { "int8,text=bf16" })
                append(if (preferDistilledDecoder) "/fast24k" else "/48k")
                if (irodoriCpuLowMemory) append("/lowmem")
                append("/T").append(cpuThreads)
            }
            "irodori-remote-server" -> {
                append("/ws")
                if (kotlin.math.abs(remoteIrodoriSpeed - 1.0f) >= 0.05f) {
                    append("/").append("%.1fx".format(remoteIrodoriSpeed))
                }
                if (remoteIrodoriSplit) append("/split")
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
            NeuTtsMiniEngine.ENGINE_ID -> {
                append("/").append(neuTtsLanguage.ifBlank { "ja" })
                append(if (neuTtsAutoThreads) "/Tauto" else "/T$cpuThreads")
                if (neuTtsSeed > 0L) append("/s$neuTtsSeed")
            }
            PokkaTtsEngine.ENGINE_ID -> {
                val shortVar = when (pokkaVariantId) {
                    PokkaModelVariant.FLAGSHIP_Q8.id -> "421m"
                    PokkaModelVariant.MINI_WEB.id -> "miniWeb"
                    else -> "mini"
                }
                append("/").append(shortVar)
                append("/").append(pokkaLanguage.ifBlank { "ja" })
                append("/").append(pokkaJaReadingMode.tag)
                append("/c").append(pokkaChunkFrames)
                append("/T").append(cpuThreads)
                append("/t").append("%.2f".format(pokkaTemperature))
            }
            ChibiTtsEngine.ENGINE_ID -> {
                append("/").append(chibiReaderMode.tag)
                append(if (chibiUseInt8) "/q8" else "/q4")
                if (kotlin.math.abs(chibiSpeed - 1.0f) >= 0.05f) {
                    append("/").append("%.1fx".format(chibiSpeed))
                }
            }
            SerifuTtsEngine.ENGINE_ID -> {
                append("/").append(serifuJaReadingMode.tag)
                append("/s").append(serifuSteps)
                if (kotlin.math.abs(serifuSpeed - 1.0f) >= 0.05f) {
                    append("/").append("%.1fx".format(serifuSpeed))
                }
                append("/T").append(cpuThreads)
                if (serifuSeed > 0L) append("/seed").append(serifuSeed)
            }
            Qwen3TtsMnnEngine.ENGINE_ID, Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID -> {
                append("/q").append(if (qwen3QuantBits == 8) 8 else 4)
                append("/").append(qwen3JaReadingMode.tag)
                append("/T").append("%.2f".format(sampling.temperature))
                append("/K").append(sampling.topK)
                append("/P").append("%.2f".format(sampling.topP))
            }
            Lfm3AudioGgufEngine.ENGINE_ID -> {
                append("/").append(lfm3Language.ifBlank { "ja" })
                if (lfm3BackboneFile.isNotBlank()) {
                    val quantLabel = lfm3BackboneFile
                        .removeSuffix(".gguf")
                        .substringAfterLast('-')
                    append("/").append(quantLabel)
                }
                if (backend == EngineBackend.OPENCL) {
                    append("/ngl").append(lfm3GpuLayers)
                    if (lfm3MmprojUseGpu) append("/mmGPU")
                }
                append("/T").append(cpuThreads)
                append("/temp").append("%.1f".format(lfm3Temperature))
                if (!lfm3KatakanaEnglish) append("/enNat")
                if (lfm3Seed > 0L) append("/s").append(lfm3Seed)
            }
            "zonos3-mini-ggml", "cosyvoice3-mnn" -> {
                append("/T").append("%.2f".format(sampling.temperature))
                append("/K").append(sampling.topK)
                append("/P").append("%.2f".format(sampling.topP))
            }
        }
        if (multilingualRoutingEnabled) {
            append("+EN/ES:").append(nonJaEngineId.ifBlank { NeuTtsMiniEngine.ENGINE_ID })
            append("/").append(routingLoadPolicy.tag)
            append("/").append(languageDetectionMode.tag)
        }
    }

    companion object {
        /**
         * Returns benchmark-tuned defaults for the requested [engineId].
         * For Irodori-TTS on Snapdragon 8 Elite (SM8750), 8-thread hybrid CPU
         * (MLAS INT8 DiT/text + XNNPACK FP32 fast_decoder_24k) with 15-frame
         * streaming decode delivers ~9-10x lower TTFA and RTF ~0.18-0.22 with 0 underruns.
         */
        fun recommendedForEngine(
            engineId: String,
            fallbackBackend: EngineBackend = EngineBackend.QNN_HTP,
        ): EngineLaunchParams = when (engineId) {
            IrodoriTtsOnnxEngine.ENGINE_ID -> IrodoriBenchmarkPresets.A1_FASTEST_TTFA.applyTo(
                EngineLaunchParams(engineId = IrodoriTtsOnnxEngine.ENGINE_ID),
            )
            IrodoriCpuNativeEngine.ENGINE_ID -> IrodoriCpuBenchmarkPresets.C1_FASTEST_8T_FAST24K.applyTo(
                EngineLaunchParams(engineId = IrodoriCpuNativeEngine.ENGINE_ID),
            )
            "irodori-remote-server" -> EngineLaunchParams(
                engineId = "irodori-remote-server",
                backend = EngineBackend.CPU,
                remoteIrodoriBaseUrl = "http://127.0.0.1:18889",
            )
            NeuTtsMiniEngine.ENGINE_ID -> EngineLaunchParams(
                engineId = NeuTtsMiniEngine.ENGINE_ID,
                backend = EngineBackend.CPU,
                cpuThreads = 4,
                enableJapaneseNormalization = false,
                neuTtsLanguage = "ja",
                neuTtsAutoThreads = true,
                neuTtsSeed = 0L,
            )
            PokkaTtsEngine.ENGINE_ID -> EngineLaunchParams(
                engineId = PokkaTtsEngine.ENGINE_ID,
                backend = EngineBackend.CPU,
                cpuThreads = 4,
                enableJapaneseNormalization = true,
                pokkaVariantId = PokkaModelVariant.MINI_Q8.id,
                pokkaLanguage = "ja",
                pokkaTemperature = PokkaTtsEngine.DEFAULT_TEMPERATURE,
                pokkaChunkFrames = PokkaTtsEngine.DEFAULT_CHUNK_FRAMES,
                pokkaJaReadingMode = Qwen3JaReadingMode.AUTO,
                selectedVoiceId = PokkaTtsEngine.DEFAULT_VOICE_ID,
            )
            ChibiTtsEngine.ENGINE_ID -> EngineLaunchParams(
                engineId = ChibiTtsEngine.ENGINE_ID,
                backend = EngineBackend.CPU,
                enableJapaneseNormalization = true,
                chibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
                chibiUseInt8 = false,
                chibiSpeed = 1.0f,
            )
            SerifuTtsEngine.ENGINE_ID -> EngineLaunchParams(
                engineId = SerifuTtsEngine.ENGINE_ID,
                backend = EngineBackend.CPU,
                cpuThreads = 4,
                enableJapaneseNormalization = true,
                serifuSpeed = SerifuTtsEngine.DEFAULT_SPEED,
                serifuSteps = SerifuTtsEngine.DEFAULT_STEPS,
                serifuSeed = SerifuTtsEngine.DEFAULT_SEED,
                serifuJaReadingMode = Qwen3JaReadingMode.AUTO,
                selectedVoiceId = SerifuTtsEngine.DEFAULT_VOICE_ID,
            )
            Qwen3TtsMnnEngine.ENGINE_ID -> EngineLaunchParams(
                engineId = Qwen3TtsMnnEngine.ENGINE_ID,
                backend = EngineBackend.CPU,
                cpuThreads = 4,
                useMmap = false,
                qwen3QuantBits = 4,
                qwen3JaReadingMode = Qwen3JaReadingMode.AUTO,
            )
            Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID -> LongTailBenchmarkPresets.INT4_RECOMMENDED.applyTo(
                EngineLaunchParams(engineId = Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID),
            )
            Lfm3AudioGgufEngine.ENGINE_ID -> Lfm3BenchmarkPresets.F1_FASTEST_6T.applyTo(
                EngineLaunchParams(
                    engineId = Lfm3AudioGgufEngine.ENGINE_ID,
                    lfm3Language = "ja",
                    selectedVoiceId = Lfm3AudioGgufEngine.DEFAULT_VOICE_ID,
                ),
            )
            else -> EngineLaunchParams(
                engineId = engineId,
                backend = fallbackBackend,
            )
        }
    }
}

enum class IrodoriPresetDivision(
    val title: String,
    val subtitle: String,
) {
    DIVISION_A("部門A: 品質維持 (4-step)", "音質劣化なし・実測上位3組"),
    DIVISION_B("部門B: 超高速化 (2〜3step)", "さらなる低遅延・要聴き比べ上位3組"),
}

data class IrodoriBenchmarkPreset(
    val id: String,
    val division: IrodoriPresetDivision,
    val rank: Int,
    val shortTitle: String,
    val specLine: String,
    val metricsBadge: String,
    val summary: String,
    val backend: EngineBackend = EngineBackend.CPU,
    val cpuThreads: Int,
    val irodoriVariantId: String = "v4.1-mf",
    val irodoriSteps: Int,
    val preferDistilledDecoder: Boolean = true,
    val streamingDecodeEnabled: Boolean,
    val irodoriStreamChunkFrames: Int = 15,
    val irodoriStreamOverlapFrames: Int = 4,
    val irodoriUseXnnpack: Boolean = true,
    val irodoriAllowSpinning: Boolean = true,
    val irodoriCacheCaption: Boolean = true,
    val irodoriAsyncSpeakerLock: Boolean = true,
) {
    /**
     * Applies this preset's Irodori inference/decoder/threading parameters while preserving
     * the user's selected voice, custom style caption, CFG scale, normalization, and other engines' settings.
     */
    fun applyTo(base: EngineLaunchParams): EngineLaunchParams = base.copy(
        engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
        backend = backend,
        cpuThreads = cpuThreads,
        irodoriVariantId = irodoriVariantId,
        irodoriSteps = irodoriSteps,
        preferDistilledDecoder = preferDistilledDecoder,
        streamingDecodeEnabled = streamingDecodeEnabled,
        irodoriStreamChunkFrames = irodoriStreamChunkFrames,
        irodoriStreamOverlapFrames = irodoriStreamOverlapFrames,
        irodoriUseXnnpack = irodoriUseXnnpack,
        irodoriAllowSpinning = irodoriAllowSpinning,
        irodoriCacheCaption = irodoriCacheCaption,
        irodoriAsyncSpeakerLock = irodoriAsyncSpeakerLock,
        irodoriDecoderOverride = "",
        irodoriSubmodelOverrides = emptyMap(),
        irodoriModelFileOverrides = emptyMap(),
    )

    fun matches(params: EngineLaunchParams): Boolean =
        params.engineId == IrodoriTtsOnnxEngine.ENGINE_ID &&
            params.backend == backend &&
            params.cpuThreads == cpuThreads &&
            params.irodoriVariantId.equals(irodoriVariantId, ignoreCase = true) &&
            params.irodoriSteps == irodoriSteps &&
            params.preferDistilledDecoder == preferDistilledDecoder &&
            params.streamingDecodeEnabled == streamingDecodeEnabled &&
            (!streamingDecodeEnabled ||
                (params.irodoriStreamChunkFrames == irodoriStreamChunkFrames &&
                    params.irodoriStreamOverlapFrames == irodoriStreamOverlapFrames)) &&
            params.irodoriUseXnnpack == irodoriUseXnnpack &&
            params.irodoriAllowSpinning == irodoriAllowSpinning &&
            params.irodoriCacheCaption == irodoriCacheCaption &&
            params.irodoriAsyncSpeakerLock == irodoriAsyncSpeakerLock &&
            params.irodoriDecoderOverride.isBlank() &&
            params.irodoriSubmodelOverrides.isEmpty() &&
            params.irodoriModelFileOverrides.isEmpty()
}

object IrodoriBenchmarkPresets {
    val A1_FASTEST_TTFA = IrodoriBenchmarkPreset(
        id = "a1_fast_ttfa",
        division = IrodoriPresetDivision.DIVISION_A,
        rank = 1,
        shortTitle = "A1 最速TTFA",
        specLine = "4st/8T/逐次15F",
        metricsBadge = "380ms・0.12x",
        summary = "品質維持・初音最速（フル380ms / 定常1,139ms・RTF 0.20・途切れ0）",
        cpuThreads = 8,
        irodoriSteps = 4,
        streamingDecodeEnabled = true,
        irodoriStreamChunkFrames = 15,
        irodoriStreamOverlapFrames = 4,
    )

    val A2_FASTEST_RTF_BATCH = IrodoriBenchmarkPreset(
        id = "a2_fast_rtf_batch",
        division = IrodoriPresetDivision.DIVISION_A,
        rank = 2,
        shortTitle = "A2 一括RTF",
        specLine = "4st/8T/一括",
        metricsBadge = "1.2s・0.19x",
        summary = "品質維持・窓境界なし一括（定常1,209ms・RTF 0.19・途切れ0）",
        cpuThreads = 8,
        irodoriSteps = 4,
        streamingDecodeEnabled = false,
    )

    val A3_ECO_6T = IrodoriBenchmarkPreset(
        id = "a3_eco_6t",
        division = IrodoriPresetDivision.DIVISION_A,
        rank = 3,
        shortTitle = "A3 省電力6T",
        specLine = "4st/6T/逐次15F",
        metricsBadge = "1.3s・0.22x",
        summary = "品質維持・発熱控えめ6スレッド（定常1,306ms・RTF 0.22・途切れ0）",
        cpuThreads = 6,
        irodoriSteps = 4,
        streamingDecodeEnabled = true,
        irodoriStreamChunkFrames = 15,
        irodoriStreamOverlapFrames = 4,
    )

    val B1_TWO_STEP_STREAM = IrodoriBenchmarkPreset(
        id = "b1_2step_stream",
        division = IrodoriPresetDivision.DIVISION_B,
        rank = 1,
        shortTitle = "B1 2-step逐次",
        specLine = "2st/8T/逐次15F",
        metricsBadge = "680ms・0.14x",
        summary = "超低遅延2-step逐次（定常680ms・RTF 0.14・要試聴確認）",
        cpuThreads = 8,
        irodoriSteps = 2,
        streamingDecodeEnabled = true,
        irodoriStreamChunkFrames = 15,
        irodoriStreamOverlapFrames = 4,
    )

    val B2_TWO_STEP_BATCH = IrodoriBenchmarkPreset(
        id = "b2_2step_batch",
        division = IrodoriPresetDivision.DIVISION_B,
        rank = 2,
        shortTitle = "B2 2-step一括",
        specLine = "2st/8T/一括",
        metricsBadge = "732ms・0.12x",
        summary = "超低遅延2-step一括（定常732ms・RTF 0.12・境界なし・要試聴）",
        cpuThreads = 8,
        irodoriSteps = 2,
        streamingDecodeEnabled = false,
    )

    val B3_THREE_STEP_STREAM = IrodoriBenchmarkPreset(
        id = "b3_3step_stream",
        division = IrodoriPresetDivision.DIVISION_B,
        rank = 3,
        shortTitle = "B3 3-step逐次",
        specLine = "3st/8T/逐次15F",
        metricsBadge = "893ms・0.17x",
        summary = "速度・品質中間3-step逐次（定常893ms・RTF 0.17・要試聴）",
        cpuThreads = 8,
        irodoriSteps = 3,
        streamingDecodeEnabled = true,
        irodoriStreamChunkFrames = 15,
        irodoriStreamOverlapFrames = 4,
    )

    val DIVISION_A: List<IrodoriBenchmarkPreset> = listOf(
        A1_FASTEST_TTFA,
        A2_FASTEST_RTF_BATCH,
        A3_ECO_6T,
    )

    val DIVISION_B: List<IrodoriBenchmarkPreset> = listOf(
        B1_TWO_STEP_STREAM,
        B2_TWO_STEP_BATCH,
        B3_THREE_STEP_STREAM,
    )

    val ALL: List<IrodoriBenchmarkPreset> = DIVISION_A + DIVISION_B

    fun findMatching(params: EngineLaunchParams): IrodoriBenchmarkPreset? =
        ALL.firstOrNull { it.matches(params) }
}

data class IrodoriCpuBenchmarkPreset(
    val id: String,
    val rank: Int,
    val shortTitle: String,
    val specLine: String,
    val metricsBadge: String,
    val summary: String,
    val backend: EngineBackend = EngineBackend.CPU,
    val cpuThreads: Int,
    val irodoriCpuPrecision: String = "int8",
    val preferDistilledDecoder: Boolean = true,
    val irodoriCpuLowMemory: Boolean = false,
) {
    /**
     * Applies this preset's `irodori-cpu-native` parameters while preserving the user's
     * selected voice, custom voice caption, and other engine settings.
     */
    fun applyTo(base: EngineLaunchParams): EngineLaunchParams = base.copy(
        engineId = IrodoriCpuNativeEngine.ENGINE_ID,
        backend = backend,
        cpuThreads = cpuThreads,
        irodoriCpuPrecision = irodoriCpuPrecision,
        preferDistilledDecoder = preferDistilledDecoder,
        irodoriCpuLowMemory = irodoriCpuLowMemory,
    )

    fun matches(params: EngineLaunchParams): Boolean =
        params.engineId == IrodoriCpuNativeEngine.ENGINE_ID &&
            params.backend == backend &&
            params.cpuThreads == cpuThreads &&
            params.irodoriCpuPrecision.trim().ifEmpty { "int8,text=bf16" }.equals(irodoriCpuPrecision, ignoreCase = true) &&
            params.preferDistilledDecoder == preferDistilledDecoder &&
            params.irodoriCpuLowMemory == irodoriCpuLowMemory
}

object IrodoriCpuBenchmarkPresets {
    val C1_FASTEST_8T_FAST24K = IrodoriCpuBenchmarkPreset(
        id = "c1_fastest_8t_fast24k",
        rank = 1,
        shortTitle = "1位 最速8T",
        specLine = "i8+tBF16/8T/24k",
        metricsBadge = "176ms・0.04x",
        summary = "総合最速・品質劣化なし(sim 0.996)・短文176ms / 中文233ms / 長文439ms・途切れ0",
        cpuThreads = 8,
        irodoriCpuPrecision = "int8,text=bf16",
        preferDistilledDecoder = true,
        irodoriCpuLowMemory = false,
    )

    val C2_ECO_6T_FAST24K = IrodoriCpuBenchmarkPreset(
        id = "c2_eco_6t_fast24k",
        rank = 2,
        shortTitle = "2位 省電力6T",
        specLine = "i8+tBF16/6T/24k",
        metricsBadge = "190ms・0.06x",
        summary = "発熱控えめ省電力6スレッド・品質劣化なし(Text BF16 + キャプションキャッシュ)",
        cpuThreads = 6,
        irodoriCpuPrecision = "int8,text=bf16",
        preferDistilledDecoder = true,
        irodoriCpuLowMemory = false,
    )

    val C3_HQ_8T_48K = IrodoriCpuBenchmarkPreset(
        id = "c3_hq_8t_48k",
        rank = 3,
        shortTitle = "3位 高音質48k",
        specLine = "i8+tBF16/8T/48k",
        metricsBadge = "202ms・0.08x",
        summary = "内蔵48kHz逐次デコーダ高音質（短文約200ms / 中文約300ms・RTF 0.08・途切れ0）",
        cpuThreads = 8,
        irodoriCpuPrecision = "int8,text=bf16",
        preferDistilledDecoder = false,
        irodoriCpuLowMemory = false,
    )

    val TOP_3: List<IrodoriCpuBenchmarkPreset> = listOf(
        C1_FASTEST_8T_FAST24K,
        C2_ECO_6T_FAST24K,
        C3_HQ_8T_48K,
    )

    fun findMatching(params: EngineLaunchParams): IrodoriCpuBenchmarkPreset? =
        TOP_3.firstOrNull { it.matches(params) }
}

data class LongTailBenchmarkPreset(
    val id: String,
    val shortTitle: String,
    val specLine: String,
    val metricsBadge: String,
    val summary: String,
    val backend: EngineBackend = EngineBackend.CPU,
    val cpuThreads: Int = 4,
    val qwen3QuantBits: Int,
    val qwen3JaReadingMode: Qwen3JaReadingMode = Qwen3JaReadingMode.OFF,
    val enableJapaneseNormalization: Boolean = false,
    val sampling: SamplingConfig,
) {
    /**
     * Applies this LongTail-TTS preset (quantization, threading, raw-kanji mode, sampling,
     * and built-in CustomVoice speaker) while preserving multilingual routing settings.
     */
    fun applyTo(base: EngineLaunchParams): EngineLaunchParams = base.copy(
        engineId = Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID,
        backend = backend,
        cpuThreads = cpuThreads,
        useMmap = false,
        enableJapaneseNormalization = enableJapaneseNormalization,
        qwen3QuantBits = qwen3QuantBits,
        qwen3JaReadingMode = qwen3JaReadingMode,
        sampling = sampling,
        selectedVoiceId = Qwen3TtsMnnEngine.DEFAULT_CUSTOM_VOICE_SPEAKER,
    )

    fun matches(params: EngineLaunchParams): Boolean =
        params.engineId == Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID &&
            params.backend == backend &&
            params.cpuThreads == cpuThreads &&
            params.qwen3QuantBits == qwen3QuantBits &&
            params.qwen3JaReadingMode == qwen3JaReadingMode &&
            params.enableJapaneseNormalization == enableJapaneseNormalization &&
            kotlin.math.abs(params.sampling.temperature - sampling.temperature) < 0.01f &&
            params.sampling.topK == sampling.topK &&
            kotlin.math.abs(params.sampling.topP - sampling.topP) < 0.01f &&
            kotlin.math.abs(params.sampling.repetitionPenalty - sampling.repetitionPenalty) < 0.01f
}

object LongTailBenchmarkPresets {
    val INT4_RECOMMENDED = LongTailBenchmarkPreset(
        id = "longtail_int4_recommended",
        shortTitle = "INT4 推奨（高速・省メモリ）",
        specLine = "4bit/CPU 4T/原文/T0.65",
        metricsBadge = "RTF ~0.85・1.8GB",
        summary = "短〜中文 RTF 0.80〜0.87 / PSS 約1.8GB。難読語のサンプリング揺らぎを抑えるため Temperature 0.65・原文漢字そのまま（かな変換 OFF）を適用。",
        qwen3QuantBits = 4,
        sampling = SamplingConfig(
            temperature = 0.65f,
            topK = 50,
            topP = 1.0f,
            repetitionPenalty = 1.05f,
        ),
    )

    val INT8_RECOMMENDED = LongTailBenchmarkPreset(
        id = "longtail_int8_recommended",
        shortTitle = "INT8 推奨（難読精度・安定）",
        specLine = "8bit/CPU 4T/原文/T0.90",
        metricsBadge = "RTF ~1.74・2.6GB",
        summary = "難読語・複合語（「生粋」「砂むし風呂」等）の韻律とポーズ安定性を最優先した公式サンプリング設定（16/16 正答・PSS 約2.6GB）。",
        qwen3QuantBits = 8,
        sampling = SamplingConfig(
            temperature = 0.9f,
            topK = 50,
            topP = 1.0f,
            repetitionPenalty = 1.05f,
        ),
    )

    val ALL: List<LongTailBenchmarkPreset> = listOf(
        INT4_RECOMMENDED,
        INT8_RECOMMENDED,
    )

    fun findMatching(params: EngineLaunchParams): LongTailBenchmarkPreset? =
        ALL.firstOrNull { it.matches(params) }
}

enum class Lfm3PresetDivision(
    val title: String,
    val subtitle: String,
) {
    FASTEST("最速部門 Top 3", "低遅延・実時間2倍速重視"),
    HIGH_QUALITY("音声高品質部門 Top 3", "8bit LiquidCodec・発音安定・自然さ重視"),
}

data class Lfm3BenchmarkPreset(
    val id: String,
    val division: Lfm3PresetDivision,
    val rank: Int,
    val shortTitle: String,
    val specLine: String,
    val metricsBadge: String,
    val summary: String,
    val backend: EngineBackend = EngineBackend.CPU,
    val cpuThreads: Int,
    val lfm3BackboneFile: String,
    val lfm3MmprojFile: String,
    val lfm3Temperature: Float,
    val lfm3GpuLayers: Int = 99,
    val lfm3MmprojUseGpu: Boolean = false,
    val enableJapaneseNormalization: Boolean = false,
) {
    /**
     * Applies this preset's LFM3 backend, thread count, quantization files, and audio sampling
     * parameters while preserving the user's selected voice, language, and random seed.
     */
    fun applyTo(base: EngineLaunchParams): EngineLaunchParams = base.copy(
        engineId = Lfm3AudioGgufEngine.ENGINE_ID,
        backend = backend,
        cpuThreads = cpuThreads,
        useMmap = true,
        enableJapaneseNormalization = enableJapaneseNormalization,
        lfm3Temperature = lfm3Temperature,
        lfm3GpuLayers = lfm3GpuLayers,
        lfm3MmprojUseGpu = lfm3MmprojUseGpu,
        lfm3BackboneFile = lfm3BackboneFile,
        lfm3MmprojFile = lfm3MmprojFile,
    )

    fun matches(params: EngineLaunchParams): Boolean =
        params.engineId == Lfm3AudioGgufEngine.ENGINE_ID &&
            params.backend == backend &&
            params.cpuThreads == cpuThreads &&
            params.enableJapaneseNormalization == enableJapaneseNormalization &&
            kotlin.math.abs(params.lfm3Temperature - lfm3Temperature) < 0.05f &&
            params.lfm3MmprojUseGpu == lfm3MmprojUseGpu &&
            params.lfm3BackboneFile.trim().equals(lfm3BackboneFile, ignoreCase = true) &&
            params.lfm3MmprojFile.trim().equals(lfm3MmprojFile, ignoreCase = true)
}

object Lfm3BenchmarkPresets {
    // --- 最速部門 Top 3 (SM8750 実測順) ---
    val F1_FASTEST_6T = Lfm3BenchmarkPreset(
        id = "lfm3_f1_fastest_6t",
        division = Lfm3PresetDivision.FASTEST,
        rank = 1,
        shortTitle = "1位 最速6T",
        specLine = "6T/Q4+mQ4/T1.0",
        metricsBadge = "0.25秒・0.53x",
        summary = "総合最速・初音0.25秒 / 実時間2倍速（TTFA 241〜301ms・RTF 0.53・バージイン0.43秒）",
        cpuThreads = 6,
        lfm3BackboneFile = Lfm3AudioGgufEngine.DEFAULT_BACKBONE_FILE,
        lfm3MmprojFile = Lfm3AudioGgufEngine.DEFAULT_MMPROJ_FILE,
        lfm3Temperature = 1.0f,
    )

    val F2_STEADY_5T = Lfm3BenchmarkPreset(
        id = "lfm3_f2_steady_5t",
        division = Lfm3PresetDivision.FASTEST,
        rank = 2,
        shortTitle = "2位 安定5T",
        specLine = "5T/Q4+mQ4/T1.0",
        metricsBadge = "0.29秒・0.55x",
        summary = "連続発話でもクロック低下しにくい5スレッド高速設定（TTFA 290〜335ms・RTF 0.55）",
        cpuThreads = 5,
        lfm3BackboneFile = Lfm3AudioGgufEngine.DEFAULT_BACKBONE_FILE,
        lfm3MmprojFile = Lfm3AudioGgufEngine.DEFAULT_MMPROJ_FILE,
        lfm3Temperature = 1.0f,
    )

    val F3_ECO_4T = Lfm3BenchmarkPreset(
        id = "lfm3_f3_eco_4t",
        division = Lfm3PresetDivision.FASTEST,
        rank = 3,
        shortTitle = "3位 省電力4T",
        specLine = "4T/Q4+mQ4/T1.0",
        metricsBadge = "0.30秒・0.59x",
        summary = "発熱・電力控えめで実時間1.7倍速を維持する4スレッド設定（TTFA 296〜421ms・RTF 0.59）",
        cpuThreads = 4,
        lfm3BackboneFile = Lfm3AudioGgufEngine.DEFAULT_BACKBONE_FILE,
        lfm3MmprojFile = Lfm3AudioGgufEngine.DEFAULT_MMPROJ_FILE,
        lfm3Temperature = 1.0f,
    )

    // --- 音声高品質部門 Top 3 (LiquidCodec Q8_0 + 発音安定/抑揚バランス) ---
    val Q1_STABLE_HQ_MMQ8 = Lfm3BenchmarkPreset(
        id = "lfm3_q1_stable_mmq8",
        division = Lfm3PresetDivision.HIGH_QUALITY,
        rank = 1,
        shortTitle = "1位 安定高音質",
        specLine = "6T/mQ8/T0.4",
        metricsBadge = "0.30秒・0.53x",
        summary = "公式UTMOSv2(3.83)評価温度0.4＋8bit LiquidCodec(mmproj-Q8_0)・実測TTFA 240〜302ms / RTF 0.53（連続高負荷時0.6秒前後）",
        cpuThreads = 6,
        lfm3BackboneFile = "",
        lfm3MmprojFile = "mmproj-LFM3-Audio-2B-Q8_0.gguf",
        lfm3Temperature = 0.4f,
    )

    val Q2_NATURAL_HQ_MMQ8 = Lfm3BenchmarkPreset(
        id = "lfm3_q2_natural_mmq8",
        division = Lfm3PresetDivision.HIGH_QUALITY,
        rank = 2,
        shortTitle = "2位 自然抑揚HQ",
        specLine = "6T/mQ8/T0.7",
        metricsBadge = "0.30秒・0.53x",
        summary = "8bit LiquidCodec(mmproj-Q8_0)＋temp=0.7で自然な抑揚と安定性を両立・演算量は1位と同一（冷却時TTFA約0.30秒 / 連続時0.5〜0.7秒）",
        cpuThreads = 6,
        lfm3BackboneFile = "",
        lfm3MmprojFile = "mmproj-LFM3-Audio-2B-Q8_0.gguf",
        lfm3Temperature = 0.7f,
    )

    val Q3_MAX_FULL_Q8 = Lfm3BenchmarkPreset(
        id = "lfm3_q3_max_full_q8",
        division = Lfm3PresetDivision.HIGH_QUALITY,
        rank = 3,
        shortTitle = "3位 フルQ8最高",
        specLine = "6T/Q8+mQ8/T0.7",
        metricsBadge = "約0.48秒・0.9x",
        summary = "本体Q8_0＋mmproj-Q8_0の最高精度構成（約2.15GB・TTFA目安0.48秒 / 未配置時は配置済み本体＋mmproj-Q8_0で0.30秒動作）",
        cpuThreads = 6,
        lfm3BackboneFile = "LFM3-Audio-2B-Q8_0.gguf",
        lfm3MmprojFile = "mmproj-LFM3-Audio-2B-Q8_0.gguf",
        lfm3Temperature = 0.7f,
    )

    val FASTEST_TOP_3: List<Lfm3BenchmarkPreset> = listOf(
        F1_FASTEST_6T,
        F2_STEADY_5T,
        F3_ECO_4T,
    )

    val HIGH_QUALITY_TOP_3: List<Lfm3BenchmarkPreset> = listOf(
        Q1_STABLE_HQ_MMQ8,
        Q2_NATURAL_HQ_MMQ8,
        Q3_MAX_FULL_Q8,
    )

    val ALL: List<Lfm3BenchmarkPreset> = FASTEST_TOP_3 + HIGH_QUALITY_TOP_3

    fun findMatching(params: EngineLaunchParams): Lfm3BenchmarkPreset? =
        ALL.firstOrNull { it.matches(params) }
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
    val speechRate: Float? = null,
    val pitch: Float? = null,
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
