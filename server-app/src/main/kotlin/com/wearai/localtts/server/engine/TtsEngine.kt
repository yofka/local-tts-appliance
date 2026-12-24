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
    // chibi-tts (Wasm/V8: chibi-yomi / Google Mecari) specific
    val chibiReaderMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
    val chibiUseInt8: Boolean = false,
    val chibiSpeed: Float = 1.0f,
    // Qwen3-TTS MNN specific (4 = int4/, 8 = int8/)
    val qwen3QuantBits: Int = 4,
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
    // chibi-tts (chibi-yomi / Google Mecari)
    val chibiReaderMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
    val chibiUseInt8: Boolean = false,
    val chibiSpeed: Float = 1.0f,
    // Qwen3 / Autoregressive LLM-TTS sampling
    val qwen3QuantBits: Int = 4,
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
        chibiReaderMode = chibiReaderMode,
        chibiUseInt8 = chibiUseInt8,
        chibiSpeed = chibiSpeed.coerceIn(0.5f, 1.8f),
        qwen3QuantBits = if (qwen3QuantBits == 8) 8 else 4,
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
            ChibiTtsEngine.ENGINE_ID -> {
                append("/").append(chibiReaderMode.tag)
                append(if (chibiUseInt8) "/q8" else "/q4")
                if (kotlin.math.abs(chibiSpeed - 1.0f) >= 0.05f) {
                    append("/").append("%.1fx".format(chibiSpeed))
                }
            }
            "qwen3-tts-mnn" -> {
                append("/q").append(if (qwen3QuantBits == 8) 8 else 4)
                append("/T").append("%.2f".format(sampling.temperature))
                append("/K").append(sampling.topK)
                append("/P").append("%.2f".format(sampling.topP))
            }
            "zonos3-mini-ggml", "cosyvoice3-mnn" -> {
                append("/T").append("%.2f".format(sampling.temperature))
                append("/K").append(sampling.topK)
                append("/P").append("%.2f".format(sampling.topP))
            }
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
            ChibiTtsEngine.ENGINE_ID -> EngineLaunchParams(
                engineId = ChibiTtsEngine.ENGINE_ID,
                backend = EngineBackend.CPU,
                enableJapaneseNormalization = true,
                chibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
                chibiUseInt8 = false,
                chibiSpeed = 1.0f,
            )
            "qwen3-tts-mnn" -> EngineLaunchParams(
                engineId = "qwen3-tts-mnn",
                backend = EngineBackend.CPU,
                cpuThreads = 4,
                useMmap = true,
                qwen3QuantBits = 4,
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
