package com.wearai.localtts.server.service

import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.engine.SerifuTtsEngine
import kotlinx.serialization.Serializable
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToInt

enum class ResourceLifecyclePhase(val label: String) {
    STOPPED("停止中"),
    SERVER_STARTING("起動中"),
    SERVER_RUNNING("稼働中"),
    SYSTEM_TTS_LOADING("SystemTTS読込中"),
    SYSTEM_TTS_ONDEMAND("SystemTTS常駐"),
}

enum class SynthesisSource(val label: String) {
    WEBSOCKET("WebSocket"),
    SYSTEM_TTS("SystemTTS"),
    LOOPBACK("アプリ内テスト"),
}

@Serializable
enum class AcceleratorKind(val label: String) {
    NPU("NPU"),
    GPU("GPU"),
    CPU("CPU"),
    REMOTE("リモート"),
    PASSTHROUGH("パススルー"),
    MOCK("Mock"),
}

@Serializable
data class EffectiveBackendInfo(
    val requestedBackend: String = EngineBackend.CPU.name,
    val actualAccelerator: AcceleratorKind = AcceleratorKind.CPU,
    val shortBadge: String = "CPU",
    val displayLabel: String = "CPU",
    val configuredThreads: Int? = null,
    val fallbackNote: String? = null,
    val rawDiagnostics: String = "",
)

@Serializable
data class ResourceSample(
    val timestampMs: Long = 0L,
    val isSynthesizing: Boolean = false,
    val appCpuPercent: Float = 0f,
    val activeCores: Float = 0f,
    val cpuCoreCount: Int = 1,
    val threadCount: Int = 0,
    val memoryPssMb: Int = 0,
    val nativePssMb: Int = 0,
    val dalvikPssMb: Int = 0,
    val otherPssMb: Int = 0,
    val nativeHeapMb: Int = 0,
    val jvmHeapUsedMb: Int = 0,
    val jvmHeapMaxMb: Int = 0,
    val deviceAvailRamMb: Int = 0,
    val deviceTotalRamMb: Int = 0,
    val thermalState: String = "NONE",
    val thermalHeadroom: Float? = null,
    val batteryTempC: Float? = null,
    val batteryLevelPct: Int? = null,
    val isCharging: Boolean = false,
    val batteryCurrentMa: Float? = null,
    val powerWatts: Float? = null,
)

@Serializable
data class SynthesisResourceSummary(
    val source: String = "",
    val engineId: String = "",
    val startedAtMs: Long = 0L,
    val durationMs: Long = 0L,
    val inProgress: Boolean = false,
    val effectiveBackendBadge: String = "",
    val effectiveBackendLabel: String = "",
    val fallbackNote: String? = null,
    val peakCpuPercent: Float = 0f,
    val avgCpuPercent: Float = 0f,
    val peakActiveCores: Float = 0f,
    val peakThreadCount: Int = 0,
    val startPssMb: Int = 0,
    val peakPssMb: Int = 0,
    val deltaPssMb: Int = 0,
    val peakNativePssMb: Int = 0,
    val startTempC: Float? = null,
    val peakTempC: Float? = null,
    val thermalState: String = "NONE",
    val thermalHeadroom: Float? = null,
    val peakPowerWatts: Float? = null,
    val sampleCount: Int = 0,
)

@Serializable
data class RunResourcePoint(
    val offsetMs: Long,
    val cpuPercent: Float,
    val pssMb: Int,
    val tempC: Float? = null,
    val powerWatts: Float? = null,
)

@Serializable
data class RunResourceProfile(
    val summary: SynthesisResourceSummary,
    val points: List<RunResourcePoint> = emptyList(),
)

@Serializable
data class DiagnosticsResourceSnapshot(
    val lifecyclePhase: String,
    val isSynthesizing: Boolean,
    val activeSynthesisSources: List<String> = emptyList(),
    val effectiveBackend: EffectiveBackendInfo,
    val baselinePssMb: Int? = null,
    val modelLoadDeltaMb: Int? = null,
    val current: ResourceSample,
    val lastSynthesisSummary: SynthesisResourceSummary? = null,
)

data class ResourceMonitorUiState(
    val isVisible: Boolean = false,
    val lifecyclePhase: ResourceLifecyclePhase = ResourceLifecyclePhase.STOPPED,
    val activeEngineId: String = "",
    val isSynthesizing: Boolean = false,
    val activeSynthesisSources: List<SynthesisSource> = emptyList(),
    val effectiveBackend: EffectiveBackendInfo = EffectiveBackendInfo(),
    val baselinePssMb: Int? = null,
    val current: ResourceSample = ResourceSample(),
    val history: List<ResourceSample> = emptyList(),
    val currentSynthesisSummary: SynthesisResourceSummary? = null,
    val lastSynthesisSummary: SynthesisResourceSummary? = null,
) {
    val modelLoadDeltaMb: Int?
        get() = baselinePssMb?.let { current.memoryPssMb - it }

    val activeOrLastSynthesis: SynthesisResourceSummary?
        get() = if (isSynthesizing) currentSynthesisSummary ?: lastSynthesisSummary else lastSynthesisSummary

    fun toDiagnosticsSnapshot(): DiagnosticsResourceSnapshot = DiagnosticsResourceSnapshot(
        lifecyclePhase = lifecyclePhase.name,
        isSynthesizing = isSynthesizing,
        activeSynthesisSources = activeSynthesisSources.map { it.name },
        effectiveBackend = effectiveBackend,
        baselinePssMb = baselinePssMb,
        modelLoadDeltaMb = modelLoadDeltaMb,
        current = current,
        lastSynthesisSummary = activeOrLastSynthesis,
    )
}

/**
 * Resolves the effective compute accelerator (NPU / GPU / CPU / Remote / Passthrough)
 * and fallback notes from engine ID, requested launch parameters, and live runtime diagnostics.
 */
object EffectiveBackendResolver {

    fun resolve(
        engineId: String,
        params: EngineLaunchParams?,
        runtimeDiagnostics: String = "",
    ): EffectiveBackendInfo {
        val requested = params?.backend ?: EngineBackend.CPU
        val threads = params?.cpuThreads
        val diag = runtimeDiagnostics.trim()
        val diagUpper = diag.uppercase(Locale.ROOT)
        val diagFirstLine = diag.lineSequence().firstOrNull()?.trim().orEmpty()

        return when (engineId) {
            "mock-pcm" -> EffectiveBackendInfo(
                requestedBackend = requested.name,
                actualAccelerator = AcceleratorKind.MOCK,
                shortBadge = "MOCK",
                displayLabel = "テスト音源 (CPU軽量)",
                configuredThreads = null,
                fallbackNote = null,
                rawDiagnostics = diagFirstLine,
            )

            RemoteIrodoriServerEngine.ENGINE_ID -> EffectiveBackendInfo(
                requestedBackend = requested.name,
                actualAccelerator = AcceleratorKind.REMOTE,
                shortBadge = "REMOTE",
                displayLabel = "リモートサーバー推論",
                configuredThreads = null,
                fallbackNote = null,
                rawDiagnostics = diagFirstLine,
            )

            IrodoriCpuNativeEngine.ENGINE_ID -> {
                val tBadge = threads?.let { "CPU ${it}T" } ?: "CPU"
                EffectiveBackendInfo(
                    requestedBackend = requested.name,
                    actualAccelerator = AcceleratorKind.CPU,
                    shortBadge = tBadge,
                    displayLabel = "CPU (C++ ARM64 i8mm/BF16, ${threads ?: "?"}T)",
                    configuredThreads = threads,
                    fallbackNote = if (requested != EngineBackend.CPU) "${requested.name}非対応→CPU固定" else null,
                    rawDiagnostics = diagFirstLine,
                )
            }

            NeuTtsMiniEngine.ENGINE_ID -> {
                val isAuto = params?.neuTtsAutoThreads ?: true
                val tBadge = if (isAuto) "CPU 自動" else "CPU ${threads ?: 4}T"
                val tLabel = if (isAuto) "自動スレッド" else "${threads ?: 4}T"
                EffectiveBackendInfo(
                    requestedBackend = requested.name,
                    actualAccelerator = AcceleratorKind.CPU,
                    shortBadge = tBadge,
                    displayLabel = "CPU (ggml ARM64 Q8, $tLabel)",
                    configuredThreads = if (isAuto) null else threads,
                    fallbackNote = if (requested != EngineBackend.CPU) "${requested.name}非対応→CPU固定" else null,
                    rawDiagnostics = diagFirstLine,
                )
            }

            ChibiTtsEngine.ENGINE_ID -> EffectiveBackendInfo(
                requestedBackend = requested.name,
                actualAccelerator = AcceleratorKind.CPU,
                shortBadge = "CPU Wasm",
                displayLabel = "CPU (V8 WebAssembly SIMD)",
                configuredThreads = null,
                fallbackNote = if (requested != EngineBackend.CPU) "${requested.name}非対応→CPU固定" else null,
                rawDiagnostics = diagFirstLine,
            )

            SerifuTtsEngine.ENGINE_ID -> EffectiveBackendInfo(
                requestedBackend = requested.name,
                actualAccelerator = AcceleratorKind.CPU,
                shortBadge = threads?.let { "CPU ${it}T" } ?: "CPU",
                displayLabel = "CPU (Serifu ONNX, ${threads ?: "?"}T)",
                configuredThreads = threads,
                fallbackNote = if (requested != EngineBackend.CPU) "${requested.name}非対応→CPU固定" else null,
                rawDiagnostics = diagFirstLine,
            )

            PhononTtsEngine.ENGINE_ID -> {
                val hasNpu = diagUpper.contains("QNN_NPU") || diagUpper.contains("QNN_HTP")
                val hasFallback = diagUpper.contains("FALLBACK") || (!hasNpu && diag.isNotEmpty() && requested != EngineBackend.CPU)
                if (hasNpu) {
                    EffectiveBackendInfo(
                        requestedBackend = requested.name,
                        actualAccelerator = AcceleratorKind.NPU,
                        shortBadge = "NPU",
                        displayLabel = "NPU (Phonon QNN)",
                        configuredThreads = threads,
                        fallbackNote = null,
                        rawDiagnostics = diagFirstLine,
                    )
                } else {
                    EffectiveBackendInfo(
                        requestedBackend = requested.name,
                        actualAccelerator = AcceleratorKind.CPU,
                        shortBadge = threads?.let { "CPU ${it}T" } ?: "CPU",
                        displayLabel = "CPU (ptts_ffi Q8, ${threads ?: "?"}T)",
                        configuredThreads = threads,
                        fallbackNote = if (hasFallback) "${requested.name}→CPUフォールバック" else null,
                        rawDiagnostics = diagFirstLine,
                    )
                }
            }

            GoogleTtsSeedVcEngine.ENGINE_ID -> {
                val vcEnabled = params?.vcFilterEnabled ?: true
                val isPassthrough = !vcEnabled || diagUpper.contains("PASSTHROUGH")
                when {
                    isPassthrough -> EffectiveBackendInfo(
                        requestedBackend = requested.name,
                        actualAccelerator = AcceleratorKind.PASSTHROUGH,
                        shortBadge = "GoogleTTS",
                        displayLabel = "Android標準TTS (VC OFF)",
                        configuredThreads = null,
                        fallbackNote = null,
                        rawDiagnostics = diagFirstLine,
                    )
                    diagUpper.contains("QNN_HTP") -> EffectiveBackendInfo(
                        requestedBackend = requested.name,
                        actualAccelerator = AcceleratorKind.NPU,
                        shortBadge = "NPU+CPU",
                        displayLabel = "NPU (Seed-VC QNN HTP)",
                        configuredThreads = threads,
                        fallbackNote = null,
                        rawDiagnostics = diagFirstLine,
                    )
                    diagUpper.contains("QNN_GPU") || diagUpper.contains("OPENCL") -> EffectiveBackendInfo(
                        requestedBackend = requested.name,
                        actualAccelerator = AcceleratorKind.GPU,
                        shortBadge = "GPU",
                        displayLabel = "GPU (Seed-VC QNN GPU)",
                        configuredThreads = threads,
                        fallbackNote = null,
                        rawDiagnostics = diagFirstLine,
                    )
                    else -> {
                        val fallback = if (diag.isNotEmpty() && requested != EngineBackend.CPU) {
                            "${requested.name}→CPUフォールバック"
                        } else {
                            null
                        }
                        EffectiveBackendInfo(
                            requestedBackend = requested.name,
                            actualAccelerator = AcceleratorKind.CPU,
                            shortBadge = threads?.let { "CPU ${it}T" } ?: "CPU",
                            displayLabel = "CPU (Seed-VC ONNX, ${threads ?: "?"}T)",
                            configuredThreads = threads,
                            fallbackNote = fallback,
                            rawDiagnostics = diagFirstLine,
                        )
                    }
                }
            }

            IrodoriTtsOnnxEngine.ENGINE_ID -> {
                val hasNpu = diagUpper.contains("QNN_HTP") || diagUpper.contains("HTP")
                val hasGpu = diagUpper.contains("QNN_GPU") || diagUpper.contains("OPENCL")
                when {
                    hasNpu -> EffectiveBackendInfo(
                        requestedBackend = requested.name,
                        actualAccelerator = AcceleratorKind.NPU,
                        shortBadge = "NPU",
                        displayLabel = "NPU (ONNX QNN HTP)",
                        configuredThreads = threads,
                        fallbackNote = null,
                        rawDiagnostics = diagFirstLine,
                    )
                    hasGpu -> EffectiveBackendInfo(
                        requestedBackend = requested.name,
                        actualAccelerator = AcceleratorKind.GPU,
                        shortBadge = "GPU",
                        displayLabel = "GPU (ONNX QNN GPU)",
                        configuredThreads = threads,
                        fallbackNote = null,
                        rawDiagnostics = diagFirstLine,
                    )
                    else -> {
                        val accel = if (diag.isEmpty()) {
                            when (requested) {
                                EngineBackend.QNN_HTP -> AcceleratorKind.NPU
                                EngineBackend.OPENCL -> AcceleratorKind.GPU
                                EngineBackend.CPU -> AcceleratorKind.CPU
                            }
                        } else {
                            AcceleratorKind.CPU
                        }
                        val fallback = if (diag.isNotEmpty() && requested != EngineBackend.CPU) {
                            "${requested.name}→CPUフォールバック"
                        } else {
                            null
                        }
                        val badge = when (accel) {
                            AcceleratorKind.NPU -> "NPU"
                            AcceleratorKind.GPU -> "GPU"
                            else -> threads?.let { "CPU ${it}T" } ?: "CPU"
                        }
                        val label = when (accel) {
                            AcceleratorKind.NPU -> "NPU (ONNX QNN HTP 準備中)"
                            AcceleratorKind.GPU -> "GPU (ONNX 準備中)"
                            else -> "CPU (ONNX MLAS/XNNPACK, ${threads ?: "?"}T)"
                        }
                        EffectiveBackendInfo(
                            requestedBackend = requested.name,
                            actualAccelerator = accel,
                            shortBadge = badge,
                            displayLabel = label,
                            configuredThreads = threads,
                            fallbackNote = fallback,
                            rawDiagnostics = diagFirstLine,
                        )
                    }
                }
            }

            else -> {
                val accel = when (requested) {
                    EngineBackend.QNN_HTP -> AcceleratorKind.NPU
                    EngineBackend.OPENCL -> AcceleratorKind.GPU
                    EngineBackend.CPU -> AcceleratorKind.CPU
                }
                EffectiveBackendInfo(
                    requestedBackend = requested.name,
                    actualAccelerator = accel,
                    shortBadge = if (accel == AcceleratorKind.CPU && threads != null) "CPU ${threads}T" else accel.label,
                    displayLabel = "${accel.label} (${engineId.ifBlank { "未選択" }})",
                    configuredThreads = threads,
                    fallbackNote = null,
                    rawDiagnostics = diagFirstLine,
                )
            }
        }
    }
}

object ResourceFormatters {

    fun formatMemoryMb(mb: Int): String {
        val safe = mb.coerceAtLeast(0)
        return if (safe >= 1024) {
            String.format(Locale.US, "%.2fGB", safe / 1024.0)
        } else {
            "${safe}MB"
        }
    }

    fun formatDeltaMb(deltaMb: Int): String {
        val sign = if (deltaMb >= 0) "+" else "-"
        val absVal = abs(deltaMb)
        return if (absVal >= 1024) {
            String.format(Locale.US, "%s%.2fGB", sign, absVal / 1024.0)
        } else {
            "$sign${absVal}MB"
        }
    }

    fun formatTempC(tempC: Float?): String =
        tempC?.let { String.format(Locale.US, "%.1f°C", it) } ?: "-"

    fun formatPowerW(watts: Float?, isCharging: Boolean = false): String {
        if (watts == null) return "-"
        val formatted = String.format(Locale.US, "%.1fW", watts)
        return if (isCharging) "$formatted⚡" else formatted
    }

    fun formatHeadroom(headroom: Float?): String =
        headroom?.let { String.format(Locale.US, "%.2f", it) } ?: "-"

    fun formatNotificationContent(
        endpointSummary: String,
        state: ResourceMonitorUiState,
    ): String {
        val sample = state.current
        val prefix = if (state.isSynthesizing) "[生成中] " else ""
        val cpu = String.format(Locale.US, "CPU %d%%", sample.appCpuPercent.roundToInt())
        val ramBase = formatMemoryMb(sample.memoryPssMb)
        val ramDelta = state.modelLoadDeltaMb?.let { " (${formatDeltaMb(it)})" }.orEmpty()
        val temp = sample.batteryTempC?.let { " | ${formatTempC(it)} ${sample.thermalState}" }
            ?: " | ${sample.thermalState}"
        val backend = state.effectiveBackend.shortBadge.takeIf { it.isNotBlank() }?.let { " [$it]" }.orEmpty()
        return "$prefix$endpointSummary$backend | $cpu | RAM $ramBase$ramDelta$temp"
    }

    fun summarizeSamples(
        samples: List<ResourceSample>,
        source: String,
        engineId: String,
        startedAtMs: Long,
        endedAtMs: Long,
        inProgress: Boolean,
        backend: EffectiveBackendInfo,
    ): SynthesisResourceSummary {
        val durationMs = (endedAtMs - startedAtMs).coerceAtLeast(0L)
        if (samples.isEmpty()) {
            return SynthesisResourceSummary(
                source = source,
                engineId = engineId,
                startedAtMs = startedAtMs,
                durationMs = durationMs,
                inProgress = inProgress,
                effectiveBackendBadge = backend.shortBadge,
                effectiveBackendLabel = backend.displayLabel,
                fallbackNote = backend.fallbackNote,
            )
        }
        val first = samples.first()
        val last = samples.last()
        val peakCpu = samples.maxOf { it.appCpuPercent }
        val avgCpu = samples.map { it.appCpuPercent.toDouble() }.average().toFloat()
        val peakCores = samples.maxOf { it.activeCores }
        val peakThreads = samples.maxOf { it.threadCount }
        val peakPss = samples.maxOf { it.memoryPssMb }
        val peakNativePss = samples.maxOf { it.nativePssMb }
        val temps = samples.mapNotNull { it.batteryTempC }
        val powers = samples.mapNotNull { it.powerWatts }
        val headrooms = samples.mapNotNull { it.thermalHeadroom }

        return SynthesisResourceSummary(
            source = source,
            engineId = engineId,
            startedAtMs = startedAtMs,
            durationMs = durationMs,
            inProgress = inProgress,
            effectiveBackendBadge = backend.shortBadge,
            effectiveBackendLabel = backend.displayLabel,
            fallbackNote = backend.fallbackNote,
            peakCpuPercent = peakCpu,
            avgCpuPercent = avgCpu,
            peakActiveCores = peakCores,
            peakThreadCount = peakThreads,
            startPssMb = first.memoryPssMb,
            peakPssMb = peakPss,
            deltaPssMb = peakPss - first.memoryPssMb,
            peakNativePssMb = peakNativePss,
            startTempC = temps.firstOrNull(),
            peakTempC = temps.maxOrNull(),
            thermalState = last.thermalState,
            thermalHeadroom = headrooms.maxOrNull(),
            peakPowerWatts = powers.maxOrNull(),
            sampleCount = samples.size,
        )
    }

    fun downsamplePoints(
        points: List<RunResourcePoint>,
        maxPoints: Int = 120,
    ): List<RunResourcePoint> {
        if (points.size <= maxPoints || maxPoints < 2) return points
        val result = ArrayList<RunResourcePoint>(maxPoints)
        val step = (points.size - 1).toDouble() / (maxPoints - 1).toDouble()
        for (i in 0 until maxPoints) {
            val idx = (i * step).roundToInt().coerceIn(0, points.lastIndex)
            result.add(points[idx])
        }
        return result
    }
}
