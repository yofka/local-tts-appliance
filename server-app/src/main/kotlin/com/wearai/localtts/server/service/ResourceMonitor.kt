package com.wearai.localtts.server.service

import android.content.Context
import com.wearai.localtts.server.engine.EngineLaunchParams
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicLong

/**
 * Active per-run resource recording handle returned by [ResourceMonitor.beginRunCapture].
 */
interface RunResourceCaptureSession {
    fun finish(engineIdOverride: String? = null): RunResourceProfile?
}

/**
 * Listener wired into [com.wearai.localtts.server.systemtts.SharedTtsEngineHost] so on-demand
 * System TTS loads and syntheses are reflected in [ResourceMonitor] without tight coupling.
 */
interface SystemTtsResourceListener {
    fun onSystemTtsLoading(params: EngineLaunchParams)
    fun onSystemTtsReadyOnDemand(engineId: String, params: EngineLaunchParams, diagnostics: String)
    fun onSystemTtsReleased()
    fun onSystemTtsSynthesisStateChanged(active: Boolean, engineId: String, uttId: String)
}

/**
 * Centralized adaptive resource monitor across:
 *  - WebSocket server lifecycle ([TtsForegroundService])
 *  - WebSocket synthesis ([com.wearai.localtts.server.net.SynthesisScheduler])
 *  - Android System TTS on-demand lifecycle & synthesis ([com.wearai.localtts.server.systemtts.SharedTtsEngineHost])
 *  - In-app loopback test runs ([com.wearai.localtts.server.client.LoopbackTtsTester])
 *
 * Sampling cadence adapts automatically:
 *  - Stopped & idle: polling stopped (0 overhead)
 *  - Running / warm idle: 1,000 ms
 *  - Server/engine starting or actively synthesizing: 250 ms + immediate start/end samples
 */
class ResourceMonitor(
    private val sampler: ResourceSampler,
    private val scope: CoroutineScope = CoroutineScope(SupervisorJob() + Dispatchers.IO),
    private val idleIntervalMs: Long = DEFAULT_IDLE_INTERVAL_MS,
    private val fastIntervalMs: Long = DEFAULT_FAST_INTERVAL_MS,
    private val historyWindowMs: Long = DEFAULT_HISTORY_WINDOW_MS,
    private val maxHistorySamples: Int = DEFAULT_MAX_HISTORY_SAMPLES,
    private val nowMsProvider: () -> Long = { System.currentTimeMillis() },
) : SystemTtsResourceListener {

    private data class ActiveSynthesisToken(
        val source: SynthesisSource,
        val engineId: String,
        val uttId: String,
        val startedAtMs: Long,
    )

    private class MutableRunCapture(
        val id: Long,
        val startedAtMs: Long,
        val samples: MutableList<ResourceSample> = mutableListOf(),
    )

    private val lock = Any()
    private val captureIdGen = AtomicLong(0L)

    private var serverPhase: ResourceLifecyclePhase = ResourceLifecyclePhase.STOPPED
    private var serverEngineId: String = ""
    private var serverParams: EngineLaunchParams? = null
    private var serverDiagnostics: String = ""

    private var systemTtsPhase: ResourceLifecyclePhase = ResourceLifecyclePhase.STOPPED
    private var systemEngineId: String = ""
    private var systemParams: EngineLaunchParams? = null
    private var systemDiagnostics: String = ""

    private var baselinePssMb: Int? = null
    private val activeSyntheses = LinkedHashMap<String, ActiveSynthesisToken>()
    private val rollingHistory = ArrayDeque<ResourceSample>()
    private val activeRunCaptures = LinkedHashMap<Long, MutableRunCapture>()

    private var currentSynthSamples = mutableListOf<ResourceSample>()
    private var currentSynthStartedAtMs: Long = 0L
    private var currentSynthSource: SynthesisSource = SynthesisSource.WEBSOCKET
    private var currentSynthEngineId: String = ""
    private var lastSynthesisSummary: SynthesisResourceSummary? = null

    private var pollingJob: Job? = null

    private val _state = MutableStateFlow(ResourceMonitorUiState())
    val state: StateFlow<ResourceMonitorUiState> = _state.asStateFlow()

    // --- WebSocket Server Lifecycle ---

    fun onServerStarting(params: EngineLaunchParams) {
        val baselineSample = runCatching { sampler.sample(isSynthesizing = false) }.getOrNull()
        synchronized(lock) {
            val wasCompletelyStopped = (effectivePhaseLocked() == ResourceLifecyclePhase.STOPPED)
            if (wasCompletelyStopped || baselinePssMb == null) {
                baselinePssMb = baselineSample?.memoryPssMb
                rollingHistory.clear()
            }
            serverPhase = ResourceLifecyclePhase.SERVER_STARTING
            serverEngineId = params.engineId
            serverParams = params
            serverDiagnostics = ""
            if (baselineSample != null) {
                recordSampleLocked(baselineSample)
            }
            publishStateLocked()
            ensurePollingLocked()
        }
    }

    fun onServerRunning(
        engineId: String,
        params: EngineLaunchParams,
        diagnostics: String,
    ) {
        val sample = runCatching { sampler.sample(isSynthesizing = isSynthesizingNow()) }.getOrNull()
        synchronized(lock) {
            serverPhase = ResourceLifecyclePhase.SERVER_RUNNING
            serverEngineId = engineId
            serverParams = params
            serverDiagnostics = diagnostics
            if (sample != null) {
                recordSampleLocked(sample)
            }
            publishStateLocked()
            ensurePollingLocked()
        }
    }

    fun updateServerDiagnostics(diagnostics: String) {
        synchronized(lock) {
            if (serverDiagnostics == diagnostics) return
            serverDiagnostics = diagnostics
            publishStateLocked()
        }
    }

    fun onServerStopped() {
        synchronized(lock) {
            serverPhase = ResourceLifecyclePhase.STOPPED
            serverEngineId = ""
            serverParams = null
            serverDiagnostics = ""
            activeSyntheses.entries.removeAll { it.value.source == SynthesisSource.WEBSOCKET }
            if (activeSyntheses.isEmpty() && currentSynthSamples.isNotEmpty()) {
                finalizeCurrentSynthesisLocked(nowMsProvider())
            }
            if (effectivePhaseLocked() == ResourceLifecyclePhase.STOPPED && activeSyntheses.isEmpty()) {
                stopPollingLocked()
                baselinePssMb = null
                rollingHistory.clear()
            }
            publishStateLocked()
        }
    }

    // --- System TTS On-Demand Lifecycle ---

    override fun onSystemTtsLoading(params: EngineLaunchParams) {
        val baselineSample = runCatching { sampler.sample(isSynthesizing = false) }.getOrNull()
        synchronized(lock) {
            if (effectivePhaseLocked() == ResourceLifecyclePhase.STOPPED && baselinePssMb == null) {
                baselinePssMb = baselineSample?.memoryPssMb
                rollingHistory.clear()
            }
            systemTtsPhase = ResourceLifecyclePhase.SYSTEM_TTS_LOADING
            systemEngineId = params.engineId
            systemParams = params
            systemDiagnostics = ""
            if (baselineSample != null) {
                recordSampleLocked(baselineSample)
            }
            publishStateLocked()
            ensurePollingLocked()
        }
    }

    override fun onSystemTtsReadyOnDemand(
        engineId: String,
        params: EngineLaunchParams,
        diagnostics: String,
    ) {
        val sample = runCatching { sampler.sample(isSynthesizing = isSynthesizingNow()) }.getOrNull()
        synchronized(lock) {
            systemTtsPhase = ResourceLifecyclePhase.SYSTEM_TTS_ONDEMAND
            systemEngineId = engineId
            systemParams = params
            systemDiagnostics = diagnostics
            if (sample != null) {
                recordSampleLocked(sample)
            }
            publishStateLocked()
            ensurePollingLocked()
        }
    }

    override fun onSystemTtsReleased() {
        synchronized(lock) {
            systemTtsPhase = ResourceLifecyclePhase.STOPPED
            systemEngineId = ""
            systemParams = null
            systemDiagnostics = ""
            activeSyntheses.entries.removeAll { it.value.source == SynthesisSource.SYSTEM_TTS }
            if (activeSyntheses.isEmpty() && currentSynthSamples.isNotEmpty()) {
                finalizeCurrentSynthesisLocked(nowMsProvider())
            }
            if (effectivePhaseLocked() == ResourceLifecyclePhase.STOPPED && activeSyntheses.isEmpty()) {
                stopPollingLocked()
                baselinePssMb = null
                rollingHistory.clear()
            }
            publishStateLocked()
        }
    }

    override fun onSystemTtsSynthesisStateChanged(active: Boolean, engineId: String, uttId: String) {
        setSynthesisActive(
            source = SynthesisSource.SYSTEM_TTS,
            active = active,
            engineId = engineId,
            uttId = uttId,
        )
    }

    // --- Synthesis Activity Tracking (WebSocket / System TTS / Loopback) ---

    fun setSynthesisActive(
        source: SynthesisSource,
        active: Boolean,
        engineId: String = "",
        uttId: String = "",
    ) {
        val key = "${source.name}:${uttId.ifBlank { "default" }}"
        val immediateSample = runCatching { sampler.sample(isSynthesizing = active) }.getOrNull()
        synchronized(lock) {
            val now = immediateSample?.timestampMs?.takeIf { it > 0L } ?: nowMsProvider()
            if (active) {
                val wasIdle = activeSyntheses.isEmpty()
                val resolvedEngine = engineId.ifBlank { effectiveEngineIdLocked() }
                activeSyntheses[key] = ActiveSynthesisToken(
                    source = source,
                    engineId = resolvedEngine,
                    uttId = uttId,
                    startedAtMs = now,
                )
                if (wasIdle) {
                    currentSynthSamples = mutableListOf()
                    currentSynthStartedAtMs = now
                    currentSynthSource = source
                    currentSynthEngineId = resolvedEngine
                }
                if (immediateSample != null) {
                    recordSampleLocked(immediateSample.copy(isSynthesizing = true))
                }
                ensurePollingLocked()
            } else {
                if (immediateSample != null && activeSyntheses.isNotEmpty()) {
                    recordSampleLocked(immediateSample.copy(isSynthesizing = true))
                }
                activeSyntheses.remove(key)
                if (activeSyntheses.isEmpty() && currentSynthSamples.isNotEmpty()) {
                    finalizeCurrentSynthesisLocked(now)
                }
                if (effectivePhaseLocked() == ResourceLifecyclePhase.STOPPED && activeSyntheses.isEmpty()) {
                    stopPollingLocked()
                }
            }
            publishStateLocked()
        }
    }

    // --- Per-Run Capture for LoopbackTtsTester ---

    fun beginRunCapture(uttId: String = "loopback"): RunResourceCaptureSession {
        val captureId = captureIdGen.incrementAndGet()
        val tokenKey = "run-$captureId-$uttId"
        val startSample = runCatching { sampler.sample(isSynthesizing = true) }.getOrNull()
        val startedAt = startSample?.timestampMs?.takeIf { it > 0L } ?: nowMsProvider()

        synchronized(lock) {
            val capture = MutableRunCapture(id = captureId, startedAtMs = startedAt)
            activeRunCaptures[captureId] = capture
            val wasIdle = activeSyntheses.isEmpty()
            val resolvedEngine = effectiveEngineIdLocked()
            activeSyntheses["${SynthesisSource.LOOPBACK.name}:$tokenKey"] = ActiveSynthesisToken(
                source = SynthesisSource.LOOPBACK,
                engineId = resolvedEngine,
                uttId = tokenKey,
                startedAtMs = startedAt,
            )
            if (wasIdle) {
                currentSynthSamples = mutableListOf()
                currentSynthStartedAtMs = startedAt
                currentSynthSource = SynthesisSource.LOOPBACK
                currentSynthEngineId = resolvedEngine
            }
            if (startSample != null) {
                recordSampleLocked(startSample.copy(isSynthesizing = true))
            }
            ensurePollingLocked()
            publishStateLocked()
        }

        return object : RunResourceCaptureSession {
            @Volatile
            private var finished = false

            override fun finish(engineIdOverride: String?): RunResourceProfile? {
                if (finished) return null
                finished = true
                val endSample = runCatching { sampler.sample(isSynthesizing = true) }.getOrNull()
                return synchronized(lock) {
                    val now = endSample?.timestampMs?.takeIf { it > 0L } ?: nowMsProvider()
                    if (endSample != null) {
                        recordSampleLocked(endSample.copy(isSynthesizing = true))
                    }
                    val capture = activeRunCaptures.remove(captureId)
                    activeSyntheses.remove("${SynthesisSource.LOOPBACK.name}:$tokenKey")
                    if (activeSyntheses.isEmpty() && currentSynthSamples.isNotEmpty()) {
                        finalizeCurrentSynthesisLocked(now)
                    }
                    if (effectivePhaseLocked() == ResourceLifecyclePhase.STOPPED && activeSyntheses.isEmpty()) {
                        stopPollingLocked()
                    }
                    val engineId = engineIdOverride?.takeIf { it.isNotBlank() } ?: effectiveEngineIdLocked()
                    val backend = effectiveBackendLocked()
                    publishStateLocked()

                    if (capture == null || capture.samples.isEmpty()) {
                        null
                    } else {
                        val summary = ResourceFormatters.summarizeSamples(
                            samples = capture.samples,
                            source = SynthesisSource.LOOPBACK.label,
                            engineId = engineId,
                            startedAtMs = capture.startedAtMs,
                            endedAtMs = now,
                            inProgress = false,
                            backend = backend,
                        )
                        val rawPoints = capture.samples.map { s ->
                            RunResourcePoint(
                                offsetMs = (s.timestampMs - capture.startedAtMs).coerceAtLeast(0L),
                                cpuPercent = s.appCpuPercent,
                                pssMb = s.memoryPssMb,
                                tempC = s.batteryTempC,
                                powerWatts = s.powerWatts,
                            )
                        }
                        RunResourceProfile(
                            summary = summary,
                            points = ResourceFormatters.downsamplePoints(rawPoints, maxPoints = 120),
                        )
                    }
                }
            }
        }
    }

    /**
     * Triggers one immediate sample (useful in tests and on explicit diagnostics queries).
     */
    fun sampleNow(): ResourceSample {
        val synth = isSynthesizingNow()
        val sample = sampler.sample(isSynthesizing = synth)
        synchronized(lock) {
            recordSampleLocked(sample)
            publishStateLocked()
        }
        return sample
    }

    fun close() {
        synchronized(lock) {
            stopPollingLocked()
            activeRunCaptures.clear()
            activeSyntheses.clear()
        }
        scope.cancel()
    }

    // --- Internal Helpers ---

    private fun isSynthesizingNow(): Boolean = synchronized(lock) { activeSyntheses.isNotEmpty() }

    private fun effectivePhaseLocked(): ResourceLifecyclePhase = when {
        serverPhase != ResourceLifecyclePhase.STOPPED -> serverPhase
        systemTtsPhase != ResourceLifecyclePhase.STOPPED -> systemTtsPhase
        else -> ResourceLifecyclePhase.STOPPED
    }

    private fun effectiveEngineIdLocked(): String = when {
        serverPhase != ResourceLifecyclePhase.STOPPED -> serverEngineId
        systemTtsPhase != ResourceLifecyclePhase.STOPPED -> systemEngineId
        else -> activeSyntheses.values.lastOrNull()?.engineId.orEmpty()
    }

    private fun effectiveBackendLocked(): EffectiveBackendInfo = when {
        serverPhase != ResourceLifecyclePhase.STOPPED -> EffectiveBackendResolver.resolve(
            engineId = serverEngineId,
            params = serverParams,
            runtimeDiagnostics = serverDiagnostics,
        )
        systemTtsPhase != ResourceLifecyclePhase.STOPPED -> EffectiveBackendResolver.resolve(
            engineId = systemEngineId,
            params = systemParams,
            runtimeDiagnostics = systemDiagnostics,
        )
        else -> EffectiveBackendResolver.resolve(
            engineId = effectiveEngineIdLocked(),
            params = null,
            runtimeDiagnostics = "",
        )
    }

    private fun isFastCadenceLocked(): Boolean {
        val phase = effectivePhaseLocked()
        return activeSyntheses.isNotEmpty() ||
            phase == ResourceLifecyclePhase.SERVER_STARTING ||
            phase == ResourceLifecyclePhase.SYSTEM_TTS_LOADING
    }

    private fun recordSampleLocked(sample: ResourceSample) {
        val effectiveSample = if (sample.timestampMs > 0L) sample else sample.copy(timestampMs = nowMsProvider())
        rollingHistory.addLast(effectiveSample)
        val cutoff = effectiveSample.timestampMs - historyWindowMs
        while (rollingHistory.size > maxHistorySamples ||
            (rollingHistory.size > 1 && rollingHistory.first().timestampMs < cutoff)
        ) {
            rollingHistory.removeFirst()
        }
        if (activeSyntheses.isNotEmpty()) {
            currentSynthSamples.add(effectiveSample)
        }
        for (capture in activeRunCaptures.values) {
            capture.samples.add(effectiveSample)
        }
    }

    private fun finalizeCurrentSynthesisLocked(endedAtMs: Long) {
        val backend = effectiveBackendLocked()
        lastSynthesisSummary = ResourceFormatters.summarizeSamples(
            samples = currentSynthSamples,
            source = currentSynthSource.label,
            engineId = currentSynthEngineId.ifBlank { effectiveEngineIdLocked() },
            startedAtMs = currentSynthStartedAtMs,
            endedAtMs = endedAtMs,
            inProgress = false,
            backend = backend,
        )
        currentSynthSamples = mutableListOf()
    }

    private fun publishStateLocked() {
        val phase = effectivePhaseLocked()
        val synthActive = activeSyntheses.isNotEmpty()
        val visible = phase != ResourceLifecyclePhase.STOPPED || synthActive
        val backend = effectiveBackendLocked()
        val latest = rollingHistory.lastOrNull() ?: ResourceSample()
        val liveSummary = if (synthActive && currentSynthSamples.isNotEmpty()) {
            ResourceFormatters.summarizeSamples(
                samples = currentSynthSamples,
                source = currentSynthSource.label,
                engineId = currentSynthEngineId.ifBlank { effectiveEngineIdLocked() },
                startedAtMs = currentSynthStartedAtMs,
                endedAtMs = latest.timestampMs.takeIf { it > 0L } ?: nowMsProvider(),
                inProgress = true,
                backend = backend,
            )
        } else {
            null
        }
        _state.value = ResourceMonitorUiState(
            isVisible = visible,
            lifecyclePhase = phase,
            activeEngineId = effectiveEngineIdLocked(),
            isSynthesizing = synthActive,
            activeSynthesisSources = activeSyntheses.values.map { it.source }.distinct(),
            effectiveBackend = backend,
            baselinePssMb = baselinePssMb,
            current = latest,
            history = rollingHistory.toList(),
            currentSynthesisSummary = liveSummary,
            lastSynthesisSummary = lastSynthesisSummary,
        )
    }

    private fun ensurePollingLocked() {
        if (pollingJob?.isActive == true) return
        pollingJob = scope.launch {
            while (isActive) {
                val (shouldContinue, intervalMs) = synchronized(lock) {
                    val visible = effectivePhaseLocked() != ResourceLifecyclePhase.STOPPED || activeSyntheses.isNotEmpty()
                    val fast = isFastCadenceLocked()
                    visible to (if (fast) fastIntervalMs else idleIntervalMs)
                }
                if (!shouldContinue) break
                delay(intervalMs)
                val stillVisible = synchronized(lock) {
                    effectivePhaseLocked() != ResourceLifecyclePhase.STOPPED || activeSyntheses.isNotEmpty()
                }
                if (!stillVisible) break
                runCatching { sampleNow() }
            }
        }
    }

    private fun stopPollingLocked() {
        pollingJob?.cancel()
        pollingJob = null
    }

    companion object {
        const val DEFAULT_IDLE_INTERVAL_MS = 1_000L
        const val DEFAULT_FAST_INTERVAL_MS = 250L
        const val DEFAULT_HISTORY_WINDOW_MS = 60_000L
        const val DEFAULT_MAX_HISTORY_SAMPLES = 240

        @Volatile
        private var singleton: ResourceMonitor? = null

        fun getInstance(context: Context): ResourceMonitor {
            val existing = singleton
            if (existing != null) return existing
            return synchronized(this) {
                singleton ?: ResourceMonitor(
                    sampler = ThermalMemoryWatchdog(context.applicationContext),
                ).also { singleton = it }
            }
        }
    }
}
