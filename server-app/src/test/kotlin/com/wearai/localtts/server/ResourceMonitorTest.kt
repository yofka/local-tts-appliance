package com.wearai.localtts.server

import com.wearai.localtts.server.client.AudioHistoryStore
import com.wearai.localtts.server.client.PlaybackDeliveryMode
import com.wearai.localtts.server.client.TtsTestRunRecord
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.RemoteIrodoriServerEngine
import com.wearai.localtts.server.net.DeviceTelemetrySnapshot
import com.wearai.localtts.server.service.AcceleratorKind
import com.wearai.localtts.server.service.EffectiveBackendResolver
import com.wearai.localtts.server.service.ResourceFormatters
import com.wearai.localtts.server.service.ResourceLifecyclePhase
import com.wearai.localtts.server.service.ResourceMonitor
import com.wearai.localtts.server.service.ResourceSample
import com.wearai.localtts.server.service.ResourceSampler
import com.wearai.localtts.server.service.RunResourcePoint
import com.wearai.localtts.server.service.ServerPendingAction
import com.wearai.localtts.server.service.SynthesisSource
import com.wearai.localtts.server.service.ThermalMemoryWatchdog
import com.wearai.localtts.server.ui.shouldShowServerStartedSnackbar
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class ResourceMonitorTest {

    private class ScriptedSampler(
        private val queue: ArrayDeque<ResourceSample>,
    ) : ResourceSampler {
        var last: ResourceSample = ResourceSample(timestampMs = 1_000L)

        override fun sample(isSynthesizing: Boolean): ResourceSample {
            val next = if (queue.isNotEmpty()) queue.removeFirst() else last
            last = next.copy(isSynthesizing = isSynthesizing)
            return last
        }

        override fun snapshot(): DeviceTelemetrySnapshot = DeviceTelemetrySnapshot(
            thermalState = last.thermalState,
            memoryPssMb = last.memoryPssMb,
            resourceSample = last,
        )
    }

    @Test
    fun effectiveBackendResolverDetectsNpuGpuCpuAndFallbacks() {
        // Irodori ONNX running on QNN HTP
        val onnxNpu = EffectiveBackendResolver.resolve(
            engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
            params = EngineLaunchParams(engineId = IrodoriTtsOnnxEngine.ENGINE_ID, backend = EngineBackend.QNN_HTP, cpuThreads = 8),
            runtimeDiagnostics = "Irodori=QNN_HTP | dit=QNN_HTP",
        )
        assertEquals(AcceleratorKind.NPU, onnxNpu.actualAccelerator)
        assertEquals("NPU", onnxNpu.shortBadge)
        assertNull(onnxNpu.fallbackNote)

        // Irodori ONNX requested QNN HTP but fell back to CPU
        val onnxFallback = EffectiveBackendResolver.resolve(
            engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
            params = EngineLaunchParams(engineId = IrodoriTtsOnnxEngine.ENGINE_ID, backend = EngineBackend.QNN_HTP, cpuThreads = 8),
            runtimeDiagnostics = "Irodori=CPU_MLAS+XNNPACK (threads=8)",
        )
        assertEquals(AcceleratorKind.CPU, onnxFallback.actualAccelerator)
        assertEquals("CPU 8T", onnxFallback.shortBadge)
        assertNotNull(onnxFallback.fallbackNote)

        // NeuTTS Mini 1 requested NPU -> reports CPU fixed note
        val neuTts = EffectiveBackendResolver.resolve(
            engineId = NeuTtsMiniEngine.ENGINE_ID,
            params = EngineLaunchParams(
                engineId = NeuTtsMiniEngine.ENGINE_ID,
                backend = EngineBackend.QNN_HTP,
                neuTtsAutoThreads = true,
            ),
            runtimeDiagnostics = "NeuTTS-Mini-1 v1 (ggml CPU,auto)",
        )
        assertEquals(AcceleratorKind.CPU, neuTts.actualAccelerator)
        assertEquals("CPU 自動", neuTts.shortBadge)
        assertNotNull(neuTts.fallbackNote)

        // Seed-VC passthrough
        val seedVcRaw = EffectiveBackendResolver.resolve(
            engineId = GoogleTtsSeedVcEngine.ENGINE_ID,
            params = EngineLaunchParams(
                engineId = GoogleTtsSeedVcEngine.ENGINE_ID,
                backend = EngineBackend.QNN_HTP,
                vcFilterEnabled = false,
            ),
            runtimeDiagnostics = "Guide=GoogleTTS | PASSTHROUGH",
        )
        assertEquals(AcceleratorKind.PASSTHROUGH, seedVcRaw.actualAccelerator)
        assertEquals("GoogleTTS", seedVcRaw.shortBadge)
        assertNull(seedVcRaw.fallbackNote)

        // Phonon NPU vs CPU fallback
        val phononNpu = EffectiveBackendResolver.resolve(
            engineId = PhononTtsEngine.ENGINE_ID,
            params = EngineLaunchParams(engineId = PhononTtsEngine.ENGINE_ID, backend = EngineBackend.QNN_HTP),
            runtimeDiagnostics = "Phonon=QNN_NPU (ai.gradium.phonon) | 24000Hz",
        )
        assertEquals(AcceleratorKind.NPU, phononNpu.actualAccelerator)

        // irodori-cpu & chibi & remote
        assertEquals(
            "CPU 6T",
            EffectiveBackendResolver.resolve(
                IrodoriCpuNativeEngine.ENGINE_ID,
                EngineLaunchParams(engineId = IrodoriCpuNativeEngine.ENGINE_ID, backend = EngineBackend.CPU, cpuThreads = 6),
            ).shortBadge,
        )
        assertEquals(
            "CPU Wasm",
            EffectiveBackendResolver.resolve(
                ChibiTtsEngine.ENGINE_ID,
                EngineLaunchParams(engineId = ChibiTtsEngine.ENGINE_ID, backend = EngineBackend.CPU),
            ).shortBadge,
        )
        assertEquals(
            AcceleratorKind.REMOTE,
            EffectiveBackendResolver.resolve(
                RemoteIrodoriServerEngine.ENGINE_ID,
                EngineLaunchParams(engineId = RemoteIrodoriServerEngine.ENGINE_ID),
            ).actualAccelerator,
        )
    }

    @Test
    fun resourceMonitorTracksLifecycleBaselineDeltaAndRunCapturePeaks() {
        var clock = 1_000L
        val samples = ArrayDeque(
            listOf(
                // 1) Baseline before server start
                ResourceSample(timestampMs = 1_000L, appCpuPercent = 2f, activeCores = 0.16f, cpuCoreCount = 8, threadCount = 24, memoryPssMb = 180, nativePssMb = 60, batteryTempC = 32.0f, powerWatts = 1.1f),
                // 2) Server running after model load (+620MB)
                ResourceSample(timestampMs = 2_000L, appCpuPercent = 5f, activeCores = 0.4f, cpuCoreCount = 8, threadCount = 34, memoryPssMb = 800, nativePssMb = 580, batteryTempC = 33.2f, powerWatts = 1.4f),
                // 3) Run capture start
                ResourceSample(timestampMs = 3_000L, appCpuPercent = 20f, activeCores = 1.6f, cpuCoreCount = 8, threadCount = 42, memoryPssMb = 810, nativePssMb = 590, batteryTempC = 33.5f, powerWatts = 3.0f),
                // 4) Mid-synthesis peak
                ResourceSample(timestampMs = 3_250L, appCpuPercent = 82f, activeCores = 6.56f, cpuCoreCount = 8, threadCount = 48, memoryPssMb = 885, nativePssMb = 650, batteryTempC = 34.4f, powerWatts = 6.2f, thermalState = "LIGHT"),
                // 5) Run capture end
                ResourceSample(timestampMs = 3_500L, appCpuPercent = 48f, activeCores = 3.84f, cpuCoreCount = 8, threadCount = 44, memoryPssMb = 840, nativePssMb = 610, batteryTempC = 34.1f, powerWatts = 4.1f, thermalState = "LIGHT"),
            ),
        )
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val monitor = ResourceMonitor(
            sampler = ScriptedSampler(samples),
            scope = scope,
            idleIntervalMs = 60_000L,
            fastIntervalMs = 60_000L,
            nowMsProvider = { clock },
        )

        try {
            assertFalse(monitor.state.value.isVisible)
            assertEquals(ResourceLifecyclePhase.STOPPED, monitor.state.value.lifecyclePhase)

            val params = EngineLaunchParams(
                engineId = IrodoriCpuNativeEngine.ENGINE_ID,
                backend = EngineBackend.CPU,
                cpuThreads = 8,
            )
            monitor.onServerStarting(params)
            assertTrue(monitor.state.value.isVisible)
            assertEquals(ResourceLifecyclePhase.SERVER_STARTING, monitor.state.value.lifecyclePhase)
            assertEquals(180, monitor.state.value.baselinePssMb)

            clock = 2_000L
            monitor.onServerRunning(
                engineId = IrodoriCpuNativeEngine.ENGINE_ID,
                params = params,
                diagnostics = "irodori-cpu int8 8T",
            )
            assertEquals(ResourceLifecyclePhase.SERVER_RUNNING, monitor.state.value.lifecyclePhase)
            assertEquals(620, monitor.state.value.modelLoadDeltaMb)

            // Begin run capture -> simulate one mid-run sample -> finish
            clock = 3_000L
            val session = monitor.beginRunCapture("utt-1")
            assertTrue(monitor.state.value.isSynthesizing)
            assertTrue(monitor.state.value.activeSynthesisSources.contains(SynthesisSource.LOOPBACK))

            clock = 3_250L
            monitor.sampleNow()
            assertEquals(82f, monitor.state.value.currentSynthesisSummary!!.peakCpuPercent, 0.01f)

            clock = 3_500L
            val profile = session.finish(engineIdOverride = IrodoriCpuNativeEngine.ENGINE_ID)
            assertNotNull(profile)
            assertFalse(monitor.state.value.isSynthesizing)
            assertEquals(3, profile!!.points.size)
            assertEquals(0L, profile.points.first().offsetMs)
            assertEquals(500L, profile.points.last().offsetMs)
            assertEquals(82f, profile.summary.peakCpuPercent, 0.01f)
            assertEquals(50f, profile.summary.avgCpuPercent, 0.01f)
            assertEquals(810, profile.summary.startPssMb)
            assertEquals(885, profile.summary.peakPssMb)
            assertEquals(75, profile.summary.deltaPssMb)
            assertEquals(650, profile.summary.peakNativePssMb)
            assertEquals(48, profile.summary.peakThreadCount)
            assertEquals(34.4f, profile.summary.peakTempC!!, 0.01f)
            assertEquals(6.2f, profile.summary.peakPowerWatts!!, 0.01f)
            assertEquals("CPU 8T", profile.summary.effectiveBackendBadge)

            // Notification content formatting
            val notif = ResourceFormatters.formatNotificationContent("ws://192.168.1.2:8765/v1/tts/stream", monitor.state.value)
            assertTrue(notif.contains("CPU 48%"))
            assertTrue(notif.contains("RAM 840MB (+660MB)"))
            assertTrue(notif.contains("[CPU 8T]"))

            // Stop server -> hidden again
            monitor.onServerStopped()
            assertFalse(monitor.state.value.isVisible)
            assertNull(monitor.state.value.baselinePssMb)
            // Last synthesis summary remains inspectable in profiler tab
            assertNotNull(monitor.state.value.lastSynthesisSummary)
        } finally {
            monitor.close()
            scope.cancel()
        }
    }

    @Test
    fun systemTtsOnDemandKeepsMonitorVisibleWhenServerStopped() {
        val samples = ArrayDeque(
            listOf(
                ResourceSample(timestampMs = 1_000L, memoryPssMb = 150),
                ResourceSample(timestampMs = 2_000L, memoryPssMb = 420),
            ),
        )
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.Unconfined)
        val monitor = ResourceMonitor(
            sampler = ScriptedSampler(samples),
            scope = scope,
            idleIntervalMs = 60_000L,
            fastIntervalMs = 60_000L,
        )
        try {
            val params = EngineLaunchParams(engineId = NeuTtsMiniEngine.ENGINE_ID, backend = EngineBackend.CPU)
            monitor.onSystemTtsLoading(params)
            assertTrue(monitor.state.value.isVisible)
            assertEquals(ResourceLifecyclePhase.SYSTEM_TTS_LOADING, monitor.state.value.lifecyclePhase)

            monitor.onSystemTtsReadyOnDemand(NeuTtsMiniEngine.ENGINE_ID, params, "NeuTTS-Mini-1")
            assertTrue(monitor.state.value.isVisible)
            assertEquals(ResourceLifecyclePhase.SYSTEM_TTS_ONDEMAND, monitor.state.value.lifecyclePhase)
            assertEquals(270, monitor.state.value.modelLoadDeltaMb)

            monitor.onSystemTtsReleased()
            assertFalse(monitor.state.value.isVisible)
        } finally {
            monitor.close()
            scope.cancel()
        }
    }

    @Test
    fun watchdogMathHelpersAndFormattersHandleEdgeCases() {
        // CPU calculation
        val (pct, cores) = ThermalMemoryWatchdog.computeProcessCpuUsage(
            prevCpuMs = 1000L,
            curCpuMs = 2000L,
            prevWallMs = 10_000L,
            curWallMs = 10_250L,
            cpuCores = 8,
        )
        assertEquals(4.0f, cores, 0.01f)
        assertEquals(50.0f, pct, 0.01f)

        // Current normalization: uA vs mA
        assertEquals(-500f, ThermalMemoryWatchdog.normalizeBatteryCurrentMa(-500_000)!!, 0.01f)
        assertEquals(-500f, ThermalMemoryWatchdog.normalizeBatteryCurrentMa(-500)!!, 0.01f)
        assertNull(ThermalMemoryWatchdog.normalizeBatteryCurrentMa(0))
        assertNull(ThermalMemoryWatchdog.normalizeBatteryCurrentMa(Int.MIN_VALUE))

        // Power watts: 1000mA at 4000mV = 4.0W
        assertEquals(4.0f, ThermalMemoryWatchdog.computePowerWatts(-1000f, 4000)!!, 0.01f)
        assertNull(ThermalMemoryWatchdog.computePowerWatts(null, 4000))

        // /proc/self/status Threads parser
        assertEquals(47, ThermalMemoryWatchdog.parseThreadCountFromProcStatus("Name:\tapp\nThreads:\t47\nVmPeak:\t100 kB\n"))

        // Downsample points preserves endpoints and caps count
        val many = (0 until 300).map { i -> RunResourcePoint(offsetMs = i * 10L, cpuPercent = i.toFloat(), pssMb = 500 + i) }
        val down = ResourceFormatters.downsamplePoints(many, maxPoints = 50)
        assertEquals(50, down.size)
        assertEquals(0L, down.first().offsetMs)
        assertEquals(2990L, down.last().offsetMs)
    }

    @Test
    fun audioHistoryStorePersistsAndReloadsRunResourceProfileAndLegacyEntries() {
        val dir: File = Files.createTempDirectory("history-resource-test").toFile()
        try {
            val store = AudioHistoryStore(dir)
            val sampleProfile = com.wearai.localtts.server.service.RunResourceProfile(
                summary = com.wearai.localtts.server.service.SynthesisResourceSummary(
                    source = "アプリ内テスト",
                    engineId = "irodori-cpu-native",
                    startedAtMs = 1000L,
                    durationMs = 450L,
                    effectiveBackendBadge = "CPU 8T",
                    effectiveBackendLabel = "CPU (C++ ARM64 i8mm/BF16, 8T)",
                    peakCpuPercent = 76.5f,
                    avgCpuPercent = 52.0f,
                    peakActiveCores = 6.1f,
                    peakThreadCount = 42,
                    startPssMb = 720,
                    peakPssMb = 780,
                    deltaPssMb = 60,
                    peakNativePssMb = 640,
                    peakTempC = 35.4f,
                    thermalState = "NONE",
                    peakPowerWatts = 4.8f,
                    sampleCount = 3,
                ),
                points = listOf(
                    RunResourcePoint(offsetMs = 0L, cpuPercent = 20f, pssMb = 720, tempC = 35.0f, powerWatts = 2.1f),
                    RunResourcePoint(offsetMs = 250L, cpuPercent = 76.5f, pssMb = 780, tempC = 35.4f, powerWatts = 4.8f),
                    RunResourcePoint(offsetMs = 450L, cpuPercent = 59.5f, pssMb = 750, tempC = 35.3f, powerWatts = 3.5f),
                ),
            )

            store.saveNewRun(
                TtsTestRunRecord(
                    runId = 1L,
                    wsUrl = "ws://127.0.0.1:8765/v1/tts/stream",
                    engineLabel = "irodori-cpu-native",
                    deliveryMode = PlaybackDeliveryMode.STREAMING,
                    text = "テスト発話",
                    playbackStartMs = 180L,
                    generationCompleteMs = 450L,
                    firstAudioRxMs = 160L,
                    totalAudioMs = 1500L,
                    rtf = 0.3,
                    resourceProfile = sampleProfile,
                ),
            )

            val (_, reloaded) = store.loadAll()
            assertEquals(1, reloaded.size)
            val loadedProfile = reloaded.first().resourceProfile
            assertNotNull(loadedProfile)
            assertEquals(76.5f, loadedProfile!!.summary.peakCpuPercent, 0.01f)
            assertEquals(60, loadedProfile.summary.deltaPssMb)
            assertEquals(3, loadedProfile.points.size)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun shouldShowServerStartedSnackbarOnlyOnCompletedStartOrRestart() {
        // Normal start completion after observing STARTING
        assertTrue(
            shouldShowServerStartedSnackbar(
                sawStarting = true,
                prevIsRunning = false,
                nowIsStarting = false,
                nowIsRunning = true,
                nowPendingAction = ServerPendingAction.NONE,
            ),
        )
        // Fast start completion even if STARTING frame was skipped
        assertTrue(
            shouldShowServerStartedSnackbar(
                sawStarting = false,
                prevIsRunning = false,
                nowIsStarting = false,
                nowIsRunning = true,
                nowPendingAction = ServerPendingAction.NONE,
            ),
        )
        // Restart completion while already running
        assertTrue(
            shouldShowServerStartedSnackbar(
                sawStarting = true,
                prevIsRunning = true,
                nowIsStarting = false,
                nowIsRunning = true,
                nowPendingAction = ServerPendingAction.NONE,
            ),
        )
        // Already running without a new start -> do NOT show
        assertFalse(
            shouldShowServerStartedSnackbar(
                sawStarting = false,
                prevIsRunning = true,
                nowIsStarting = false,
                nowIsRunning = true,
                nowPendingAction = ServerPendingAction.NONE,
            ),
        )
        // Still starting -> do NOT show
        assertFalse(
            shouldShowServerStartedSnackbar(
                sawStarting = true,
                prevIsRunning = false,
                nowIsStarting = true,
                nowIsRunning = false,
                nowPendingAction = ServerPendingAction.STARTING,
            ),
        )
        // Startup failed -> do NOT show
        assertFalse(
            shouldShowServerStartedSnackbar(
                sawStarting = true,
                prevIsRunning = false,
                nowIsStarting = false,
                nowIsRunning = false,
                nowPendingAction = ServerPendingAction.NONE,
            ),
        )
    }
}
