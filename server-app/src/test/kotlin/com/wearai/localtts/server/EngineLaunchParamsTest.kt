package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriBenchmarkPresets
import com.wearai.localtts.server.engine.IrodoriCpuBenchmarkPresets
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.SamplingConfig
import com.wearai.localtts.server.service.ServerPendingAction
import com.wearai.localtts.server.service.TtsForegroundService
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EngineLaunchParamsTest {

    @Test
    fun roundTripsJsonAndClampsRuntimeConfig() {
        val original = EngineLaunchParams(
            engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
            backend = EngineBackend.QNN_HTP,
            cpuThreads = 6,
            irodoriVariantId = "v5-pdd-4step",
            irodoriSteps = 8,
            preferDistilledDecoder = true,
            streamingDecodeEnabled = true,
            irodoriStreamChunkFrames = 35,
            irodoriCfgScale = 2.5f,
            vcSteps = 16,
            vcSpeechRate = 1.15f,
            vcPitch = 0.95f,
            phononLanguage = "en",
            phononTemperature = 0.85f,
            phononSpeed = 1.1f,
            sampling = SamplingConfig(temperature = 0.75f, topK = 40, topP = 0.9f, repetitionPenalty = 1.15f),
        )
        val encoded = TtsForegroundService.encodeLaunchParams(original)
        val decoded = Json { ignoreUnknownKeys = true }.decodeFromString<EngineLaunchParams>(encoded)
        assertEquals(original, decoded)

        val cfg = decoded.toRuntimeConfig()
        assertEquals(6, cfg.cpuThreads)
        assertEquals(8, cfg.irodoriSteps)
        assertEquals(35, cfg.irodoriStreamChunkFrames)
        assertEquals(2.5f, cfg.irodoriCfgScale, 0.001f)
        assertEquals(16, cfg.vcSteps)
        assertEquals("en", cfg.phononLanguage)
        assertEquals(0.75f, cfg.sampling.temperature, 0.001f)
    }

    @Test
    fun compactTagReflectsEachModelFamilySpecificParameters() {
        val irodoriTag = EngineLaunchParams(
            engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
            irodoriVariantId = "v5-pdd-2step",
            irodoriSteps = 2,
            irodoriCfgScale = 2.0f,
            streamingDecodeEnabled = true,
            irodoriStreamChunkFrames = 20,
        ).compactTag()
        assertTrue(irodoriTag.contains("v5-pdd-2step"))
        assertTrue(irodoriTag.contains("s2"))
        assertTrue(irodoriTag.contains("win20"))

        val vcTag = EngineLaunchParams(
            engineId = GoogleTtsSeedVcEngine.ENGINE_ID,
            vcFilterEnabled = true,
            vcPreserveF0 = true,
            vcSteps = 14,
            vcSpeechRate = 1.2f,
        ).compactTag()
        assertTrue(vcTag.contains("VC/s14"))
        assertTrue(vcTag.contains("F0on"))
        assertTrue(vcTag.contains("r1.2x"))

        val phononTag = EngineLaunchParams(
            engineId = PhononTtsEngine.ENGINE_ID,
            phononLanguage = "ja",
            phononTemperature = 0.6f,
            phononSpeed = 1.1f,
        ).compactTag()
        assertTrue(phononTag.contains("ja"))
        assertTrue(phononTag.contains("T0.6"))
        assertTrue(phononTag.contains("1.1x"))

        val qwenTag = EngineLaunchParams(
            engineId = "qwen3-tts-mnn",
            qwen3QuantBits = 8,
            sampling = SamplingConfig(temperature = 0.8f, topK = 30, topP = 0.95f),
        ).compactTag()
        assertTrue(qwenTag.contains("q8"))
        assertTrue(qwenTag.contains("T0.80"))
        assertTrue(qwenTag.contains("K30"))
        assertTrue(qwenTag.contains("P0.95"))
    }

    @Test
    fun qwen3MnnVariantDirResolvesInt4AndInt8AndRejectsUnconvertedSafetensors() {
        val root = java.nio.file.Files.createTempDirectory("qwen3-mnn-test").toFile()
        try {
            // Raw PyTorch safetensors without .mnn should produce a clear conversion error
            java.io.File(root, "config.json").writeText("{}")
            java.io.File(root, "model.safetensors").writeText("raw")
            val err = runCatching {
                com.wearai.localtts.server.engine.Qwen3TtsMnnEngine.resolveMnnModelDir(root, 4)
            }.exceptionOrNull()
            assertTrue(err is IllegalArgumentException)
            assertTrue(err?.message.orEmpty().contains("safetensors"))

            // Placing int4/ and int8/ MNN directories lets 4bit and 8bit resolve independently
            val int4Dir = java.io.File(root, "int4").apply { mkdirs() }
            java.io.File(int4Dir, "config.json").writeText("{}")
            java.io.File(int4Dir, "talker.mnn").writeText("mnn4")
            val int8Dir = java.io.File(root, "int8").apply { mkdirs() }
            java.io.File(int8Dir, "config.json").writeText("{}")
            java.io.File(int8Dir, "talker.mnn").writeText("mnn8")

            assertEquals(
                int4Dir,
                com.wearai.localtts.server.engine.Qwen3TtsMnnEngine.resolveMnnModelDir(root, 4),
            )
            assertEquals(
                int8Dir,
                com.wearai.localtts.server.engine.Qwen3TtsMnnEngine.resolveMnnModelDir(root, 8),
            )
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun foldableTwoPaneDecisionRespectsWidthAndManualOverride() {
        assertEquals(false, com.wearai.localtts.server.ui.shouldUseFoldableTwoPane(412f, com.wearai.localtts.server.ui.FoldableLayoutMode.AUTO))
        assertEquals(true, com.wearai.localtts.server.ui.shouldUseFoldableTwoPane(673f, com.wearai.localtts.server.ui.FoldableLayoutMode.AUTO))
        assertEquals(true, com.wearai.localtts.server.ui.shouldUseFoldableTwoPane(360f, com.wearai.localtts.server.ui.FoldableLayoutMode.TWO_PANE))
        assertEquals(false, com.wearai.localtts.server.ui.shouldUseFoldableTwoPane(840f, com.wearai.localtts.server.ui.FoldableLayoutMode.SINGLE_PANE))
    }

    @Test
    fun pendingActionGuardPreventsConcurrentStartAndStopTaps() {
        TtsForegroundService.resetStateForTests()
        try {
            assertFalse(TtsForegroundService.state.value.isBusy)

            // First start tap succeeds and locks out repeated start/stop taps
            assertTrue(TtsForegroundService.tryBeginStarting(IrodoriTtsOnnxEngine.ENGINE_ID, EngineBackend.QNN_HTP))
            assertTrue(TtsForegroundService.state.value.isStarting)
            assertTrue(TtsForegroundService.state.value.isBusy)
            assertFalse(TtsForegroundService.tryBeginStarting(IrodoriTtsOnnxEngine.ENGINE_ID, EngineBackend.QNN_HTP))
            assertFalse(TtsForegroundService.tryBeginStopping())

            // Clearing pending restores idle state and allows stop transition
            TtsForegroundService.clearPendingOnLaunchError("エラー: テスト")
            assertEquals(ServerPendingAction.NONE, TtsForegroundService.state.value.pendingAction)
            assertFalse(TtsForegroundService.state.value.isBusy)

            assertTrue(TtsForegroundService.tryBeginStopping())
            assertTrue(TtsForegroundService.state.value.isStopping)
            assertFalse(TtsForegroundService.tryBeginStopping())
            assertFalse(TtsForegroundService.tryBeginStarting("mock-pcm", EngineBackend.CPU))
        } finally {
            TtsForegroundService.resetStateForTests()
        }
    }

    @Test
    fun selectsOnlyLatestThreeStartupLogLinesWithDiagnosticsFallback() {
        val fiveLines = listOf("line1", "line2", "line3", "line4", "line5")
        assertEquals(
            listOf("line3", "line4", "line5"),
            com.wearai.localtts.server.ui.selectRecentStartupLogs(fiveLines),
        )

        val fallback = "diag1\ndiag2\ndiag3\ndiag4"
        assertEquals(
            listOf("diag2", "diag3", "diag4"),
            com.wearai.localtts.server.ui.selectRecentStartupLogs(emptyList(), fallbackDiagnostics = fallback),
        )

        TtsForegroundService.resetStateForTests()
        try {
            TtsForegroundService.appendStartupLog("step1")
            TtsForegroundService.appendStartupLog("step2")
            TtsForegroundService.appendStartupLog("step2") // duplicate ignored
            TtsForegroundService.appendStartupLog("step3")
            TtsForegroundService.appendStartupLog("step4")
            val recent = com.wearai.localtts.server.ui.selectRecentStartupLogs(TtsForegroundService.state.value.startupLogs)
            assertEquals(3, recent.size)
            assertTrue(recent[0].endsWith("step2"))
            assertTrue(recent[1].endsWith("step3"))
            assertTrue(recent[2].endsWith("step4"))
        } finally {
            TtsForegroundService.resetStateForTests()
        }
    }

    @Test
    fun recommendedIrodoriParamsApplyFastestQualityPreservingDefaults() {
        val rec = EngineLaunchParams.recommendedForEngine(IrodoriTtsOnnxEngine.ENGINE_ID)
        assertEquals(EngineBackend.CPU, rec.backend)
        assertEquals(8, rec.cpuThreads)
        assertEquals(4, rec.irodoriSteps)
        assertTrue(rec.preferDistilledDecoder)
        assertTrue(rec.streamingDecodeEnabled)
        assertEquals(15, rec.irodoriStreamChunkFrames)
        assertEquals(4, rec.irodoriStreamOverlapFrames)
        assertTrue(rec.irodoriCacheCaption)
        assertTrue(rec.irodoriAsyncSpeakerLock)
        assertTrue(rec.compactTag().contains("T8"))
        assertTrue(rec.compactTag().contains("win15"))
        assertEquals(IrodoriBenchmarkPresets.A1_FASTEST_TTFA, IrodoriBenchmarkPresets.findMatching(rec))
    }

    @Test
    fun irodoriBenchmarkPresetsProvideMutuallyExclusiveTopThreePerDivisionAndPreserveVoice() {
        assertEquals(3, IrodoriBenchmarkPresets.DIVISION_A.size)
        assertEquals(3, IrodoriBenchmarkPresets.DIVISION_B.size)
        assertEquals(6, IrodoriBenchmarkPresets.ALL.size)

        val baseWithVoice = EngineLaunchParams(
            engineId = IrodoriTtsOnnxEngine.ENGINE_ID,
            backend = EngineBackend.QNN_HTP,
            cpuThreads = 4,
            irodoriCfgScale = 2.4f,
            selectedVoiceId = "irodori_calm_female",
            customVoicePrompt = "落ち着いた優しい女性の声",
            vcReferenceVoiceId = "fenrir_like",
        )

        IrodoriBenchmarkPresets.ALL.forEach { preset ->
            val applied = preset.applyTo(baseWithVoice)
            // Only the applied preset matches (mutual exclusivity across all 6 presets)
            assertEquals(preset, IrodoriBenchmarkPresets.findMatching(applied))
            assertEquals(1, IrodoriBenchmarkPresets.ALL.count { it.matches(applied) })

            // Voice & style selection preserved across one-touch preset switches
            assertEquals("irodori_calm_female", applied.selectedVoiceId)
            assertEquals("落ち着いた優しい女性の声", applied.customVoicePrompt)
            assertEquals("fenrir_like", applied.vcReferenceVoiceId)
            assertEquals(2.4f, applied.irodoriCfgScale, 0.001f)
            assertEquals(EngineBackend.CPU, applied.backend)
            assertTrue(applied.preferDistilledDecoder)
        }

        // Manual tweaks drop back to custom (no preset highlighted)
        val a1 = IrodoriBenchmarkPresets.A1_FASTEST_TTFA.applyTo(baseWithVoice)
        assertEquals(null, IrodoriBenchmarkPresets.findMatching(a1.copy(cpuThreads = 4)))
        assertEquals(null, IrodoriBenchmarkPresets.findMatching(a1.copy(irodoriSteps = 5)))
        assertEquals(null, IrodoriBenchmarkPresets.findMatching(a1.copy(preferDistilledDecoder = false)))
        assertEquals(null, IrodoriBenchmarkPresets.findMatching(a1.copy(irodoriStreamChunkFrames = 25)))
    }

    @Test
    fun irodoriCpuBenchmarkPresetsProvideMutuallyExclusiveTopThreeAndPreserveVoice() {
        assertEquals(3, IrodoriCpuBenchmarkPresets.TOP_3.size)

        val rec = EngineLaunchParams.recommendedForEngine(IrodoriCpuNativeEngine.ENGINE_ID)
        assertEquals(IrodoriCpuBenchmarkPresets.C1_FASTEST_8T_FAST24K, IrodoriCpuBenchmarkPresets.findMatching(rec))
        assertEquals(8, rec.cpuThreads)
        assertEquals("int8,text=bf16", rec.irodoriCpuPrecision)
        assertTrue(rec.preferDistilledDecoder)
        assertFalse(rec.irodoriCpuLowMemory)

        val baseWithVoice = EngineLaunchParams(
            engineId = IrodoriCpuNativeEngine.ENGINE_ID,
            backend = EngineBackend.QNN_HTP,
            cpuThreads = 4,
            selectedVoiceId = "irodori_female_bright",
            customVoicePrompt = "明るく元気な若い女性の声",
        )

        IrodoriCpuBenchmarkPresets.TOP_3.forEach { preset ->
            val applied = preset.applyTo(baseWithVoice)
            assertEquals(preset, IrodoriCpuBenchmarkPresets.findMatching(applied))
            assertEquals(1, IrodoriCpuBenchmarkPresets.TOP_3.count { it.matches(applied) })
            assertEquals("irodori_female_bright", applied.selectedVoiceId)
            assertEquals("明るく元気な若い女性の声", applied.customVoicePrompt)
            assertEquals(EngineBackend.CPU, applied.backend)
        }

        val c1 = IrodoriCpuBenchmarkPresets.C1_FASTEST_8T_FAST24K.applyTo(baseWithVoice)
        assertEquals(null, IrodoriCpuBenchmarkPresets.findMatching(c1.copy(cpuThreads = 4)))
        assertEquals(null, IrodoriCpuBenchmarkPresets.findMatching(c1.copy(irodoriCpuPrecision = "bf16")))
        assertEquals(null, IrodoriCpuBenchmarkPresets.findMatching(c1.copy(irodoriCpuLowMemory = true)))
    }
}
