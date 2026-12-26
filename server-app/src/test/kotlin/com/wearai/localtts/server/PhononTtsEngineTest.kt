package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.PhononExecutionMode
import com.wearai.localtts.server.engine.PhononRuntimeBackend
import com.wearai.localtts.server.engine.PhononTtsEngine
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.sin

class PhononTtsEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakePhononBackend(
        private val frameCount: Int = 5,
        private val onAfterFrameEmitted: ((Int) -> Unit)? = null,
    ) : PhononRuntimeBackend {
        override var activeMode: PhononExecutionMode = PhononExecutionMode.CPU_Q8
        override val sampleRate: Int = 24_000
        override var diagnostics: String = "FakePhonon(CPU_Q8)"

        var lastRequestedBackend: EngineBackend? = null
        var lastConfiguredThreads: Int = -1
        var lastConfiguredTemperature: Float = -1f
        @Volatile
        var framesEmitted: Int = 0
        var closed: Boolean = false

        override fun configure(cpuThreads: Int, temperature: Float) {
            lastConfiguredThreads = cpuThreads
            lastConfiguredTemperature = temperature
        }

        override fun load(modelDir: File, language: String, preferredBackend: EngineBackend) {
            lastRequestedBackend = preferredBackend
            activeMode = if (preferredBackend == EngineBackend.QNN_HTP) {
                PhononExecutionMode.QNN_NPU
            } else {
                PhononExecutionMode.CPU_Q8
            }
            diagnostics = "FakePhonon(${activeMode.label})"
        }

        override fun registerVoice(voiceId: String, voiceFile: File) = Unit

        override fun speakStream(
            text: String,
            language: String,
            voiceId: String?,
            onFloatChunk: (FloatArray) -> Boolean,
        ) {
            val samplesPer80ms = 1_920 // 24 kHz * 0.08 s
            for (f in 0 until frameCount) {
                val frame = FloatArray(samplesPer80ms) { i ->
                    (0.25 * sin(2.0 * PI * 220.0 * (f * samplesPer80ms + i) / 24_000.0)).toFloat()
                }
                framesEmitted++
                val cont = onFloatChunk(frame)
                if (!cont) break
                onAfterFrameEmitted?.invoke(framesEmitted)
            }
        }

        override fun close() {
            closed = true
        }
    }

    private fun createDummyPhononModelDir(): File {
        val dir = tempFolder.newFolder("phonon_${System.nanoTime()}")
        File(dir, "model.q8.gguf").writeText("dummy-gguf")
        return dir
    }

    @Test
    fun streams80msFramesAt24kHzAndSwitchesBackendMode() = runTest {
        val modelDir = createDummyPhononModelDir()
        val backend = FakePhononBackend(frameCount = 5)
        val engine = PhononTtsEngine(backend = backend)

        engine.initialize(
            modelDir,
            EngineRuntimeConfig(
                preferredBackend = EngineBackend.QNN_HTP,
                cpuThreads = 3,
                phononTemperature = 0.65f,
            ),
        )
        assertTrue(engine.isReady)
        assertEquals(PhononExecutionMode.QNN_NPU, engine.activeExecutionMode)
        assertEquals(3, backend.lastConfiguredThreads)
        assertEquals(0.65f, backend.lastConfiguredTemperature, 1e-4f)
        assertEquals(24_000, engine.capabilities.nativeSampleRate)

        val normalCancelFlag = AtomicBoolean(false)
        val chunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "ph-1", segIndex = 0, text = "採用されました！月曜日から働き始めます。"),
            cancelFlag = normalCancelFlag,
        ).toList()

        assertFalse("Normal completion must not set cancelFlag", normalCancelFlag.get())
        assertEquals(5, backend.framesEmitted)
        assertTrue(chunks.last().isLast)
        assertEquals(24_000, chunks.first().sampleRate)
        // 5 frames * 1920 samples * 2 bytes = 19,200 bytes
        assertEquals(19_200, chunks.sumOf { it.pcmBytes.size })

        engine.release()
        assertTrue(backend.closed)
    }

    @Test
    fun stopsNativeStreamingImmediatelyOnBargeInCancel() = runTest {
        val modelDir = createDummyPhononModelDir()
        val secondFrameCancelled = CountDownLatch(1)
        val backend = FakePhononBackend(
            frameCount = 10,
            onAfterFrameEmitted = { emitted ->
                if (emitted == 2) {
                    assertTrue(
                        "Collector should cancel after receiving the second frame",
                        secondFrameCancelled.await(5, TimeUnit.SECONDS),
                    )
                }
            },
        )
        val engine = PhononTtsEngine(backend = backend)

        engine.initialize(modelDir, EngineRuntimeConfig(preferredBackend = EngineBackend.CPU))
        val cancelFlag = AtomicBoolean(false)
        var received = 0
        engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "ph-cancel", segIndex = 0, text = "割り込み中断のテストです。"),
            cancelFlag = cancelFlag,
        ).collect {
            received++
            if (received == 2) {
                cancelFlag.set(true)
                secondFrameCancelled.countDown()
            }
        }

        assertTrue(
            "Should stop early on cancel (emitted=${backend.framesEmitted})",
            backend.framesEmitted < 10,
        )
        engine.release()
    }

    @Test
    fun registryProvidesPhonon40mJaEngine() {
        val registry = EngineRegistry(phononBackendFactory = { FakePhononBackend() })
        assertTrue(registry.availableEngineIds().contains(PhononTtsEngine.ENGINE_ID))
        val created = registry.create(PhononTtsEngine.ENGINE_ID)
        assertEquals(PhononTtsEngine.ENGINE_ID, created.id)
        assertFalse(created.isReady)
    }
}
