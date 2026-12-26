package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.NeuTtsRuntimeBackend
import com.wearai.localtts.server.model.HfTreeNode
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

class NeuTtsMiniEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeNeuTtsBackend(
        private val bundledDir: File,
        private val chunksToEmit: Int = 3,
    ) : NeuTtsRuntimeBackend {
        override val sampleRate: Int = 24_000
        override val diagnostics: String = "FakeNeuTTS(24kHz)"
        var loadedThreads: Int = -1
        var openedVoices = mutableListOf<Triple<String, String, String>>()
        var lastSpokenLang: String = ""
        var lastSpokenText: String = ""
        var lastSeed: Long = -1L
        var closed: Boolean = false

        override fun load(modelDir: File, cpuThreads: Int) {
            loadedThreads = cpuThreads
        }

        override fun openVoice(voiceKey: String, mtvFile: File, transcript: String, language: String) {
            openedVoices.add(Triple(voiceKey, mtvFile.name, language))
        }

        override fun createVoiceFromWav(
            encoderFile: File,
            samples: FloatArray,
            sampleRate: Int,
            transcript: String,
            language: String,
            outMtvFile: File,
        ): Int {
            outMtvFile.parentFile?.mkdirs()
            outMtvFile.writeBytes(byteArrayOf(1, 2, 3, 4))
            return 0
        }

        override fun resolveBundledVoiceFile(voiceId: String): File? =
            File(bundledDir, "$voiceId.mtv").takeIf { it.isFile }

        override fun speakStream(
            voiceKey: String,
            text: String,
            language: String,
            seed: Long,
            onFloatChunk: (FloatArray) -> Boolean,
        ) {
            lastSpokenLang = language
            lastSpokenText = text
            lastSeed = seed
            val frame = FloatArray(480) { 0.25f }
            for (i in 0 until chunksToEmit) {
                if (!onFloatChunk(frame)) break
            }
        }

        override fun close() {
            closed = true
        }
    }

    private fun createValidModelDir(): File {
        val dir = tempFolder.newFolder("neutts_model_${System.nanoTime()}")
        File(dir, "neutts-backbone-q8_0.gguf").writeBytes(byteArrayOf(1, 2, 3))
        File(dir, "neutts-decoder-q8_0.gguf").writeBytes(byteArrayOf(4, 5, 6))
        File(dir, "japanese").apply { mkdirs() }
        File(dir, "japanese/sys.dic").writeBytes(byteArrayOf(7, 8, 9))
        return dir
    }

    @Test
    fun initializesStreamsPcm16AndHonorsCancel() = runTest {
        val modelDir = createValidModelDir()
        val bundledDir = tempFolder.newFolder("neutts_bundled_${System.nanoTime()}")
        File(bundledDir, "haruka.mtv").writeBytes(byteArrayOf(10, 20))
        File(bundledDir, "kenji.mtv").writeBytes(byteArrayOf(30, 40))

        val fake = FakeNeuTtsBackend(bundledDir, chunksToEmit = 4)
        val engine = NeuTtsMiniEngine(backend = fake)
        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(
                cpuThreads = 4,
                enableJapaneseNormalization = false,
                neuTtsLanguage = "ja",
                neuTtsAutoThreads = true,
                neuTtsSeed = 42L,
            ),
        )
        assertTrue(engine.isReady)
        assertEquals(0, fake.loadedThreads) // auto threads -> 0
        assertEquals("haruka", fake.openedVoices.first().first)

        val normalCancelFlag = AtomicBoolean(false)
        val chunks = engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "u1",
                segIndex = 0,
                text = "こんにちは、テストです。",
                language = "auto",
                voiceId = "kenji",
            ),
            cancelFlag = normalCancelFlag,
        ).toList()

        assertFalse("Normal completion must not set cancelFlag", normalCancelFlag.get())
        assertEquals(5, chunks.size) // 4 audio chunks + 1 final isLast chunk
        assertEquals(24_000, chunks.first().sampleRate)
        assertEquals(480 * 2, chunks.first().pcmBytes.size)
        assertTrue(chunks.last().isLast)
        assertEquals("ja", fake.lastSpokenLang)
        assertEquals(42L, fake.lastSeed)

        engine.release()
        assertTrue(fake.closed)
        assertFalse(engine.isReady)
    }

    @Test
    fun registryCreatesNeuTtsEngineAndHfFilterExcludesCoreMlFiles() {
        val bundledDir = tempFolder.newFolder("neutts_reg_${System.nanoTime()}")
        val registry = EngineRegistry(neuTtsBackendFactory = { FakeNeuTtsBackend(bundledDir) })
        assertTrue(registry.availableEngineIds().contains(NeuTtsMiniEngine.ENGINE_ID))
        assertEquals(NeuTtsMiniEngine.ENGINE_ID, registry.create(NeuTtsMiniEngine.ENGINE_ID).id)

        val nodes = listOf(
            HfTreeNode(type = "file", path = "neutts-backbone-q8_0.gguf", size = 51_000_000L),
            HfTreeNode(type = "file", path = "neutts-decoder-q8_0.gguf", size = 23_000_000L),
            HfTreeNode(type = "file", path = "neutts-voice-encoder-q8_0.gguf", size = 47_000_000L),
            HfTreeNode(type = "file", path = "japanese/sys.dic", size = 98_000_000L),
            HfTreeNode(type = "file", path = "japanese/matrix.bin", size = 3_600_000L),
            HfTreeNode(type = "file", path = "japanese/left-id.def", size = 70_000L),
            HfTreeNode(type = "file", path = "neutts-backbone-q8_0.prefill.mlmodelc/weights/weight.bin", size = 58_000_000L),
            HfTreeNode(type = "file", path = "neutts-decoder-q8_0.seanet1.mlmodelc/metadata.json", size = 1_000L),
            HfTreeNode(type = "file", path = "config.json", size = 500L),
        )
        val selected = ModelStorageManager.selectDownloadableFiles(NeuTtsMiniEngine.ENGINE_ID, nodes)
        val paths = selected.map { it.path }.toSet()
        assertTrue("neutts-backbone-q8_0.gguf" in paths)
        assertTrue("neutts-decoder-q8_0.gguf" in paths)
        assertTrue("neutts-voice-encoder-q8_0.gguf" in paths)
        assertTrue("japanese/sys.dic" in paths)
        assertTrue("japanese/matrix.bin" in paths)
        assertTrue("japanese/left-id.def" in paths)
        assertTrue("config.json" in paths)
        assertFalse(paths.any { it.contains(".mlmodelc") })

        val recommended = EngineLaunchParams.recommendedForEngine(NeuTtsMiniEngine.ENGINE_ID)
        assertEquals(NeuTtsMiniEngine.ENGINE_ID, recommended.engineId)
        assertFalse(recommended.enableJapaneseNormalization)
        assertTrue(EngineVoiceCatalog.buildNeuTtsVoices(null).any { it.id == "haruka" })
    }
}
