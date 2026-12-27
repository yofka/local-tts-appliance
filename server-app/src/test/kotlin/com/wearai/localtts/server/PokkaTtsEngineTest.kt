package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.JapaneseKanaReadingConverter
import com.wearai.localtts.server.engine.JapaneseKanaReadingFormatter
import com.wearai.localtts.server.engine.JapaneseReadingConversionResult
import com.wearai.localtts.server.engine.LanguageRoutingTtsEngine
import com.wearai.localtts.server.engine.PokkaModelVariant
import com.wearai.localtts.server.engine.PokkaRuntimeBackend
import com.wearai.localtts.server.engine.PokkaTtsEngine
import com.wearai.localtts.server.engine.Qwen3JaReadingMode
import com.wearai.localtts.server.model.HfTreeNode
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.service.ServerUiState
import com.wearai.localtts.server.ui.selectVisibleDashboardEngines
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class PokkaTtsEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakePokkaBackend(
        override val hasMimiEncoder: Boolean = true,
        private val chunksToEmit: Int = 3,
        private val onAfterChunkEmitted: (Int) -> Unit = {},
    ) : PokkaRuntimeBackend {
        override val sampleRate: Int = 24_000
        override val diagnostics: String = "pokka-mini-1.0-q8 (Fake NEON+sdot)"

        var loadedDir: File? = null
        var loadedThreads: Int = 0
        var lastText: String = ""
        var lastJaReading: String = ""
        var lastLang: String = ""
        var lastVariety: String = ""
        var lastVoiceId: String = ""
        var emittedChunks: Int = 0
        val registeredSafetensors = mutableListOf<Pair<String, File>>()
        val encodedWavs = mutableListOf<Triple<String, File, File>>()
        var closed: Boolean = false

        override fun load(bundleDir: File, cpuThreads: Int) {
            loadedDir = bundleDir
            loadedThreads = cpuThreads
        }

        override fun listVoices(): List<String> = listOf("ja", "ja-f", "en-us-f", "es")

        override fun registerVoiceSafetensors(voiceId: String, safetensorsFile: File): Boolean {
            registeredSafetensors += voiceId to safetensorsFile
            return true
        }

        override fun encodeVoiceWav(voiceId: String, wavFile: File, outSafetensorsFile: File): Boolean {
            encodedWavs += Triple(voiceId, wavFile, outSafetensorsFile)
            outSafetensorsFile.parentFile?.mkdirs()
            outSafetensorsFile.writeBytes(byteArrayOf(1, 2, 3, 4))
            return true
        }

        override fun speakStream(
            text: String,
            jaReading: String,
            language: String,
            variety: String,
            voiceId: String,
            temperature: Float,
            chunkFrames: Int,
            seed: Long,
            onFloatChunk: (FloatArray) -> Boolean,
        ) {
            lastText = text
            lastJaReading = jaReading
            lastLang = language
            lastVariety = variety
            lastVoiceId = voiceId
            emittedChunks = 0
            for (i in 0 until chunksToEmit) {
                val frame = FloatArray(1920) { if (it % 2 == 0) 0.25f else -0.25f }
                emittedChunks++
                val cont = onFloatChunk(frame)
                onAfterChunkEmitted(emittedChunks)
                if (!cont) break
            }
        }

        override fun close() {
            closed = true
        }
    }

    private class FakeAccentedReader : JapaneseKanaReadingConverter {
        override var isReady: Boolean = false
        override val activeModeLabel: String = "mecari"
        var lastInput: String = ""

        override suspend fun initialize(chibiModelDir: File, mode: Qwen3JaReadingMode): Boolean {
            isReady = mode != Qwen3JaReadingMode.OFF
            return isReady
        }

        override suspend fun convertToKana(text: String): JapaneseReadingConversionResult =
            JapaneseReadingConversionResult(text = text, converted = false)

        override suspend fun convertToAccentedReading(text: String): JapaneseReadingConversionResult {
            lastInput = text
            return JapaneseReadingConversionResult(
                text = "キョ'ウワ/イ'イ/テ'ンキデス。",
                readerMs = 1.2,
                converted = true,
            )
        }

        override suspend fun close() {
            isReady = false
        }
    }

    private fun createDummyBundle(root: File, subdir: String = PokkaModelVariant.MINI_Q8.hfSubdir): File {
        val dir = File(root, subdir).apply { mkdirs() }
        File(dir, "config.json").writeText("""{"version":"$subdir"}""")
        File(dir, "model.safetensors").writeBytes(byteArrayOf(0, 1, 2, 3))
        File(dir, "tokenizer-v5.json").writeText("{}")
        return dir
    }

    @Test
    fun `initializes variant bundle and bridges Japanese accented reading`() = runTest {
        val modelsRoot = tempFolder.newFolder("models")
        val pokkaDir = File(modelsRoot, PokkaTtsEngine.ENGINE_ID).apply { mkdirs() }
        val miniDir = createDummyBundle(pokkaDir, PokkaModelVariant.MINI_Q8.hfSubdir)

        val backend = FakePokkaBackend(chunksToEmit = 2)
        val reader = FakeAccentedReader()
        val engine = PokkaTtsEngine(backend = backend, readingConverter = reader)

        engine.initialize(
            modelDir = pokkaDir,
            config = EngineRuntimeConfig(
                cpuThreads = 4,
                pokkaVariantId = PokkaModelVariant.MINI_Q8.id,
                pokkaLanguage = "ja",
                pokkaJaReadingMode = Qwen3JaReadingMode.AUTO,
            ),
        )

        assertTrue(engine.isReady)
        assertEquals(miniDir, backend.loadedDir)
        assertEquals(4, backend.loadedThreads)
        assertTrue(engine.runtimeDiagnostics.contains("jaG2P=mecari"))

        val chunks = engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "utt-1",
                segIndex = 0,
                text = "今日はいい天気です。",
                voiceId = "ja-f",
                language = "ja",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()

        assertEquals("ja", backend.lastLang)
        assertEquals("ja-f", backend.lastVoiceId)
        assertEquals("キョ'ウワ/イ'イ/テ'ンキデス。", backend.lastJaReading)
        assertEquals(3, chunks.size) // 2 audio + 1 final
        assertEquals(1920 * 2, chunks[0].pcmBytes.size)
        assertTrue(chunks.last().isLast)

        // English request should NOT invoke Japanese G2P
        engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "utt-2",
                segIndex = 0,
                text = "Hello from Pokka Mini.",
                voiceId = "en-gb-m",
                language = "en",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertEquals("en", backend.lastLang)
        assertEquals("en-GB", backend.lastVariety)
        assertEquals("", backend.lastJaReading)

        engine.release()
        assertFalse(engine.isReady)
        assertTrue(backend.closed)
    }

    @Test
    fun `barge-in cancel flag stops streaming immediately`() = runTest {
        val pokkaDir = tempFolder.newFolder("pokka-cancel")
        createDummyBundle(pokkaDir)
        val firstChunkCancelled = CountDownLatch(1)
        val backend = FakePokkaBackend(
            chunksToEmit = 10,
            onAfterChunkEmitted = { emitted ->
                if (emitted == 1) {
                    assertTrue(
                        "Collector should cancel after receiving the first chunk",
                        firstChunkCancelled.await(5, TimeUnit.SECONDS),
                    )
                }
            },
        )
        val engine = PokkaTtsEngine(backend = backend)
        engine.initialize(pokkaDir, EngineRuntimeConfig(pokkaJaReadingMode = Qwen3JaReadingMode.OFF))

        val cancel = AtomicBoolean(false)
        val received = mutableListOf<Int>()
        engine.synthesizeStream(
            request = EngineSynthesisRequest(uttId = "utt-cancel", segIndex = 0, text = "Hello world", language = "en"),
            cancelFlag = cancel,
        ).collect { chunk ->
            received += chunk.seqNo
            if (received.size == 1) {
                cancel.set(true)
                firstChunkCancelled.countDown()
            }
        }

        assertTrue("Expected early stop on cancel (emitted=${backend.emittedChunks})", backend.emittedChunks < 10)
    }

    @Test
    fun `zero-shot wav voice cloning encodes once via Mimi and reuses cached safetensors`() = runTest {
        val pokkaDir = tempFolder.newFolder("pokka-clone")
        createDummyBundle(pokkaDir)
        val wavFile = File(tempFolder.root, "fenrir_ref.wav").apply { writeBytes(byteArrayOf(0, 1, 2)) }

        val backend = FakePokkaBackend(hasMimiEncoder = true)
        val engine = PokkaTtsEngine(backend = backend)
        engine.initialize(pokkaDir, EngineRuntimeConfig(pokkaJaReadingMode = Qwen3JaReadingMode.OFF))

        engine.setActiveVoice("fenrir_ref", wavFile)
        assertEquals(1, backend.encodedWavs.size)
        assertEquals(0, backend.registeredSafetensors.size)

        // Second selection reuses cached .safetensors instead of re-running Mimi
        engine.setActiveVoice("fenrir_ref", wavFile)
        assertEquals(1, backend.encodedWavs.size)
        assertEquals(1, backend.registeredSafetensors.size)
    }

    @Test
    fun `formatAccentedReadingForPokka normalizes hiragana and accent downsteps`() {
        assertEquals(
            "キョ'ウワ/イ'イ/テ'ンキデス。",
            JapaneseKanaReadingFormatter.formatAccentedReadingForPokka("きょ↓うわ / い'い / て'んきです。"),
        )
    }

    @Test
    fun `ModelStorageManager filters bgub pokka to pokka-mini-q8 by default and supports hash subdir`() {
        val nodes = listOf(
            HfTreeNode("file", "pokka-mini-q8/config.json", 1687),
            HfTreeNode("file", "pokka-mini-q8/model.safetensors", 151_480_484),
            HfTreeNode("file", "pokka-mini-q8/tokenizer-v5.json", 961_201),
            HfTreeNode("file", "pokka-mini-q8/assets/en_us.json.gz", 500_000),
            HfTreeNode("file", "pokka-mini-q8/voices/presets/ja.safetensors", 8624),
            HfTreeNode("file", "pokka-q8/model.safetensors", 486_576_568),
            HfTreeNode("file", "pokka-q8/config.json", 1683),
            HfTreeNode("file", "pokka-pytorch/model.safetensors", 1_700_000_000),
        )

        val defaultSelected = ModelStorageManager.selectDownloadableFiles(PokkaTtsEngine.ENGINE_ID, nodes)
        assertEquals(5, defaultSelected.size)
        assertTrue(defaultSelected.all { it.path.startsWith("pokka-mini-q8/") })
        assertTrue(defaultSelected.any { it.path.endsWith(".gz") })

        val (repo, sub) = ModelStorageManager.splitRepoSubdirFilter("bgub/pokka#pokka-q8")
        assertEquals("bgub/pokka", repo)
        assertEquals("pokka-q8", sub)
        val flagshipSelected = ModelStorageManager.selectDownloadableFiles(PokkaTtsEngine.ENGINE_ID, nodes, sub)
        assertEquals(2, flagshipSelected.size)
        assertTrue(flagshipSelected.all { it.path.startsWith("pokka-q8/") })
    }

    @Test
    fun `EngineRegistry, LaunchParams, and LanguageRouting wire Pokka cleanly`() {
        val registry = EngineRegistry(pokkaBackendFactory = { FakePokkaBackend() })
        assertTrue(PokkaTtsEngine.ENGINE_ID in registry.availableEngineIds())
        assertNotNull(registry.create(PokkaTtsEngine.ENGINE_ID))

        val rec = EngineLaunchParams.recommendedForEngine(PokkaTtsEngine.ENGINE_ID)
        assertEquals(PokkaTtsEngine.ENGINE_ID, rec.engineId)
        assertTrue(rec.compactTag().contains("/mini/ja/jaAuto/c4"))

        assertTrue(PokkaTtsEngine.ENGINE_ID in LanguageRoutingTtsEngine.SUPPORTED_NON_JA_ENGINES)
        assertEquals("en-us-f", LanguageRoutingTtsEngine.defaultVoiceFor(PokkaTtsEngine.ENGINE_ID, "en"))
        assertEquals("es", LanguageRoutingTtsEngine.defaultVoiceFor(PokkaTtsEngine.ENGINE_ID, "es"))
        assertTrue(PokkaTtsEngine.ENGINE_ID in selectVisibleDashboardEngines(ServerUiState().availableEngines))
    }
}
