package com.wearai.localtts.server

import android.speech.tts.TextToSpeech
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.JapaneseKanaReadingConverter
import com.wearai.localtts.server.engine.JapaneseReadingConversionResult
import com.wearai.localtts.server.engine.Qwen3JaReadingMode
import com.wearai.localtts.server.engine.ResolvedSerifuModelFiles
import com.wearai.localtts.server.engine.SerifuConfig
import com.wearai.localtts.server.engine.SerifuFrontend
import com.wearai.localtts.server.engine.SerifuInferenceBackend
import com.wearai.localtts.server.engine.SerifuModelInput
import com.wearai.localtts.server.engine.SerifuTtsEngine
import com.wearai.localtts.server.model.HfTreeNode
import com.wearai.localtts.server.model.ModelReadiness
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.service.AcceleratorKind
import com.wearai.localtts.server.service.EffectiveBackendResolver
import com.wearai.localtts.server.service.ServerUiState
import com.wearai.localtts.server.systemtts.AutoDetectEngineSelector
import com.wearai.localtts.server.systemtts.SystemTtsLocaleVoiceMapper
import com.wearai.localtts.server.ui.selectVisibleDashboardEngines
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

class SerifuTtsEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeSerifuBackend : SerifuInferenceBackend {
        var loadedFiles: ResolvedSerifuModelFiles? = null
        var loadedThreads: Int = 0
        var closed: Boolean = false
        val capturedCalls = mutableListOf<CapturedCall>()
        var rawAudioFactory: (CapturedCall) -> FloatArray = { _ ->
            FloatArray(4800) { i -> (0.8 * sin(2.0 * PI * 220.0 * i / 24_000.0)).toFloat() }
        }

        data class CapturedCall(
            val modelInput: SerifuModelInput,
            val voiceIndex: Int,
            val speed: Float,
            val steps: Int,
            val seed: Long,
        )

        override val diagnostics: String
            get() = "FakeSerifuONNX(${loadedThreads}T)"

        override fun load(files: ResolvedSerifuModelFiles, config: SerifuConfig, cpuThreads: Int) {
            loadedFiles = files
            loadedThreads = cpuThreads
            closed = false
        }

        override fun synthesizeRaw(
            modelInput: SerifuModelInput,
            voiceIndex: Int,
            speed: Float,
            steps: Int,
            seed: Long,
            cancelFlag: AtomicBoolean,
        ): FloatArray {
            if (cancelFlag.get()) return FloatArray(0)
            val call = CapturedCall(modelInput, voiceIndex, speed, steps, seed)
            capturedCalls += call
            return rawAudioFactory(call)
        }

        override fun close() {
            closed = true
        }
    }

    private class FakeJapaneseReader(
        private val mapping: Map<String, String>,
        private val readyOnInit: Boolean = true,
    ) : JapaneseKanaReadingConverter {
        override var isReady: Boolean = false
        override var activeModeLabel: String = "off"
        var initCalls: Int = 0
        var closed: Boolean = false

        override suspend fun initialize(chibiModelDir: File, mode: Qwen3JaReadingMode): Boolean {
            initCalls++
            isReady = readyOnInit
            activeModeLabel = if (readyOnInit) "mecari" else "off"
            return readyOnInit
        }

        override suspend fun convertToKana(text: String): JapaneseReadingConversionResult =
            convertToAccentedReading(text)

        override suspend fun convertToAccentedReading(text: String): JapaneseReadingConversionResult {
            val mapped = mapping[text]
            return if (mapped != null) {
                JapaneseReadingConversionResult(text = mapped, readerMs = 1.2, converted = true)
            } else {
                JapaneseReadingConversionResult(text = text, readerMs = 0.2, converted = false)
            }
        }

        override suspend fun close() {
            isReady = false
            closed = true
        }
    }

    private fun createDummySerifuModelDir(includeReadingJson: Boolean = true): File {
        val dir = tempFolder.newFolder("serifu_model_${System.nanoTime()}")
        val models = File(dir, "models").apply { mkdirs() }
        File(models, "text.onnx").writeBytes(ByteArray(32))
        File(models, "step.onnx").writeBytes(ByteArray(32))
        File(models, "decoder.onnx").writeBytes(ByteArray(32))
        File(dir, "config.json").writeText(
            """
            {
              "format": 1,
              "model": "v4",
              "sample_rate": 24000,
              "samples_per_frame": 960,
              "frames_per_second": 25,
              "latent_size": 32,
              "steps": 4,
              "gain": 0.7,
              "limit": 0.98,
              "voices": [
                {"index": 0, "name": "Shiori", "ja": "栞", "note": "soft woman", "default": true},
                {"index": 1, "name": "Nagi", "ja": "凪", "note": "young man", "default": false},
                {"index": 2, "name": "Koharu", "ja": "小春", "note": "young woman", "default": false},
                {"index": 3, "name": "Rin", "ja": "凛", "note": "strong woman", "default": false},
                {"index": 4, "name": "Toya", "ja": "冬弥", "note": "cool man", "default": false},
                {"index": 5, "name": "Gen", "ja": "玄", "note": "deep man", "default": false}
              ]
            }
            """.trimIndent(),
        )
        if (includeReadingJson) {
            File(models, "reading.json").writeText(
                """
                {
                  "readings": {
                    "昨日": ["キノウ", "サクジツ"],
                    "美しい": ["ウツクシイ"],
                    "花": ["ハナ"],
                    "橋": ["ハシ"]
                  }
                }
                """.trimIndent(),
            )
        }
        return dir
    }

    // ------------------------------------------------------------------
    // 1. Official HuggingFace erlidev/serifu-tts reference test vectors
    // ------------------------------------------------------------------

    @Test
    fun frontendMatchesOfficialHfExample01HashiNoParticle() {
        // examples/01-Shiori.json: 橋, はし, accent=2, particle=null -> "h a sh i ] ."
        val phrase = SerifuFrontend.buildWordPhrase(reading = "はし", accent = 2, particle = null, mark = ".")
        assertEquals("h a sh i ] .", SerifuFrontend.toString(listOf(phrase)))
        val inp = SerifuFrontend.toModel(listOf(phrase))
        assertArrayEquals(longArrayOf(28, 13, 43, 15, 2), inp.symbols)
        assertArrayEquals(longArrayOf(1, 1, 2, 2, 0), inp.position)
        assertArrayEquals(longArrayOf(0, 0, 1, 1, 0), inp.drop)
        assertArrayEquals(longArrayOf(0, 0, 4, 4, 4), inp.boundary)
        assertArrayEquals(longArrayOf(2, 2, 2, 2, 0), inp.fall)
        assertArrayEquals(intArrayOf(0, 0, 1, 1, -1), inp.mora)
    }

    @Test
    fun frontendMatchesOfficialHfExamples02And03HashiBridgeVsChopsticks() {
        // examples/02-Shiori.json: 橋, はし, accent=2, particle=ガ -> "h a sh i ] g a ."
        val bridge = SerifuFrontend.buildWordPhrase(reading = "はし", accent = 2, particle = "ガ", mark = ".")
        assertEquals("h a sh i ] g a .", SerifuFrontend.toString(listOf(bridge)))
        val bridgeIn = SerifuFrontend.toModel(listOf(bridge))
        assertArrayEquals(longArrayOf(28, 13, 43, 15, 25, 13, 2), bridgeIn.symbols)
        assertArrayEquals(longArrayOf(1, 1, 2, 2, 3, 3, 0), bridgeIn.position)
        assertArrayEquals(longArrayOf(0, 0, 1, 1, 0, 0, 0), bridgeIn.drop)
        assertArrayEquals(longArrayOf(0, 0, 1, 1, 4, 4, 4), bridgeIn.boundary)
        assertArrayEquals(longArrayOf(2, 2, 2, 2, 3, 3, 0), bridgeIn.fall)
        assertArrayEquals(intArrayOf(0, 0, 1, 1, 2, 2, -1), bridgeIn.mora)

        // examples/03-Shiori.json: 箸, はし, accent=1, particle=ガ -> "h a ] sh i g a ."
        val chopsticks = SerifuFrontend.buildWordPhrase(reading = "はし", accent = 1, particle = "ガ", mark = ".")
        assertEquals("h a ] sh i g a .", SerifuFrontend.toString(listOf(chopsticks)))
        val chopIn = SerifuFrontend.toModel(listOf(chopsticks))
        assertArrayEquals(longArrayOf(28, 13, 43, 15, 25, 13, 2), chopIn.symbols)
        assertArrayEquals(longArrayOf(1, 1, 2, 2, 3, 3, 0), chopIn.position)
        assertArrayEquals(longArrayOf(1, 1, 0, 0, 0, 0, 0), chopIn.drop)
        assertArrayEquals(longArrayOf(0, 0, 1, 1, 4, 4, 4), chopIn.boundary)
        assertArrayEquals(longArrayOf(2, 2, 3, 3, 3, 3, 0), chopIn.fall)
        assertArrayEquals(intArrayOf(0, 0, 1, 1, 2, 2, -1), chopIn.mora)

        // Edge (端, accent=0, flat): no drop, fall=1 throughout
        val edge = SerifuFrontend.buildWordPhrase(reading = "はし", accent = 0, particle = "ガ", mark = ".")
        val edgeIn = SerifuFrontend.toModel(listOf(edge))
        assertArrayEquals(longArrayOf(0, 0, 0, 0, 0, 0, 0), edgeIn.drop)
        assertArrayEquals(longArrayOf(1, 1, 1, 1, 1, 1, 0), edgeIn.fall)
    }

    @Test
    fun frontendMatchesOfficialHfExample05LongVowelAndExample08FullSentence() {
        // examples/05-Toya.json: 市場, しじょう, accent=0 -> "sh i j o : ."
        val shijo = SerifuFrontend.buildWordPhrase(reading = "しじょう", accent = 0, particle = null, mark = ".")
        assertEquals("sh i j o : .", SerifuFrontend.toString(listOf(shijo)))
        val shijoIn = SerifuFrontend.toModel(listOf(shijo))
        assertArrayEquals(longArrayOf(43, 15, 30, 16, 7, 2), shijoIn.symbols)
        assertArrayEquals(longArrayOf(1, 1, 2, 2, 3, 0), shijoIn.position)
        assertArrayEquals(longArrayOf(0, 0, 0, 0, 0, 0), shijoIn.drop)
        assertArrayEquals(longArrayOf(0, 0, 0, 0, 4, 4), shijoIn.boundary)
        assertArrayEquals(longArrayOf(1, 1, 1, 1, 1, 0), shijoIn.fall)

        // examples/08-Shiori.json: exact string round-trip & symbol IDs (37 tokens)
        val ex08Str = "k i n o : , u ts U k u sh i ] i # h a n a ] g a # s a i t a ] n o o # m i m a ] sh I t a ."
        val phrases = SerifuFrontend.fromString(ex08Str)
        assertEquals(ex08Str, SerifuFrontend.toString(phrases))
        val inp = SerifuFrontend.toModel(phrases)
        assertEquals(37, inp.length)
        assertArrayEquals(
            longArrayOf(
                31, 15, 36, 16, 7, 1, 17, 45, 12, 31, 17, 43, 15, 15,
                28, 13, 36, 13, 25, 13, 42, 13, 15, 44, 13, 36, 16, 16,
                34, 15, 34, 13, 43, 10, 44, 13, 2,
            ),
            inp.symbols,
        )
        assertArrayEquals(
            longArrayOf(
                1, 1, 1, 1, 1, 0, 2, 2, 2, 2, 2, 2, 2, 3,
                2, 2, 2, 2, 3, 3, 2, 2, 2, 2, 2, 3, 3, 3,
                2, 2, 2, 2, 3, 3, 3, 3, 0,
            ),
            inp.fall,
        )
    }

    // ------------------------------------------------------------------
    // 2. Explicit markup, Mecari/chibi-yomi bridge, and JMdict fallback
    // ------------------------------------------------------------------

    @Test
    fun parsesExplicitMarkupRawPhonemesAccentedKanaAndJmdictFallback() = runTest {
        // Explicit inline markup [橋|はし|2|が] vs [箸|はし|1|が] vs [端|はし|0|が]
        val pBridge = SerifuFrontend.sentenceToPhrases("[橋|はし|2|が]。")
        assertEquals("h a sh i ] g a .", SerifuFrontend.toString(pBridge))

        val pChop = SerifuFrontend.sentenceToPhrases("[箸|はし|1|が]。")
        assertEquals("h a ] sh i g a .", SerifuFrontend.toString(pChop))

        val pEdge = SerifuFrontend.sentenceToPhrases("[端|はし|0|が]。")
        assertEquals("h a sh i g a .", SerifuFrontend.toString(pEdge))

        // Raw serifu: phoneme notation
        val pRaw = SerifuFrontend.sentenceToPhrases("serifu: h a ] sh i g a .")
        assertEquals("h a ] sh i g a .", SerifuFrontend.toString(pRaw))

        // Direct accented kana input without G2P
        val pAccentedKana = SerifuFrontend.sentenceToPhrases("はし'が。")
        assertEquals("h a sh i ] g a .", SerifuFrontend.toString(pAccentedKana))

        // Mecari / chibi-yomi accented reading bridge
        val mecariPhrases = SerifuFrontend.accentedKanaToPhrases("キノウ_ウツクシ'イ/ハナ'ガ。")
        assertEquals("k i n o : , u ts u k u sh i ] i # h a n a ] g a .", SerifuFrontend.toString(mecariPhrases))

        // Standalone JMdict fallback with DROP_UNKNOWN (*)
        val dict = mapOf("昨日" to "キノウ", "花" to "ハナ")
        val fallbackPhrases = SerifuFrontend.fallbackTextToPhrases("昨日、花。", readingDict = dict)
        assertEquals("* k i n o : , * h a n a .", SerifuFrontend.toString(fallbackPhrases))
        val fbModel = SerifuFrontend.toModel(fallbackPhrases)
        assertTrue(fbModel.drop.contains(SerifuFrontend.DROP_UNKNOWN))
    }

    @Test
    fun splitSentencesRespectsExplicitMarkupAndPunctuation() {
        val text = "今日は[橋|はし|2|が]綺麗です。明日は[箸|はし|1|が]要ります！"
        val split = SerifuFrontend.splitSentences(text)
        assertEquals(2, split.size)
        assertEquals("今日は[橋|はし|2|が]綺麗です。", split[0])
        assertEquals("明日は[箸|はし|1|が]要ります！", split[1])
    }

    // ------------------------------------------------------------------
    // 3. SerifuTtsEngine lifecycle, synthesis, leveling, voice & cancel
    // ------------------------------------------------------------------

    @Test
    fun engineSynthesizesWithG2pAndExplicitAccentAndAppliesGainLimiting() = runTest {
        val modelDir = createDummySerifuModelDir()
        val backend = FakeSerifuBackend()
        val reader = FakeJapaneseReader(
            mapping = mapOf("昨日、花。" to "キノウ_ハナ'。"),
        )
        val engine = SerifuTtsEngine(backend = backend, readingConverter = reader)

        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(
                preferredBackend = EngineBackend.CPU,
                cpuThreads = 4,
                serifuSpeed = 1.1f,
                serifuSteps = 4,
                serifuSeed = 7L,
                serifuJaReadingMode = Qwen3JaReadingMode.AUTO,
                defaultVoiceId = "Toya",
            ),
        )
        assertTrue(engine.isReady)
        assertEquals(1, reader.initCalls)
        assertEquals(listOf("Shiori", "Nagi", "Koharu", "Rin", "Toya", "Gen"), engine.availableVoiceIds())

        // 1) Normal sentence via Mecari/yomi G2P using default voice Toya (index=4)
        val chunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "u1", segIndex = 0, text = "昨日、花。"),
            AtomicBoolean(false),
        ).toList()
        assertTrue(chunks.isNotEmpty())
        assertTrue(chunks.last().isLast)
        assertEquals(24_000, chunks.first().sampleRate)
        assertEquals(1, backend.capturedCalls.size)
        assertEquals(4, backend.capturedCalls[0].voiceIndex)
        assertEquals(1.1f, backend.capturedCalls[0].speed, 0.001f)
        assertEquals(4, backend.capturedCalls[0].steps)
        assertEquals(7L, backend.capturedCalls[0].seed)

        // 2) Live voice switch to Gen (index=5) + explicit accent markup
        engine.setActiveVoice("Gen")
        val explicitChunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "u2", segIndex = 0, text = "[橋|はし|2|が]と[箸|はし|1|が]。"),
            AtomicBoolean(false),
        ).toList()
        assertTrue(explicitChunks.isNotEmpty())
        assertEquals(5, backend.capturedCalls[1].voiceIndex)

        // 3) Per-request voice override by Japanese name ("凛" -> index 3) + speechRate override
        engine.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "u3",
                segIndex = 0,
                text = "serifu: h a sh i ] .",
                voiceId = "凛",
                speechRate = 0.85f,
            ),
            AtomicBoolean(false),
        ).toList()
        assertEquals(3, backend.capturedCalls[2].voiceIndex)
        assertEquals(0.85f, backend.capturedCalls[2].speed, 0.001f)

        // 4) Barge-in cancellation stops emission immediately
        val cancelled = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "u4", segIndex = 0, text = "昨日、花。"),
            AtomicBoolean(true),
        ).toList()
        assertTrue(cancelled.isEmpty())

        engine.release()
        assertFalse(engine.isReady)
        assertTrue(backend.closed)
        assertTrue(reader.closed)
    }

    @Test
    fun applyLevelAppliesFixedGainAndPreventsClipping() {
        // Quiet audio -> scaled strictly by gain (0.7)
        val quiet = SerifuTtsEngine.applyLevel(floatArrayOf(0.5f, -0.5f), gain = 0.7f, limit = 0.98f)
        assertEquals(0.35f, quiet[0], 1e-5f)
        assertEquals(-0.35f, quiet[1], 1e-5f)

        // Hot audio (>1.0 after gain) -> globally scaled down to peak == limit (0.98)
        val hot = SerifuTtsEngine.applyLevel(floatArrayOf(2.0f, -1.0f), gain = 0.7f, limit = 0.98f)
        assertEquals(0.98f, abs(hot[0]), 1e-5f)
        assertEquals(0.49f, abs(hot[1]), 1e-5f)
    }

    // ------------------------------------------------------------------
    // 4. Storage, Catalog, Registry, Voice, SystemTTS, Backend & UI checks
    // ------------------------------------------------------------------

    @Test
    fun modelStorageManagerFiltersSerifuHfFilesAndEvaluatesReadiness() {
        val nodes = listOf(
            HfTreeNode(type = "file", path = "README.md", size = 6635),
            HfTreeNode(type = "file", path = "LICENSE", size = 3920),
            HfTreeNode(type = "file", path = "config.json", size = 3782),
            HfTreeNode(type = "file", path = "models/text.onnx", size = 16_950_835),
            HfTreeNode(type = "file", path = "models/step.onnx", size = 70_458_260),
            HfTreeNode(type = "file", path = "models/decoder.onnx", size = 43_606_631),
            HfTreeNode(type = "file", path = "models/reading.json", size = 2_735_119),
            HfTreeNode(type = "file", path = "models/reading.onnx", size = 10_087_834),
            HfTreeNode(type = "file", path = "models/reader.onnx", size = 6_772_742),
            HfTreeNode(type = "file", path = "models/reader.json", size = 647_084),
            HfTreeNode(type = "file", path = "examples/01-Shiori.json", size = 551),
            HfTreeNode(type = "file", path = "reference/serifu_voice.py", size = 14_797),
        )
        val selected = ModelStorageManager.selectDownloadableFiles(SerifuTtsEngine.ENGINE_ID, nodes)
        assertEquals(
            setOf(
                "config.json",
                "models/text.onnx",
                "models/step.onnx",
                "models/decoder.onnx",
                "models/reading.json",
            ),
            selected.map { it.path }.toSet(),
        )

        val modelsRoot = tempFolder.newFolder("models_root_serifu")
        val manager = ModelStorageManager(modelsRootDir = modelsRoot)
        try {
            val notInstalled = manager.state.value.models.first { it.engineId == SerifuTtsEngine.ENGINE_ID }
            assertEquals(ModelReadiness.NOT_INSTALLED, notInstalled.readiness)
            assertEquals(SerifuTtsEngine.DEFAULT_REPO_ID, notInstalled.defaultSourceUrl)
            assertTrue(notInstalled.sourceHint.contains("CC BY-SA 4.0"))

            val serifuDir = File(modelsRoot, SerifuTtsEngine.ENGINE_ID).apply { mkdirs() }
            val sub = File(serifuDir, "models").apply { mkdirs() }
            File(serifuDir, "config.json").writeText("{}")
            File(sub, "text.onnx").writeBytes(ByteArray(16))
            File(sub, "step.onnx").writeBytes(ByteArray(16))
            File(sub, "decoder.onnx").writeBytes(ByteArray(16))
            manager.refreshAll()

            val readyInfo = manager.state.value.models.first { it.engineId == SerifuTtsEngine.ENGINE_ID }
            assertEquals(ModelReadiness.READY, readyInfo.readiness)
        } finally {
            manager.release()
        }
    }

    @Test
    fun registryVoiceCatalogSystemTtsAndDashboardIntegration() {
        val registry = EngineRegistry()
        assertTrue(SerifuTtsEngine.ENGINE_ID in registry.availableEngineIds())
        assertNotNull(registry.create(SerifuTtsEngine.ENGINE_ID))

        assertEquals(6, EngineVoiceCatalog.SERIFU_VOICES.size)
        assertEquals(
            listOf("Shiori", "Nagi", "Koharu", "Rin", "Toya", "Gen"),
            EngineVoiceCatalog.SERIFU_VOICES.map { it.id },
        )
        assertEquals("Shiori", EngineVoiceCatalog.defaultVoiceIdFor(SerifuTtsEngine.ENGINE_ID))

        val rec = EngineLaunchParams.recommendedForEngine(SerifuTtsEngine.ENGINE_ID)
        assertEquals(SerifuTtsEngine.ENGINE_ID, rec.engineId)
        assertEquals(EngineBackend.CPU, rec.backend)
        assertEquals(4, rec.serifuSteps)
        assertEquals("Shiori", rec.selectedVoiceId)
        assertTrue(rec.compactTag().contains("s4"))

        // Dashboard chip visibility
        val visible = selectVisibleDashboardEngines(ServerUiState().availableEngines)
        assertTrue(SerifuTtsEngine.ENGINE_ID in visible)

        // System TTS language mapping (Japanese-only)
        assertEquals(
            TextToSpeech.LANG_COUNTRY_AVAILABLE,
            SystemTtsLocaleVoiceMapper.checkLanguageAvailability(SerifuTtsEngine.ENGINE_ID, "jpn", "JPN"),
        )
        assertEquals(
            TextToSpeech.LANG_NOT_SUPPORTED,
            SystemTtsLocaleVoiceMapper.checkLanguageAvailability(SerifuTtsEngine.ENGINE_ID, "eng", "USA"),
        )
        val voiceOpts = SystemTtsLocaleVoiceMapper.listVoiceOptionsForEngine(
            engineId = SerifuTtsEngine.ENGINE_ID,
            modelDir = null,
            voiceDirs = emptyList(),
        )
        assertEquals(6, voiceOpts.size)

        // Effective backend resolver reports CPU-only even if NPU was requested
        val backendInfo = EffectiveBackendResolver.resolve(
            engineId = SerifuTtsEngine.ENGINE_ID,
            params = rec.copy(backend = EngineBackend.QNN_HTP),
        )
        assertEquals(AcceleratorKind.CPU, backendInfo.actualAccelerator)
        assertNotNull(backendInfo.fallbackNote)

        // AutoDetectEngineSelector detects Serifu TTS when model directory is ready
        val autoRoot = tempFolder.newFolder("autodetect_serifu")
        val serifuDir = File(autoRoot, SerifuTtsEngine.ENGINE_ID).apply { mkdirs() }
        val models = File(serifuDir, "models").apply { mkdirs() }
        File(models, "text.onnx").writeBytes(ByteArray(8))
        File(models, "step.onnx").writeBytes(ByteArray(8))
        File(models, "decoder.onnx").writeBytes(ByteArray(8))
        val detected = AutoDetectEngineSelector.resolveEffectiveConfig(
            explicitParams = null,
            modelsRootDirs = listOf(autoRoot),
            hasNativePhonon = false,
            hasNativeIrodoriCpu = false,
            hasExternalTtsEngine = false,
        )
        assertNotNull(detected)
        assertEquals(SerifuTtsEngine.ENGINE_ID, detected!!.launchParams.engineId)
        assertTrue(detected.isAutoDetected)
        assertNull(
            AutoDetectEngineSelector.resolveEffectiveConfig(
                explicitParams = null,
                modelsRootDirs = listOf(tempFolder.newFolder("empty_root")),
                hasNativePhonon = false,
                hasNativeIrodoriCpu = false,
                hasExternalTtsEngine = false,
            ),
        )
    }
}
