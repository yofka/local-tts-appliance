package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.EnglishToKatakanaConverter
import com.wearai.localtts.server.engine.Lfm3AudioGgufEngine
import com.wearai.localtts.server.engine.Lfm3BenchmarkPresets
import com.wearai.localtts.server.engine.LlamaCppTtsRuntimeBackend
import com.wearai.localtts.server.engine.PcmAudioChunk
import com.wearai.localtts.server.model.HfTreeNode
import com.wearai.localtts.server.model.ModelReadiness
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.systemtts.AutoDetectEngineSelector
import com.wearai.localtts.server.systemtts.SystemTtsLocaleVoiceMapper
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
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

class Lfm3AudioGgufEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeLlamaCppBackend(
        private val chunks: List<FloatArray> = listOf(
            FloatArray(1920) { i -> kotlin.math.sin(i * 0.05).toFloat() * 0.4f },
            FloatArray(1920) { i -> kotlin.math.sin(i * 0.08).toFloat() * 0.4f },
        ),
        private val onAfterChunkEmitted: ((Int) -> Unit)? = null,
    ) : LlamaCppTtsRuntimeBackend {
        override val sampleRate: Int = 24_000
        override val diagnostics: String = "FakeLfm3 (CPU)"

        var loadedModelDir: File? = null
        var loadedConfig: EngineRuntimeConfig? = null
        var lastPrompt: String = ""
        var lastLanguage: String = ""
        var lastTemperature: Float = -1f
        var lastSeed: Long = -1L
        var released: Boolean = false
        @Volatile
        var chunksEmitted: Int = 0

        override fun load(modelDir: File, config: EngineRuntimeConfig) {
            loadedModelDir = modelDir
            loadedConfig = config
        }

        override fun speakStream(
            prompt: String,
            language: String,
            temperature: Float,
            seed: Long,
            maxFrames: Int,
            onFloatChunk: (FloatArray) -> Boolean,
        ) {
            lastPrompt = prompt
            lastLanguage = language
            lastTemperature = temperature
            lastSeed = seed
            chunksEmitted = 0
            for (chunk in chunks) {
                chunksEmitted++
                if (!onFloatChunk(chunk)) break
                onAfterChunkEmitted?.invoke(chunksEmitted)
            }
        }

        override fun close() {
            released = true
        }
    }

    private fun createModelDir(vararg fileNames: String): File {
        val dir = tempFolder.newFolder("lfm3_model_${System.nanoTime()}")
        fileNames.forEach { name ->
            File(dir, name).writeBytes(byteArrayOf(0x47, 0x47, 0x55, 0x46))
        }
        return dir
    }

    @Test
    fun buildTtsPromptMatchesOfficialLfm3ChatTemplate() {
        val jaPrompt = Lfm3AudioGgufEngine.buildTtsPrompt(
            text = "こんにちは、世界。",
            languageCode = "ja",
            gender = "female",
        )
        assertEquals(
            "<|startoftext|><|im_start|>system\n" +
                "Perform TTS in Japanese using a female voice.<|im_end|>\n" +
                "<|im_start|>user\n" +
                "こんにちは、世界。<|im_end|>\n" +
                "<|im_start|>assistant\n" +
                "<|audio_start|>",
            jaPrompt,
        )

        val ukPrompt = Lfm3AudioGgufEngine.buildTtsPrompt(
            text = "Mind the gap.",
            languageCode = "en-gb",
            gender = "male",
        )
        assertTrue(ukPrompt.contains("Perform TTS in British English using a male voice."))
        assertTrue(ukPrompt.endsWith("<|audio_start|>"))
    }

    @Test
    fun resolveModelPairPrioritizesQ40AndHonorsOverrides() {
        val dir = createModelDir(
            "LFM3-Audio-2B-Q8_0.gguf",
            "LFM3-Audio-2B-Q4_K_M.gguf",
            "LFM3-Audio-2B-Q4_0.gguf",
            "mmproj-LFM3-Audio-2B-Q8_0.gguf",
            "mmproj-LFM3-Audio-2B-Q4_0.gguf",
        )

        val (defaultBackbone, defaultMmproj) = Lfm3AudioGgufEngine.resolveModelPair(dir)
        assertEquals("LFM3-Audio-2B-Q4_0.gguf", defaultBackbone.name)
        assertEquals("mmproj-LFM3-Audio-2B-Q4_0.gguf", defaultMmproj.name)

        val (overrideBackbone, overrideMmproj) = Lfm3AudioGgufEngine.resolveModelPair(
            modelDir = dir,
            backboneOverride = "LFM3-Audio-2B-Q8_0.gguf",
            mmprojOverride = "mmproj-LFM3-Audio-2B-Q8_0.gguf",
        )
        assertEquals("LFM3-Audio-2B-Q8_0.gguf", overrideBackbone.name)
        assertEquals("mmproj-LFM3-Audio-2B-Q8_0.gguf", overrideMmproj.name)
    }

    @Test
    fun synthesizeStreamEmits24kHzPcm16AndSupportsBargeIn() = runTest {
        val modelDir = createModelDir("LFM3-Audio-2B-Q4_0.gguf", "mmproj-LFM3-Audio-2B-Q4_0.gguf")
        val fakeBackend = FakeLlamaCppBackend()
        val engine = Lfm3AudioGgufEngine(backend = fakeBackend)

        engine.initialize(
            modelDir = modelDir,
            config = EngineLaunchParams.recommendedForEngine(Lfm3AudioGgufEngine.ENGINE_ID).toRuntimeConfig(),
        )
        assertTrue(engine.isReady)
        assertEquals(24_000, engine.capabilities.nativeSampleRate)
        assertFalse(engine.capabilities.requiresReferenceAudio)

        engine.setActiveVoice("ja_male")
        val normalCancelFlag = AtomicBoolean(false)
        val chunks: List<PcmAudioChunk> = engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "utt-1",
                segIndex = 0,
                text = "テスト発話です。",
                language = "auto",
                voiceId = "default",
            ),
            cancelFlag = normalCancelFlag,
        ).toList()

        assertFalse("Normal completion must not set cancelFlag", normalCancelFlag.get())
        assertEquals(3, chunks.size) // 2 audio frames + 1 final marker
        assertEquals(0, chunks[0].seqNo)
        assertEquals(1920 * 2, chunks[0].pcmBytes.size)
        assertFalse(chunks[0].isLast)
        assertEquals(1, chunks[1].seqNo)
        assertTrue(chunks[2].isLast)
        assertTrue(fakeBackend.lastPrompt.contains("Perform TTS in Japanese using a male voice."))

        // Barge-in cancellation during streaming
        val cancelFlag = AtomicBoolean(false)
        val firstChunkCancelled = CountDownLatch(1)
        val multiChunkBackend = FakeLlamaCppBackend(
            chunks = List(5) { FloatArray(1920) { 0.25f } },
            onAfterChunkEmitted = { emitted ->
                if (emitted == 1) {
                    assertTrue(
                        "Collector should cancel after receiving the first chunk",
                        firstChunkCancelled.await(5, TimeUnit.SECONDS),
                    )
                }
            },
        )
        val cancelEngine = Lfm3AudioGgufEngine(backend = multiChunkBackend)
        cancelEngine.initialize(modelDir, EngineRuntimeConfig())
        val collected = ArrayList<PcmAudioChunk>()
        cancelEngine.synthesizeStream(
            request = EngineSynthesisRequest(uttId = "utt-2", segIndex = 0, text = "中断テスト"),
            cancelFlag = cancelFlag,
        ).collect { chunk ->
            collected.add(chunk)
            if (collected.size == 1) {
                cancelFlag.set(true)
                firstChunkCancelled.countDown()
            }
        }
        assertTrue(
            "Expected barge-in cancel before all 5 chunks (emitted=${multiChunkBackend.chunksEmitted})",
            multiChunkBackend.chunksEmitted < 5,
        )
        engine.release()
        assertTrue(fakeBackend.released)
    }

    @Test
    fun modelStorageManagerSelectsOnlyQ40PairByDefaultAndEvaluatesReadiness() {
        val hfNodes = listOf(
            HfTreeNode(type = "file", path = "LFM3-Audio-2B-BF16.gguf", size = 3_466_624_544L),
            HfTreeNode(type = "file", path = "LFM3-Audio-2B-F16.gguf", size = 3_466_624_544L),
            HfTreeNode(type = "file", path = "LFM3-Audio-2B-Q4_0.gguf", size = 1_049_613_856L),
            HfTreeNode(type = "file", path = "LFM3-Audio-2B-Q4_K_M.gguf", size = 1_099_626_016L),
            HfTreeNode(type = "file", path = "LFM3-Audio-2B-Q8_0.gguf", size = 1_846_236_704L),
            HfTreeNode(type = "file", path = "mmproj-LFM3-Audio-2B-Q4_0.gguf", size = 179_553_536L),
            HfTreeNode(type = "file", path = "mmproj-LFM3-Audio-2B-Q4_K_M.gguf", size = 172_418_048L),
            HfTreeNode(type = "file", path = "mmproj-LFM3-Audio-2B-Q8_0.gguf", size = 303_811_840L),
            HfTreeNode(type = "file", path = "README.md", size = 6103L),
        )

        val selected = ModelStorageManager.selectDownloadableFiles(Lfm3AudioGgufEngine.ENGINE_ID, hfNodes)
        assertEquals(
            setOf("LFM3-Audio-2B-Q4_0.gguf", "mmproj-LFM3-Audio-2B-Q4_0.gguf"),
            selected.map { it.path }.toSet(),
        )

        val root = tempFolder.newFolder("models_root")
        val lfmDir = File(root, Lfm3AudioGgufEngine.ENGINE_ID).apply { mkdirs() }
        val mgr = ModelStorageManager(root)

        File(lfmDir, "LFM3-Audio-2B-Q4_0.gguf").writeBytes(byteArrayOf(1, 2, 3, 4))
        mgr.refreshAll()
        val incomplete = mgr.state.value.models.first { it.engineId == Lfm3AudioGgufEngine.ENGINE_ID }
        assertEquals(ModelReadiness.INCOMPLETE, incomplete.readiness)

        File(lfmDir, "mmproj-LFM3-Audio-2B-Q4_0.gguf").writeBytes(byteArrayOf(1, 2, 3, 4))
        mgr.refreshAll()
        val ready = mgr.state.value.models.first { it.engineId == Lfm3AudioGgufEngine.ENGINE_ID }
        assertEquals(ModelReadiness.READY, ready.readiness)

        assertTrue(
            AutoDetectEngineSelector.isEngineReadyForAutoDetect(
                engineId = Lfm3AudioGgufEngine.ENGINE_ID,
                modelsRootDirs = listOf(root),
                hasNativePhonon = false,
                hasNativeIrodoriCpu = false,
                hasExternalTtsEngine = false,
                hasNativeLlamaCpp = true,
            ),
        )
    }

    @Test
    fun voiceCatalogSystemTtsAndCompactTagWorkForLfm3() {
        val voices = EngineVoiceCatalog.buildLfm3Voices()
        assertEquals(38, voices.size)
        assertEquals("ja_female", voices.first().id)

        val sysLangs = SystemTtsLocaleVoiceMapper.supportedLanguagesForEngine(Lfm3AudioGgufEngine.ENGINE_ID)
        assertTrue("ja" in sysLangs)
        assertTrue("en" in sysLangs)
        assertTrue("zh" in sysLangs)
        assertTrue("tr" in sysLangs)

        val openClParams = EngineLaunchParams.recommendedForEngine(Lfm3AudioGgufEngine.ENGINE_ID).copy(
            backend = EngineBackend.OPENCL,
            lfm3BackboneFile = "LFM3-Audio-2B-Q4_0.gguf",
            lfm3MmprojUseGpu = true,
        )
        val tag = openClParams.compactTag()
        assertTrue(tag.contains("OPENCL"))
        assertTrue(tag.contains("Q4_0"))
        assertTrue(tag.contains("ngl99"))
        assertTrue(tag.contains("mmGPU"))
    }

    @Test
    fun benchmarkPresetsCoverFastestAndHighQualityTop3Uniquely() {
        assertEquals(3, Lfm3BenchmarkPresets.FASTEST_TOP_3.size)
        assertEquals(3, Lfm3BenchmarkPresets.HIGH_QUALITY_TOP_3.size)
        assertEquals(6, Lfm3BenchmarkPresets.ALL.size)

        val recommended = EngineLaunchParams.recommendedForEngine(Lfm3AudioGgufEngine.ENGINE_ID)
        assertEquals(Lfm3BenchmarkPresets.F1_FASTEST_6T.id, Lfm3BenchmarkPresets.findMatching(recommended)?.id)

        val baseWithVoice = EngineLaunchParams(
            engineId = Lfm3AudioGgufEngine.ENGINE_ID,
            selectedVoiceId = "ja_male",
            lfm3Language = "en",
            lfm3Seed = 42L,
        )
        for (preset in Lfm3BenchmarkPresets.ALL) {
            val applied = preset.applyTo(baseWithVoice)
            assertEquals("ja_male", applied.selectedVoiceId)
            assertEquals("en", applied.lfm3Language)
            assertEquals(42L, applied.lfm3Seed)
            assertEquals(preset.id, Lfm3BenchmarkPresets.findMatching(applied)?.id)
        }
    }

    @Test
    fun englishToKatakanaConverterHandlesDictInflectionsAcronymsAndPhonics() {
        val assetTsv = File("src/main/assets/ja_katakana/en_katakana_words.tsv")
        assertTrue("Bundled en_katakana_words.tsv must exist", assetTsv.isFile)
        val count = EnglishToKatakanaConverter.loadFromFile(assetTsv)
        assertTrue("Expected >8000 entries, got $count", count > 8000)

        // Common dictionary words + modern AI terms
        assertEquals("今日はブルートゥースでミュージックをプレイします。", EnglishToKatakanaConverter.convert("今日はBluetoothでmusicをplayします。"))
        assertEquals("グーグルのジェミニとクロードをテストします。", EnglishToKatakanaConverter.convert("GoogleのGeminiとClaudeをtestします。"))
        assertEquals("スケジュールのアップデートをお願いします。", EnglishToKatakanaConverter.convert("scheduleのupdateをお願いします。"))
        // Acronyms, CamelCase, alphanumeric
        assertEquals("エルエフエム3 オーディオ 2ビーはオープンシーエル対応です。", EnglishToKatakanaConverter.convert("LFM3-Audio-2BはOpenCL対応です。"))
        assertEquals("エスキューエルとエイチディーエムアイ", EnglishToKatakanaConverter.convert("SQLとHDMI"))
        // Inflections
        val inflected = EnglishToKatakanaConverter.convert("meetingsとupdatedとApple's")
        assertFalse("No ASCII Latin should remain: $inflected", inflected.any { it in 'A'..'Z' || it in 'a'..'z' })
        // Unknown word phonics fallback
        val unknown = EnglishToKatakanaConverter.convert("ZyphraSynthを使って合成")
        assertFalse("Unknown English word should become katakana: $unknown", unknown.any { it in 'A'..'Z' || it in 'a'..'z' })
    }

    @Test
    fun lfm3EngineAppliesKatakanaEnglishOnlyForJapaneseVoice() = runTest {
        val assetTsv = File("src/main/assets/ja_katakana/en_katakana_words.tsv")
        if (assetTsv.isFile) {
            EnglishToKatakanaConverter.loadFromFile(assetTsv)
        }
        val modelDir = createModelDir("LFM3-Audio-2B-Q4_0.gguf", "mmproj-LFM3-Audio-2B-Q4_0.gguf")
        val fakeBackend = FakeLlamaCppBackend()
        val engine = Lfm3AudioGgufEngine(backend = fakeBackend)

        // Katakana English ON (default) + Japanese voice -> English words become katakana
        engine.initialize(
            modelDir = modelDir,
            config = EngineLaunchParams.recommendedForEngine(Lfm3AudioGgufEngine.ENGINE_ID).toRuntimeConfig(),
        )
        engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "utt-ja-en",
                segIndex = 0,
                text = "BluetoothでSpotifyのmusicを再生します。",
                language = "ja",
                voiceId = "ja_female",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertTrue("Japanese utterance should katakanize Bluetooth", fakeBackend.lastPrompt.contains("ブルートゥース"))
        assertTrue("Japanese utterance should katakanize music", fakeBackend.lastPrompt.contains("ミュージック"))
        assertFalse("No raw Bluetooth should remain in prompt", fakeBackend.lastPrompt.contains("Bluetooth"))

        // English voice -> English words stay untouched!
        engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "utt-en-only",
                segIndex = 0,
                text = "Bluetooth music playback is ready.",
                language = "en",
                voiceId = "en_female",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertTrue("English voice must keep raw English text", fakeBackend.lastPrompt.contains("Bluetooth music playback is ready."))

        // Katakana English OFF -> Japanese voice keeps raw English text
        engine.initialize(
            modelDir = modelDir,
            config = EngineLaunchParams.recommendedForEngine(Lfm3AudioGgufEngine.ENGINE_ID)
                .copy(lfm3KatakanaEnglish = false)
                .toRuntimeConfig(),
        )
        engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "utt-ja-native",
                segIndex = 0,
                text = "Bluetoothでmusicを再生します。",
                language = "ja",
                voiceId = "ja_female",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertTrue("Katakana OFF must preserve raw Bluetooth", fakeBackend.lastPrompt.contains("Bluetoothでmusicを再生します。"))
    }
}
