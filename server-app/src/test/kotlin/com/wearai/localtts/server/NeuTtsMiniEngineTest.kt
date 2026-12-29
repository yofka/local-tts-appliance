package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.EnglishToKatakanaConverter
import com.wearai.localtts.server.engine.JapaneseTextNormalizer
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
        var spokenSegments = mutableListOf<String>()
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
            spokenSegments.add(text)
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

    @Test
    fun normalizePhoneNumbersConvertsJapaneseHyphenatedPhonesWithoutBreakingDatesOrRanges() {
        // Domestic 3-group landlines, mobile, IP, toll-free, navi-dial
        assertEquals("代表は03 1234 5678です。", JapaneseTextNormalizer.normalizePhoneNumbers("代表は03-1234-5678です。"))
        assertEquals("携帯090 1234 5678まで", JapaneseTextNormalizer.normalizePhoneNumbers("携帯090-1234-5678まで"))
        assertEquals("080 9876 5432と070 1111 2222", JapaneseTextNormalizer.normalizePhoneNumbers("080-9876-5432と070-1111-2222"))
        assertEquals("IP電話050 3333 4444", JapaneseTextNormalizer.normalizePhoneNumbers("IP電話050-3333-4444"))
        assertEquals("フリーダイヤル0120 123 456", JapaneseTextNormalizer.normalizePhoneNumbers("フリーダイヤル0120-123-456"))
        assertEquals("0800 123 4567 / 0570 012 345", JapaneseTextNormalizer.normalizePhoneNumbers("0800-123-4567 / 0570-012-345"))
        assertEquals("011 234 5678 / 0422 12 3456 / 04992 2 1234", JapaneseTextNormalizer.normalizePhoneNumbers("011-234-5678 / 0422-12-3456 / 04992-2-1234"))

        // Parenthesized area codes, international +81, full-width digits/hyphens, Unicode dashes, ranges
        assertEquals("連絡先: 03 1234 5678", JapaneseTextNormalizer.normalizePhoneNumbers("連絡先: (03)1234-5678"))
        assertEquals("連絡先: 03 1234 5678", JapaneseTextNormalizer.normalizePhoneNumbers("連絡先: （03） 1234-5678"))
        assertEquals("連絡先: (03 1234 5678)", JapaneseTextNormalizer.normalizePhoneNumbers("連絡先: (03-1234-5678)"))
        assertEquals("+81 3 1234 5678 / +81 90 1234 5678", JapaneseTextNormalizer.normalizePhoneNumbers("+81-3-1234-5678 / +81-90-1234-5678"))
        assertEquals("03 1234 5678と090 1234 5678", JapaneseTextNormalizer.normalizePhoneNumbers("０３－１２３４－５６７８と090‐1234−5678"))
        assertEquals("03 1234 5678〜03 9999 8888", JapaneseTextNormalizer.normalizePhoneNumbers("03-1234-5678〜03-9999-8888"))

        // Preserves inline delivery tags
        assertEquals(
            "[calm, 03-1234-5678]お問い合わせは03 1234 5678まで。",
            JapaneseTextNormalizer.normalizePhoneNumbers("[calm, 03-1234-5678]お問い合わせは03-1234-5678まで。"),
        )

        // Must NOT corrupt ISO dates, short dates, negative numbers, ranges, postal codes, or longer IDs
        val preservedCases = listOf(
            "今日は2026-12-27です。",
            "日付は1999-01-05から2026-12-27まで。",
            "期間は01-27から03-12です。",
            "米国式日付05-01-2026",
            "気温は-5℃、差分は-12.5、残高-100円",
            "範囲は10-20および0-100です。",
            "番号1-2-3と01-02-03",
            "〒123-4567 東京都、060-0001 札幌市",
            "カード0123-4567-8901-2345",
            "コード03-1234-5678-9およびID-03-1234-5678とAB03-1234-5678",
            "マイナス付き-03-1234-5678と無効番号0000-12-3456",
        )
        for (sample in preservedCases) {
            assertEquals("Must preserve untouched: $sample", sample, JapaneseTextNormalizer.normalizePhoneNumbers(sample))
        }

        // Full JapaneseTextNormalizer.normalize() also converts phone numbers while keeping ISO dates intact
        assertEquals(
            "2026-12-27 14時30分に03 1234 5678へ連絡してください。",
            JapaneseTextNormalizer.normalize("2026-12-27 14:30に03-1234-5678へ連絡してください。"),
        )
    }

    @Test
    fun katakanaDictionaryAndConverterHandleNeuTtsProperNounsPhrasesAndEdgeCases() {
        val assetTsv = File("src/main/assets/ja_katakana/en_katakana_words.tsv")
        assertTrue("Bundled en_katakana_words.tsv must exist", assetTsv.isFile)
        val count = EnglishToKatakanaConverter.loadFromFile(assetTsv)
        assertTrue("Expected >8900 entries after enrichment, got $count", count > 8900)

        // Core proper nouns from 2026-12-27 NeuTTS Mini 1 Japanese benchmark (including mixed/upper/lower cases)
        assertEquals(
            "ユニティとギットハブとチャットジーピーティーをマックブック エアーで使います。",
            EnglishToKatakanaConverter.convert("UnityとGitHubとChatGPTをMacBook Airで使います。"),
        )
        assertEquals("ユニティとユニティ", EnglishToKatakanaConverter.convert("unityとUNITY"))
        assertEquals("ギットハブとギットハブ", EnglishToKatakanaConverter.convert("githubとGITHUB"))
        assertEquals("チャットジーピーティーとチャットジーピーティー", EnglishToKatakanaConverter.convert("chatgptとCHATGPT"))
        assertEquals("マックブック エアーとマックブック エアー", EnglishToKatakanaConverter.convert("macbook airとMACBOOK　AIR"))

        // Multi-word phrases, special punctuation, and newly added modern dev/AI terms
        assertEquals("ユニティのシーシャープとシープラスプラス", EnglishToKatakanaConverter.convert("UnityのC#とC++"))
        assertEquals("ブイエスコードとネクストジェーエスとノードジェーエス", EnglishToKatakanaConverter.convert("VS CodeとNext.jsとNode.js"))
        assertEquals("ギットハブ コパイロットとジーピーティー4オー", EnglishToKatakanaConverter.convert("GitHub CopilotとGPT-4o"))
        assertEquals("クロードとノーションとカーソルとオラマ", EnglishToKatakanaConverter.convert("ClaudeとNotionとCursorとOllama"))
        assertEquals("パイトーチとテンソルフローとハギングフェイス", EnglishToKatakanaConverter.convert("PyTorchとTensorFlowとHuggingFace"))
        assertEquals("ラインでエックスコードとコトリンを共有", EnglishToKatakanaConverter.convert("LINEでXcodeとKotlinを共有"))

        // Case-sensitive short acronyms vs lowercase English words & Celsius guard
        assertEquals("アイティー企業のピーシーとティーブイ", EnglishToKatakanaConverter.convert("IT企業のPCとTV"))
        assertEquals("イット イズ グッド", EnglishToKatakanaConverter.convert("it is good"))
        assertEquals("室温は24度で4ケー出力のブイ2です。", EnglishToKatakanaConverter.convert("室温は24°Cで4k出力のv2です。"))
    }

    @Test
    fun neuTtsPrepareTextAndSynthesizeApplyJapaneseGuardsOnlyForJa() = runTest {
        val assetTsv = File("src/main/assets/ja_katakana/en_katakana_words.tsv")
        if (assetTsv.isFile) {
            EnglishToKatakanaConverter.loadFromFile(assetTsv)
        }

        // Default NeuTTS mode (enableJapaneseNormalization = false):
        // Keeps dates/times/currency/decimals/% for built-in Open JTalk, while fixing phone numbers & English proper nouns.
        val defaultPrepared = NeuTtsMiniEngine.prepareTextForSynthesis(
            rawText = "2026-12-27 14:30に¥1,500(78.5%)。連絡は03-1234-5678、環境はMacBook AirでUnityとGitHubとChatGPT。ひとけがない。",
            language = "ja",
            enableJapaneseNormalization = false,
        )
        assertTrue("ISO date must stay intact for Open JTalk: $defaultPrepared", defaultPrepared.contains("2026-12-27"))
        assertTrue("Time must stay intact for Open JTalk: $defaultPrepared", defaultPrepared.contains("14:30"))
        assertTrue("Currency/decimal/% must stay intact: $defaultPrepared", defaultPrepared.contains("¥1,500(78.5%)"))
        assertTrue("Hyphenated phone must become space-separated: $defaultPrepared", defaultPrepared.contains("03 1234 5678"))
        assertTrue("MacBook Air must become katakana: $defaultPrepared", defaultPrepared.contains("マックブック エアー"))
        assertTrue("Unity/GitHub/ChatGPT must become katakana: $defaultPrepared", defaultPrepared.contains("ユニティとギットハブとチャットジーピーティー"))
        assertTrue("Hiragana disambiguation must stay untouched: $defaultPrepared", defaultPrepared.contains("ひとけがない。"))

        // External normalization ON (enableJapaneseNormalization = true): also normalizes slash dates/time/currency + phone + katakana
        val fullPrepared = NeuTtsMiniEngine.prepareTextForSynthesis(
            rawText = "12/27 14:30に090-1234-5678へ電話。UnityとMacBook Airを確認。",
            language = "ja",
            enableJapaneseNormalization = true,
        )
        assertTrue(fullPrepared.contains("12月27日"))
        assertTrue(fullPrepared.contains("14時30分"))
        assertTrue(fullPrepared.contains("090 1234 5678"))
        assertTrue(fullPrepared.contains("ユニティ"))
        assertTrue(fullPrepared.contains("マックブック エアー"))

        // Non-Japanese language must NOT run Japanese phone or katakana normalization
        val enRaw = "Call 03-1234-5678 on MacBook Air with Unity, GitHub, and ChatGPT."
        assertEquals(
            enRaw,
            NeuTtsMiniEngine.prepareTextForSynthesis(enRaw, language = "en", enableJapaneseNormalization = true),
        )
        assertEquals(
            enRaw,
            NeuTtsMiniEngine.prepareTextForSynthesis(enRaw, language = "es", enableJapaneseNormalization = false),
        )
    }

    @Test
    fun splitForMaxDurationEnforces30SecondGuardWithSentenceClauseAndPhoneSafety() {
        // 1. Short Japanese stays in a single segment for lowest TTFA
        val shortJa = "こんにちは。今日はいい天気ですね。"
        assertEquals(listOf(shortJa), NeuTtsMiniEngine.splitForMaxDuration(shortJa, language = "ja"))

        // 2. Multi-sentence text where s1 (45 chars) + s2 (65 chars) > budget must split AT sentence boundary, never mid-sentence
        val s1 = "本日はスマートフォン上でローカル音声合成エンジンの動作検証を実施します。"
        val s2 = "長い文章を入力した場合でも三十秒の上限を超えないように文の区切りで安全に分割して連続合成できることを確認しています。"
        val twoSentenceSplits = NeuTtsMiniEngine.splitForMaxDuration(s1 + s2, language = "ja")
        assertEquals(listOf(s1, s2), twoSentenceSplits)

        // 3. Kanji-heavy Japanese text under 100 chars still splits when conservative mora estimate exceeds 20s budget
        val kanjiHeavy = "国際連合安全保障理事会常任理事国会議開催決定通知書受領確認報告書作成完了報告。" +
            "経済産業省資源エネルギー庁電力供給安定化対策本部緊急連絡体制構築計画承認完了。"
        val kanjiSplits = NeuTtsMiniEngine.splitForMaxDuration(kanjiHeavy, language = "ja")
        assertTrue("Kanji-heavy text must split into >=2 segments, got $kanjiSplits", kanjiSplits.size >= 2)
        for (seg in kanjiSplits) {
            val estSec = NeuTtsMiniEngine.estimateSpeechDurationSeconds(seg, language = "ja")
            assertTrue("Segment exceeded target 20s (got ${estSec}s): $seg", estSec <= NeuTtsMiniEngine.TARGET_MAX_DURATION_SEC)
            assertTrue("Segment must stay well below 30s hard cap", estSec < NeuTtsMiniEngine.HARD_MAX_DURATION_SEC)
        }

        // 4. Quoted sentence keeps closing bracket attached to the preceding sentence
        val quoted = "「こんにちは、これは最初の発話テストです。」と案内しました。" +
            "続いて二番目の案内では長い説明文を読み上げて、閉じ括弧が次のチャンクの先頭に孤立しないことを確認します。"
        val quotedSplits = NeuTtsMiniEngine.splitForMaxDuration(quoted, maxChars = 45, language = "ja")
        assertTrue(quotedSplits.size >= 2)
        assertFalse("Closing bracket must not orphan at chunk start: $quotedSplits", quotedSplits.any { it.startsWith("」") })

        // 5. Long single sentence without '。' splits along '、' and keeps space-separated phone numbers intact
        val longClause = "お問い合わせ窓口は平日午前九時から午後六時まで受け付けております、" +
            "お急ぎの場合は代表番号03 1234 5678または携帯番号090 1234 5678までご連絡ください、" +
            "担当者が折り返しご案内いたします"
        val clauseSplits = NeuTtsMiniEngine.splitForMaxDuration(longClause, maxChars = 60, language = "ja")
        assertTrue(clauseSplits.size >= 2)
        assertTrue("Phone 03 1234 5678 must not be split across chunks: $clauseSplits", clauseSplits.any { it.contains("03 1234 5678") })
        assertTrue("Phone 090 1234 5678 must not be split across chunks: $clauseSplits", clauseSplits.any { it.contains("090 1234 5678") })
        for (seg in clauseSplits) {
            assertTrue("Clause segment length=${seg.length} > 60: $seg", seg.length <= 60)
            assertTrue(NeuTtsMiniEngine.estimateSpeechDurationSeconds(seg, "ja") <= NeuTtsMiniEngine.TARGET_MAX_DURATION_SEC)
        }

        // 6. Unbroken 220-char kana string splits safely without orphan small kana or prolonged sound marks
        val unbroken = "コンピュータネットワークオーディオストリーミング".repeat(10)
        val hardSplits = NeuTtsMiniEngine.splitForMaxDuration(unbroken, maxChars = 60, language = "ja")
        assertTrue(hardSplits.size >= 4)
        for (seg in hardSplits) {
            assertTrue(seg.length <= 60)
            assertFalse("Must not start chunk with prolonged mark 'ー': $seg", seg.startsWith("ー"))
            assertFalse("Must not start chunk with small kana 'ュ': $seg", seg.startsWith("ュ"))
            assertTrue(NeuTtsMiniEngine.estimateSpeechDurationSeconds(seg, "ja") <= NeuTtsMiniEngine.TARGET_MAX_DURATION_SEC)
        }

        // 7. English multi-sentence paragraph splits at '.' without breaking decimals (3.14) or versions (v2.0)
        val longEn = "Version v2.0 uses pi 3.14 for calibration and achieves ultra-low latency on mobile CPUs. " +
            "Every single synthesis call is capped at thirty seconds by the native runtime engine. " +
            "Therefore long paragraphs must be segmented cleanly at sentence boundaries without splitting numbers."
        val enSplits = NeuTtsMiniEngine.splitForMaxDuration(longEn, maxChars = 120, language = "en")
        assertTrue("Long English should split into >=2 segments: $enSplits", enSplits.size >= 2)
        assertTrue("Decimal 3.14 must stay intact: $enSplits", enSplits.any { it.contains("3.14") })
        assertTrue("Version v2.0 must stay intact: $enSplits", enSplits.any { it.contains("v2.0") })
        for (seg in enSplits) {
            assertTrue(seg.length <= 120)
            assertTrue(NeuTtsMiniEngine.estimateSpeechDurationSeconds(seg, "en") <= NeuTtsMiniEngine.TARGET_MAX_DURATION_SEC)
        }
    }

    @Test
    fun synthesizeStreamAppliesNeuTtsPreprocessingAndSplitsLongJapaneseUtterance() = runTest {
        val assetTsv = File("src/main/assets/ja_katakana/en_katakana_words.tsv")
        if (assetTsv.isFile) {
            EnglishToKatakanaConverter.loadFromFile(assetTsv)
        }
        val modelDir = createValidModelDir()
        val bundledDir = tempFolder.newFolder("neutts_long_${System.nanoTime()}")
        File(bundledDir, "haruka.mtv").writeBytes(byteArrayOf(10, 20))

        val fake = FakeNeuTtsBackend(bundledDir, chunksToEmit = 2)
        val engine = NeuTtsMiniEngine(backend = fake)
        engine.initialize(
            modelDir = modelDir,
            config = EngineLaunchParams.recommendedForEngine(NeuTtsMiniEngine.ENGINE_ID).toRuntimeConfig(),
        )

        val longText = "本日は2026-12-27の定例連絡です。MacBook Air上でUnityとGitHubとChatGPTを使った開発環境を構築しました。" +
            "緊急連絡先は03-1234-5678、携帯は090-1234-5678、フリーダイヤルは0120-123-456です。" +
            "長文の音声合成でも三十秒の上限を超えないように、文の区切りで自動的に複数チャンクへ安全に分割されます。"
        val chunks = engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "u-long",
                segIndex = 0,
                text = longText,
                language = "ja",
                voiceId = "haruka",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()

        assertTrue("Long Japanese input should invoke speakStream multiple times", fake.spokenSegments.size >= 2)
        val combinedSpoken = fake.spokenSegments.joinToString("")
        assertTrue(combinedSpoken.contains("2026-12-27"))
        assertTrue(combinedSpoken.contains("03 1234 5678"))
        assertTrue(combinedSpoken.contains("090 1234 5678"))
        assertTrue(combinedSpoken.contains("0120 123 456"))
        assertTrue(combinedSpoken.contains("マックブック エアー"))
        assertTrue(combinedSpoken.contains("ユニティ"))
        assertTrue(combinedSpoken.contains("ギットハブ"))
        assertTrue(combinedSpoken.contains("チャットジーピーティー"))
        assertFalse(combinedSpoken.contains("03-1234-5678"))
        assertFalse(combinedSpoken.contains("GitHub"))
        for (seg in fake.spokenSegments) {
            assertTrue(
                "Each native call must stay safely below 30s: $seg",
                NeuTtsMiniEngine.estimateSpeechDurationSeconds(seg, "ja") <= NeuTtsMiniEngine.TARGET_MAX_DURATION_SEC,
            )
        }
        assertEquals(fake.spokenSegments.size * 2 + 1, chunks.size)
        assertTrue(chunks.last().isLast)
        engine.release()
    }

    @Test
    fun v210BuiltinVoicesAndLanguageDefaultsAreRegistered() {
        val ids = NeuTtsMiniEngine.BUILTIN_VOICES.map { it.id }.toSet()
        assertTrue(ids.containsAll(listOf("haruka", "ren", "kenji", "nora", "arthur", "valeria", "javier")))
        assertEquals("haruka", NeuTtsMiniEngine.defaultVoiceIdForLanguage("ja"))
        assertEquals("nora", NeuTtsMiniEngine.defaultVoiceIdForLanguage("en"))
        assertEquals("valeria", NeuTtsMiniEngine.defaultVoiceIdForLanguage("es"))
    }
}
