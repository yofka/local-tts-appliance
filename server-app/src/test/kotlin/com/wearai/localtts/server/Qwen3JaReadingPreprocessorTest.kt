package com.wearai.localtts.server

import com.wearai.localtts.server.engine.ChibiReaderMode
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.LongTailBenchmarkPresets
import com.wearai.localtts.server.engine.JapaneseKanaReadingConverter
import com.wearai.localtts.server.engine.JapaneseKanaReadingFormatter
import com.wearai.localtts.server.engine.JapaneseReadingConversionResult
import com.wearai.localtts.server.engine.MecariReadingToken
import com.wearai.localtts.server.engine.Qwen3JaReadingMode
import com.wearai.localtts.server.engine.Qwen3TtsMnnEngine
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class Qwen3JaReadingPreprocessorTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun formatMecariTokens_replacesOnlyKanjiAndPreservesParticlesKatakanaAndPunctuation() {
        val tokens = listOf(
            MecariReadingToken(surface = "今日", kana = "きょう"),
            MecariReadingToken(surface = "は", kana = "わ"),
            MecariReadingToken(surface = "一月", kana = "いちがつ"),
            MecariReadingToken(surface = "一日", kana = "ついたち"),
            MecariReadingToken(surface = "、", kana = "", pause = true),
            MecariReadingToken(surface = "生", kana = "なま"),
            MecariReadingToken(surface = "ビール", kana = "びーる"),
            MecariReadingToken(surface = "を", kana = "お"),
            MecariReadingToken(surface = "老舗", kana = "しにせ"),
            MecariReadingToken(surface = "へ", kana = "え"),
            MecariReadingToken(surface = "。", kana = "", pause = true),
        )
        val formatted = JapaneseKanaReadingFormatter.formatMecariTokens(tokens)
        assertEquals("きょうはいちがつついたち、なまビールをしにせへ。", formatted)
    }

    @Test
    fun formatYomiReading_stripsAccentAndPhraseSlashesAndConvertsToHiragana() {
        val raw = "キョ'ウワ/イチガツ/ツイタチ'_イチニチ'ノ/ハジマリデス"
        assertEquals("きょうわいちがつついたち、いちにちのはじまりです", JapaneseKanaReadingFormatter.formatYomiReading(raw))
    }

    @Test
    fun shouldApplyJapaneseReading_gatesNonJapaneseAndPureChineseText() {
        assertTrue(JapaneseKanaReadingFormatter.shouldApplyJapaneseReading("japanese", "今日は大晦日です。"))
        assertTrue(JapaneseKanaReadingFormatter.shouldApplyJapaneseReading("auto", "今日は大晦日です。"))
        assertFalse(JapaneseKanaReadingFormatter.shouldApplyJapaneseReading("japanese", "きょうはおおみそかです。"))
        assertFalse(JapaneseKanaReadingFormatter.shouldApplyJapaneseReading("auto", "他说明天可能下雨。"))
        assertFalse(JapaneseKanaReadingFormatter.shouldApplyJapaneseReading("chinese", "今日は大晦日です。"))
        assertFalse(JapaneseKanaReadingFormatter.shouldApplyJapaneseReading("english", "Hello world"))
        assertFalse(JapaneseKanaReadingFormatter.shouldApplyJapaneseReading("spanish", "Hola mundo"))
    }

    @Test
    fun resolveReaderChoice_prefersMecariInAutoAndFallsBackToYomi() {
        val chibiDir = tempFolder.newFolder("chibi-tts")
        assertNull(JapaneseKanaReadingFormatter.resolveReaderChoice(chibiDir, Qwen3JaReadingMode.AUTO))

        File(chibiDir, "chibi-yomi-int4.gguf").writeBytes(byteArrayOf(1, 2, 3))
        val yomiChoice = JapaneseKanaReadingFormatter.resolveReaderChoice(chibiDir, Qwen3JaReadingMode.AUTO)
        assertNotNull(yomiChoice)
        assertEquals(ChibiReaderMode.CHIBI_YOMI, yomiChoice!!.first)
        assertNull(JapaneseKanaReadingFormatter.resolveReaderChoice(chibiDir, Qwen3JaReadingMode.MECARI))

        File(chibiDir, "mecari_prons_pitch.bin.xz").writeBytes(byteArrayOf(4, 5, 6))
        val mecariChoice = JapaneseKanaReadingFormatter.resolveReaderChoice(chibiDir, Qwen3JaReadingMode.AUTO)
        assertNotNull(mecariChoice)
        assertEquals(ChibiReaderMode.MECARI, mecariChoice!!.first)
        assertNull(JapaneseKanaReadingFormatter.resolveReaderChoice(chibiDir, Qwen3JaReadingMode.OFF))
    }

    @Test
    fun qwen3EnginePrepareText_normalizesDatesThenConvertsKanjiAndBypassesNonJa() = runTest {
        var lastConvertedInput: String? = null
        val fakeConverter = object : JapaneseKanaReadingConverter {
            override val isReady: Boolean = true
            override val activeModeLabel: String = "mecari"
            override suspend fun initialize(chibiModelDir: File, mode: Qwen3JaReadingMode): Boolean = true
            override suspend fun convertToKana(text: String): JapaneseReadingConversionResult {
                lastConvertedInput = text
                return JapaneseReadingConversionResult(
                    text = "つぎはいちがつにじゅうしちにち じゅうよじさんじっぷんからです",
                    readerMs = 3.5,
                    converted = true,
                )
            }
            override suspend fun close() = Unit
        }
        val engine = Qwen3TtsMnnEngine(readingConverter = fakeConverter)

        val jaRes = engine.prepareTextForSynthesis(
            rawText = "次は1/27 14:30からです",
            normalizedLang = "japanese",
            jaNormalize = true,
            readingMode = Qwen3JaReadingMode.AUTO,
        )
        assertEquals("次は1月27日 14時30分からです", lastConvertedInput)
        assertTrue(jaRes.converted)
        assertEquals("つぎはいちがつにじゅうしちにち じゅうよじさんじっぷんからです", jaRes.text)

        val offRes = engine.prepareTextForSynthesis(
            rawText = "今日は大晦日です。",
            normalizedLang = "japanese",
            jaNormalize = true,
            readingMode = Qwen3JaReadingMode.OFF,
        )
        assertFalse(offRes.converted)
        assertEquals("今日は大晦日です。", offRes.text)

        val enRes = engine.prepareTextForSynthesis(
            rawText = "Hello world",
            normalizedLang = "english",
            jaNormalize = true,
            readingMode = Qwen3JaReadingMode.AUTO,
        )
        assertFalse(enRes.converted)
        assertEquals("Hello world", enRes.text)

        val recommended = EngineLaunchParams.recommendedForEngine("qwen3-tts-mnn")
        assertFalse(recommended.useMmap)
        assertEquals(Qwen3JaReadingMode.AUTO, recommended.qwen3JaReadingMode)
        assertTrue(recommended.compactTag().contains("jaAuto"))
    }

    @Test
    fun longtailTtsEngine_defaultsToRawKanjiNoRefAudioAndDetectsCustomVoiceConfig() = runTest {
        val recommended = EngineLaunchParams.recommendedForEngine(Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID)
        assertEquals(Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID, recommended.engineId)
        assertFalse(recommended.useMmap)
        assertFalse(recommended.enableJapaneseNormalization)
        assertEquals(4, recommended.qwen3QuantBits)
        assertEquals(Qwen3JaReadingMode.OFF, recommended.qwen3JaReadingMode)
        assertEquals(Qwen3TtsMnnEngine.DEFAULT_CUSTOM_VOICE_SPEAKER, recommended.selectedVoiceId)
        assertEquals(LongTailBenchmarkPresets.INT4_RECOMMENDED, LongTailBenchmarkPresets.findMatching(recommended))
        assertTrue(recommended.compactTag().contains("raw"))

        val int8Applied = LongTailBenchmarkPresets.INT8_RECOMMENDED.applyTo(
            recommended.copy(multilingualRoutingEnabled = true),
        )
        assertEquals(8, int8Applied.qwen3QuantBits)
        assertEquals(0.9f, int8Applied.sampling.temperature)
        assertEquals(Qwen3JaReadingMode.OFF, int8Applied.qwen3JaReadingMode)
        assertTrue(int8Applied.multilingualRoutingEnabled)
        assertEquals(LongTailBenchmarkPresets.INT8_RECOMMENDED, LongTailBenchmarkPresets.findMatching(int8Applied))

        val customized = int8Applied.copy(sampling = int8Applied.sampling.copy(temperature = 0.5f))
        assertEquals(null, LongTailBenchmarkPresets.findMatching(customized))

        val longtail = Qwen3TtsMnnEngine(
            id = Qwen3TtsMnnEngine.LONGTAIL_ENGINE_ID,
            customVoiceOnly = true,
            displayLabel = "LongTail-TTS 1.7B MNN",
        )
        assertFalse(longtail.capabilities.requiresReferenceAudio)
        val res = longtail.prepareTextForSynthesis(
            rawText = "大人気ない二人が、大人気の菓子を奪い合う。",
            normalizedLang = "japanese",
            jaNormalize = recommended.enableJapaneseNormalization,
            readingMode = recommended.qwen3JaReadingMode,
        )
        assertFalse(res.converted)
        assertEquals("大人気ない二人が、大人気の菓子を奪い合う。", res.text)

        val tmpDir = kotlin.io.path.createTempDirectory("longtail_cfg_test").toFile()
        try {
            File(tmpDir, "llm_config.json").writeText(
                """{"model_type":"qwen3_tts","tts_model_type":"custom_voice","codec_default_speaker_id":3000}""",
            )
            assertTrue(Qwen3TtsMnnEngine.isCustomVoiceModelDir(tmpDir))
        } finally {
            tmpDir.deleteRecursively()
        }
    }
}
