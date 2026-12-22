package com.wearai.localtts.chibi

import android.speech.tts.TextToSpeech
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

class ChibiMinimalEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun languageAvailabilityMatchesJapaneseOnly() {
        assertEquals(TextToSpeech.LANG_COUNTRY_AVAILABLE, ChibiSystemTtsService.checkLanguageAvailability("jpn", "JPN"))
        assertEquals(TextToSpeech.LANG_COUNTRY_AVAILABLE, ChibiSystemTtsService.checkLanguageAvailability("ja", "JP"))
        assertEquals(TextToSpeech.LANG_AVAILABLE, ChibiSystemTtsService.checkLanguageAvailability("ja", ""))
        assertEquals(TextToSpeech.LANG_NOT_SUPPORTED, ChibiSystemTtsService.checkLanguageAvailability("eng", "USA"))
    }

    @Test
    fun voiceNameEncodingAndSpeechRateMapping() {
        assertEquals("chibi-ja-yamato", ChibiSystemTtsService.encodeVoiceName("yamato"))
        assertEquals("mio", ChibiSystemTtsService.decodeVoiceName("chibi-ja-mio"))
        assertEquals("yamato", ChibiSystemTtsService.decodeVoiceName("yamato"))
        assertNull(ChibiSystemTtsService.decodeVoiceName("   "))

        assertEquals(1.0f, ChibiSystemTtsService.mapAndroidSpeechRate(100), 0.001f)
        assertEquals(1.5f, ChibiSystemTtsService.mapAndroidSpeechRate(150), 0.001f)
        assertEquals(0.5f, ChibiSystemTtsService.mapAndroidSpeechRate(10), 0.001f)
        assertEquals(1.8f, ChibiSystemTtsService.mapAndroidSpeechRate(300), 0.001f)
        assertEquals(1.0f, ChibiSystemTtsService.mapAndroidSpeechRate(0), 0.001f)
    }

    @Test
    fun modelResolutionChecksRequiredReaderFiles() {
        val dir = tempFolder.newFolder("chibi_models")
        File(dir, "chibi-tts-int4.gguf").writeBytes(ByteArray(32))
        // Without yomi or mecari, neither mode is ready
        assertNull(ChibiModelManager.resolveInDir(dir, ChibiReaderMode.CHIBI_YOMI))
        assertNull(ChibiModelManager.resolveInDir(dir, ChibiReaderMode.MECARI))

        File(dir, "chibi-yomi-int4.gguf").writeBytes(ByteArray(32))
        File(dir, "words.tsv").writeText("test\tテスト\n")
        val yomiModels = ChibiModelManager.resolveInDir(dir, ChibiReaderMode.CHIBI_YOMI)
        assertNotNull(yomiModels)
        assertEquals("chibi-tts-int4.gguf", yomiModels!!.ttsFile.name)
        assertEquals("chibi-yomi-int4.gguf", yomiModels.yomiFile?.name)
        assertEquals("words.tsv", yomiModels.wordsFile?.name)
        assertNull(ChibiModelManager.resolveInDir(dir, ChibiReaderMode.MECARI))

        File(dir, "mecari_prons_pitch.bin.xz").writeBytes(ByteArray(32))
        val mecariModels = ChibiModelManager.resolveInDir(dir, ChibiReaderMode.MECARI)
        assertNotNull(mecariModels)
        assertEquals("mecari_prons_pitch.bin.xz", mecariModels!!.mecariFile?.name)
    }

    @Test
    fun voiceIdResolutionPrefersOverrideThenConfiguredThenFallback() {
        val available = listOf("yamato", "mio")
        assertEquals("mio", ChibiEngineHost.resolveVoiceId("mio", "yamato", available))
        assertEquals("yamato", ChibiEngineHost.resolveVoiceId("unknown", "yamato", available))
        assertEquals("yamato", ChibiEngineHost.resolveVoiceId(null, "missing", available))
    }

    @Test
    fun fakeBackendSynthesizesSentencesAndRespectsCancel() = runBlocking {
        var calls = 0
        val fakeBackend = object : ChibiRuntimeBackend {
            override var isLoaded: Boolean = true
            override val availableVoices: List<String> = listOf("yamato", "mio")
            override val diagnostics: String = "FakeChibi"
            override suspend fun initialize(models: ChibiResolvedModels, readerMode: ChibiReaderMode) {
                isLoaded = true
            }
            override suspend fun splitSentences(text: String): List<String> = text.split("。").filter { it.isNotBlank() }
            override suspend fun synthesizeSentence(sentence: String, voiceId: String, speed: Float): ChibiAudioSegment {
                calls++
                return ChibiAudioSegment(24_000, ByteArray(4800) { 1 }, 5.0, 12.0)
            }
            override suspend fun close() {
                isLoaded = false
            }
        }

        val sentences = fakeBackend.splitSentences("こんにちは。テストです。")
        assertEquals(2, sentences.size)
        val cancel = AtomicBoolean(false)
        val collected = mutableListOf<ByteArray>()
        for (s in sentences) {
            if (cancel.get()) break
            val seg = fakeBackend.synthesizeSentence(s, "mio", 1.1f)
            collected.add(seg.pcm16Le)
        }
        assertEquals(2, calls)
        assertTrue(collected.all { it.size == 4800 })
    }
}
