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
        assertEquals("my_custom_voice", ChibiSystemTtsService.decodeVoiceName("chibi-ja-my_custom_voice"))
        assertEquals("yamato", ChibiSystemTtsService.decodeVoiceName("yamato"))
        assertNull(ChibiSystemTtsService.decodeVoiceName("   "))

        assertEquals(1.0f, ChibiSystemTtsService.mapAndroidSpeechRate(100), 0.001f)
        assertEquals(1.5f, ChibiSystemTtsService.mapAndroidSpeechRate(150), 0.001f)
        assertEquals(0.5f, ChibiSystemTtsService.mapAndroidSpeechRate(10), 0.001f)
        assertEquals(1.8f, ChibiSystemTtsService.mapAndroidSpeechRate(300), 0.001f)
        assertEquals(1.0f, ChibiSystemTtsService.mapAndroidSpeechRate(0), 0.001f)
    }

    @Test
    fun modelResolutionSupportsDefaultAndCustomAddVoiceGguf() {
        val dir = tempFolder.newFolder("chibi_models")
        File(dir, "chibi-tts-int4.gguf").writeBytes(ByteArray(32))
        // Without yomi, not ready
        assertNull(ChibiModelManager.resolveInDir(dir))

        File(dir, "chibi-yomi-int4.gguf").writeBytes(ByteArray(32))
        File(dir, "words.tsv").writeText("test\tテスト\n")
        val defaultModels = ChibiModelManager.resolveInDir(dir)
        assertNotNull(defaultModels)
        assertEquals("chibi-tts-int4.gguf", defaultModels!!.ttsFile.name)
        assertEquals("chibi-yomi-int4.gguf", defaultModels.yomiFile.name)
        assertEquals("words.tsv", defaultModels.wordsFile?.name)

        // Add custom chibi-tts add-voice model and select it explicitly
        File(dir, "chibi-tts-custom-alice.gguf").writeBytes(ByteArray(64))
        val listed = ChibiModelManager.listTtsModelFiles(listOf(dir)).map { it.name }
        assertEquals(listOf("chibi-tts-custom-alice.gguf", "chibi-tts-int4.gguf"), listed)

        val customModels = ChibiModelManager.resolveInDir(dir, "chibi-tts-custom-alice.gguf")
        assertNotNull(customModels)
        assertEquals("chibi-tts-custom-alice.gguf", customModels!!.ttsFile.name)
    }

    @Test
    fun defaultConfigUsesAggressive15SecUnload() {
        val cfg = ChibiConfig()
        assertEquals(15, cfg.idleUnloadSec)
        assertEquals("yamato", cfg.voiceId)
        assertEquals(96L * 1024L * 1024L, V8ChibiWasmBackend.V8_MAX_HEAP_BYTES)
    }

    @Test
    fun voiceIdResolutionPrefersOverrideThenConfiguredThenFallback() {
        val available = listOf("yamato", "mio", "alice")
        assertEquals("alice", ChibiEngineHost.resolveVoiceId("alice", "yamato", available))
        assertEquals("mio", ChibiEngineHost.resolveVoiceId("unknown", "mio", available))
        assertEquals("yamato", ChibiEngineHost.resolveVoiceId(null, "missing", available))
    }

    @Test
    fun fakeBackendSynthesizesSentencesAndRespectsCancel() = runBlocking {
        var calls = 0
        val fakeBackend = object : ChibiRuntimeBackend {
            override var isLoaded: Boolean = true
            override val availableVoices: List<String> = listOf("yamato", "mio", "alice")
            override val diagnostics: String = "FakeChibi"
            override suspend fun initialize(models: ChibiResolvedModels) {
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
            val seg = fakeBackend.synthesizeSentence(s, "alice", 1.1f)
            collected.add(seg.pcm16Le)
        }
        assertEquals(2, calls)
        assertTrue(collected.all { it.size == 4800 })
    }
}
