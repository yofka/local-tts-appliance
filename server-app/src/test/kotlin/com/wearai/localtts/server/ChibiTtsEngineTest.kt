package com.wearai.localtts.server

import com.wearai.localtts.server.engine.ChibiInitResult
import com.wearai.localtts.server.engine.ChibiReaderMode
import com.wearai.localtts.server.engine.ChibiResolvedModelFiles
import com.wearai.localtts.server.engine.ChibiRuntimeBackend
import com.wearai.localtts.server.engine.ChibiSentenceAudio
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.model.ModelReadiness
import com.wearai.localtts.server.model.ModelStorageManager
import com.wearai.localtts.server.voice.EngineVoiceCatalog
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
import java.util.concurrent.atomic.AtomicBoolean

class ChibiTtsEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeChibiBackend(
        private val voices: List<String> = listOf("yamato", "mio"),
    ) : ChibiRuntimeBackend {
        var initializedMode: ChibiReaderMode? = null
        var initializedFiles: ChibiResolvedModelFiles? = null
        val synthesizedCalls = mutableListOf<Triple<String, String, Float>>()
        var closed = false

        override var diagnostics: String = "FakeChibiBackend"

        override suspend fun initialize(
            modelFiles: ChibiResolvedModelFiles,
            readerMode: ChibiReaderMode,
        ): ChibiInitResult {
            initializedMode = readerMode
            initializedFiles = modelFiles
            diagnostics = "Chibi-TTS (Fake ${readerMode.id})"
            return ChibiInitResult(
                voices = voices,
                sampleRate = ChibiTtsEngine.NATIVE_SAMPLE_RATE,
                relaxedSimd = true,
                ttsMemoryMb = 10.3,
                readerMemoryMb = if (readerMode == ChibiReaderMode.MECARI) 182.0 else 11.1,
                wordsCount = if (modelFiles.yomiWordsFile != null) 4200 else 0,
            )
        }

        override suspend fun splitSentences(text: String): List<String> =
            text.split("。").map { it.trim() }.filter { it.isNotEmpty() }.map { "$it。" }

        override suspend fun synthesizeSentence(
            sentence: String,
            voiceId: String,
            speed: Float,
        ): ChibiSentenceAudio {
            synthesizedCalls += Triple(sentence, voiceId, speed)
            // 250 ms of non-zero PCM16LE @ 24 kHz (6,000 samples = 12,000 bytes -> 3 chunks of 100ms/100ms/50ms)
            val pcm = ByteArray(12_000) { idx -> if (idx % 2 == 0) 0x10 else 0x01 }
            return ChibiSentenceAudio(
                sampleRate = ChibiTtsEngine.NATIVE_SAMPLE_RATE,
                pcmBytes = pcm,
                reading = if (initializedMode == ChibiReaderMode.MECARI) "キョ'ーワ/イ'ー/テ'ンキデスネ" else "キョーワ イー テンキデスネ",
                phonemes = "k y o o w a",
                readerMs = if (initializedMode == ChibiReaderMode.MECARI) 3.1 else 8.2,
                ttsMs = 15.0,
            )
        }

        override suspend fun close() {
            closed = true
        }
    }

    private fun populateFullChibiDir(dir: File) {
        File(dir, "chibi-tts-int4.gguf").writeBytes(ByteArray(32))
        File(dir, "chibi-tts-int8.gguf").writeBytes(ByteArray(64))
        File(dir, "chibi-yomi-int4.gguf").writeBytes(ByteArray(32))
        File(dir, "chibi-yomi-int8.gguf").writeBytes(ByteArray(64))
        File(dir, "words.tsv").writeText("chibi-yomi-words 2\nandroid\tアンドロイド\n")
        File(dir, "mecari_prons_pitch.bin.xz").writeBytes(ByteArray(48))
    }

    @Test
    fun resolveModelFiles_selectsInt4OrInt8AndReaderAssets() {
        val dir = tempFolder.newFolder("chibi-full")
        populateFullChibiDir(dir)

        val yomiInt4 = ChibiTtsEngine.resolveModelFiles(dir, ChibiReaderMode.CHIBI_YOMI, preferInt8 = false)
        assertEquals("chibi-tts-int4.gguf", yomiInt4.ttsModelFile.name)
        assertEquals("chibi-yomi-int4.gguf", yomiInt4.yomiModelFile?.name)
        assertNotNull(yomiInt4.yomiWordsFile)
        assertEquals("int4", yomiInt4.ttsPrecisionLabel)

        val yomiInt8 = ChibiTtsEngine.resolveModelFiles(dir, ChibiReaderMode.CHIBI_YOMI, preferInt8 = true)
        assertEquals("chibi-tts-int8.gguf", yomiInt8.ttsModelFile.name)
        assertEquals("chibi-yomi-int8.gguf", yomiInt8.yomiModelFile?.name)
        assertEquals("int8", yomiInt8.ttsPrecisionLabel)

        val mecari = ChibiTtsEngine.resolveModelFiles(dir, ChibiReaderMode.MECARI, preferInt8 = false)
        assertEquals("chibi-tts-int4.gguf", mecari.ttsModelFile.name)
        assertEquals("mecari_prons_pitch.bin.xz", mecari.mecariModelFile?.name)
    }

    @Test(expected = IllegalStateException::class)
    fun resolveModelFiles_failsClearlyWhenMecariMissing() {
        val dir = tempFolder.newFolder("chibi-yomi-only")
        File(dir, "chibi-tts-int4.gguf").writeBytes(ByteArray(16))
        File(dir, "chibi-yomi-int4.gguf").writeBytes(ByteArray(16))

        ChibiTtsEngine.resolveModelFiles(dir, ChibiReaderMode.MECARI, preferInt8 = false)
    }

    @Test
    fun synthesizeStream_worksWithBothChibiYomiAndMecariAndVoiceSwitch() = runTest {
        val dir = tempFolder.newFolder("chibi-run")
        populateFullChibiDir(dir)

        // 1. chibi-yomi mode
        val yomiBackend = FakeChibiBackend()
        val yomiEngine = ChibiTtsEngine(yomiBackend)
        yomiEngine.initialize(
            modelDir = dir,
            config = EngineRuntimeConfig(
                chibiReaderMode = ChibiReaderMode.CHIBI_YOMI,
                chibiSpeed = 1.15f,
                enableJapaneseNormalization = false,
                defaultVoiceId = "yamato",
            ),
        )
        assertTrue(yomiEngine.isReady)
        yomiEngine.setActiveVoice("mio")

        val yomiChunks = yomiEngine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "u1",
                segIndex = 0,
                text = "おはようございます。今日はいい天気ですね。",
                language = "ja",
                voiceId = "default",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()

        assertEquals(6, yomiChunks.size) // 2 sentences * 3 chunks each
        assertTrue(yomiChunks.last().isLast)
        assertFalse(yomiChunks.first().isLast)
        assertEquals(listOf("mio", "mio"), yomiBackend.synthesizedCalls.map { it.second })
        assertEquals(1.15f, yomiBackend.synthesizedCalls.first().third, 0.001f)
        assertTrue(yomiEngine.runtimeDiagnostics.contains("yomi/mio"))
        yomiEngine.release()
        assertTrue(yomiBackend.closed)

        // 2. Google Mecari mode
        val mecariBackend = FakeChibiBackend()
        val mecariEngine = ChibiTtsEngine(mecariBackend)
        mecariEngine.initialize(
            modelDir = dir,
            config = EngineRuntimeConfig(
                chibiReaderMode = ChibiReaderMode.MECARI,
                chibiSpeed = 1.0f,
                enableJapaneseNormalization = false,
                defaultVoiceId = "yamato",
            ),
        )
        val mecariChunks = mecariEngine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "u2",
                segIndex = 0,
                text = "橋を渡る。",
                language = "ja",
                voiceId = "yamato",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()

        assertEquals(3, mecariChunks.size)
        assertEquals(ChibiReaderMode.MECARI, mecariBackend.initializedMode)
        assertTrue(mecariEngine.runtimeDiagnostics.contains("mecari/yamato"))
        assertTrue(mecariEngine.runtimeDiagnostics.contains("キョ'ーワ"))
        mecariEngine.release()
    }

    @Test
    fun synthesizeStream_respectsCancelFlag() = runTest {
        val dir = tempFolder.newFolder("chibi-cancel")
        populateFullChibiDir(dir)
        val backend = FakeChibiBackend()
        val engine = ChibiTtsEngine(backend)
        engine.initialize(dir, EngineRuntimeConfig(chibiReaderMode = ChibiReaderMode.CHIBI_YOMI))

        val chunks = engine.synthesizeStream(
            request = EngineSynthesisRequest(uttId = "u3", segIndex = 0, text = "テストです。"),
            cancelFlag = AtomicBoolean(true),
        ).toList()

        assertTrue(chunks.isEmpty())
        assertTrue(backend.synthesizedCalls.isEmpty())
        engine.release()
    }

    @Test
    fun launchParamsAndModelStorageManager_supportChibiTts() {
        val recommended = EngineLaunchParams.recommendedForEngine(ChibiTtsEngine.ENGINE_ID)
        assertEquals(EngineBackend.CPU, recommended.backend)
        assertFalse(recommended.enableJapaneseNormalization)
        assertEquals(ChibiReaderMode.CHIBI_YOMI, recommended.chibiReaderMode)
        assertEquals("CPU/yomi/q4", recommended.compactTag())

        val mecariParams = recommended.copy(
            chibiReaderMode = ChibiReaderMode.MECARI,
            chibiUseInt8 = true,
            chibiSpeed = 1.2f,
        )
        assertEquals("CPU/mecari/q8/1.2x", mecariParams.compactTag())

        assertTrue(ModelStorageManager.isDefaultChibiBundleSource("simulacra-inc/chibi-tts"))
        assertTrue(ModelStorageManager.isDefaultChibiBundleSource("https://huggingface.co/simulacra-inc/chibi-tts"))
        assertFalse(ModelStorageManager.isDefaultChibiBundleSource("custom-user/my-chibi-tts"))

        val modelsRoot = tempFolder.newFolder("models")
        val chibiDir = File(modelsRoot, ChibiTtsEngine.ENGINE_ID).apply { mkdirs() }
        populateFullChibiDir(chibiDir)

        val manager = ModelStorageManager(modelsRootDir = modelsRoot)
        val info = manager.state.value.models.first { it.engineId == ChibiTtsEngine.ENGINE_ID }
        assertEquals(ModelReadiness.READY, info.readiness)
        assertTrue(info.readinessNote.contains("Google Mecari"))
        assertEquals(listOf("yamato", "mio"), EngineVoiceCatalog.CHIBI_VOICES.map { it.id })
        manager.release()
    }
}
