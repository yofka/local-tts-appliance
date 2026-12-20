package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.GuideAudioChunk
import com.wearai.localtts.server.engine.GuideTtsSource
import com.wearai.localtts.server.engine.MockPcmTtsEngine
import com.wearai.localtts.server.engine.PhononExecutionMode
import com.wearai.localtts.server.engine.PhononRuntimeBackend
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceSourceKind
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.sin

class VoiceCatalogAndEngineVoiceTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun parsesPhononCatalogAndMergesLocalSafetensorsVoices() {
        val modelDir = tempFolder.newFolder("phonon_catalog_${System.nanoTime()}")
        File(modelDir, "default-voice.safetensors").writeText("dummy-default")
        val voicesDir = File(modelDir, "voices").apply { mkdirs() }
        File(voicesDir, "hbEXKABK1hUi4NQZ.safetensors").writeText("dummy-yui")
        File(voicesDir, "custom_studio_voice.safetensors").writeText("dummy-custom")

        val jsonl = """
            {"filename":"voices/hbEXKABK1hUi4NQZ.safetensors","name":"Yui","voice_id":"hbEXKABK1hUi4NQZ","language":"ja","locale":"ja-jp","gender":"female","description":"Calm"}
            {"filename":"voices/NbpkqMVS3CJeq2j8.safetensors","name":"Zoey","voice_id":"NbpkqMVS3CJeq2j8","language":"en","locale":"en-us","gender":"female","description":"Upbeat"}
        """.trimIndent()

        val parsed = EngineVoiceCatalog.parsePhononVoicesJsonl(jsonl)
        assertEquals(2, parsed.size)

        val merged = EngineVoiceCatalog.buildPhononVoices(modelDir, parsed)
        assertEquals(EngineVoiceCatalog.PHONON_DEFAULT_VOICE_ID, merged.first().id)
        assertTrue(merged.first().isInstalled)

        val yui = merged.first { it.id == "hbEXKABK1hUi4NQZ" }
        assertTrue(yui.isInstalled)
        assertEquals(VoiceSourceKind.PHONON_LOCAL, yui.kind)
        assertTrue(yui.displayName.contains("Yui"))

        val rina = merged.first { it.id == "NzvUwgIwDOX0yHRH" }
        assertFalse(rina.isInstalled)
        assertEquals(VoiceSourceKind.PHONON_CATALOG, rina.kind)

        val zoey = merged.first { it.id == "NbpkqMVS3CJeq2j8" }
        assertEquals("en", zoey.language)
        assertFalse(zoey.isInstalled)

        val custom = merged.first { it.id == "custom_studio_voice" }
        assertTrue(custom.isInstalled)
        assertEquals(VoiceSourceKind.PHONON_LOCAL, custom.kind)
    }

    @Test
    fun parsesQwen3BuiltInSpeakersFromConfigJson() {
        val configFile = tempFolder.newFile("qwen_config_${System.nanoTime()}.json")
        configFile.writeText(
            """
            {
              "talker_config": {
                "spk_id": {
                  "Ono_Anna": 3001,
                  "Ryan": 3002,
                  "Vivian": 3003
                }
              }
            }
            """.trimIndent(),
        )
        val speakers = EngineVoiceCatalog.parseQwen3SpeakersFromConfig(configFile)
        assertEquals(listOf("Ono_Anna", "Ryan", "Vivian"), speakers.map { it.id })
        assertEquals("ja", speakers.first { it.id == "Ono_Anna" }.language)
        assertEquals("en", speakers.first { it.id == "Ryan" }.language)
    }

    @Test
    fun formatsAndroidTtsVoiceNamesAndResolvesIrodoriCaptions() {
        assertEquals(
            "日本語 [jab] (ローカル)",
            EngineVoiceCatalog.formatAndroidVoiceDisplayName("ja-jp-x-jab-local", "ja-JP", isNetwork = false),
        )
        assertEquals(
            "英語(US) [sfg] (ネット)",
            EngineVoiceCatalog.formatAndroidVoiceDisplayName("en-us-x-sfg-network", "en-US", isNetwork = true),
        )
        assertNull(EngineVoiceCatalog.resolveIrodoriCaption(EngineVoiceCatalog.IRODORI_AUTO_VOICE_ID, ""))
        assertTrue(
            EngineVoiceCatalog.resolveIrodoriCaption("irodori_male_calm", "")!!.contains("男性"),
        )
        assertEquals(
            "元気なアナウンサー",
            EngineVoiceCatalog.resolveIrodoriCaption(EngineVoiceCatalog.IRODORI_CUSTOM_VOICE_ID, "  元気なアナウンサー "),
        )
    }

    @Test
    fun mockPcmEngineChangesPitchForSelectedBuiltInVoices() = runTest {
        val engine = MockPcmTtsEngine(simulatedTtfaMs = 0L, chunkDurationMs = 80, chunkComputeDelayMs = 0L)
        engine.initialize(null, EngineRuntimeConfig())

        val bassChunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "u1", segIndex = 0, text = "テスト発話です", voiceId = "mock_bass"),
            AtomicBoolean(false),
        ).toList()
        val sopranoChunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "u2", segIndex = 0, text = "テスト発話です", voiceId = "mock_soprano"),
            AtomicBoolean(false),
        ).toList()

        val bassCrossings = countZeroCrossings(bassChunks.first().pcmBytes)
        val sopranoCrossings = countZeroCrossings(sopranoChunks.first().pcmBytes)
        assertTrue("Soprano ($sopranoCrossings) should have higher zero-crossing rate than Bass ($bassCrossings)", sopranoCrossings > bassCrossings * 2)
        engine.release()
    }

    @Test
    fun phononEngineAutoRegistersAndUsesRequestedVoiceFromVoicesSubdir() = runTest {
        val modelDir = tempFolder.newFolder("phonon_live_${System.nanoTime()}")
        File(modelDir, "model.q8.gguf").writeText("dummy")
        val voicesSub = File(modelDir, "voices").apply { mkdirs() }
        val yuiFile = File(voicesSub, "hbEXKABK1hUi4NQZ.safetensors").apply { writeText("dummy-yui") }

        val registered = mutableMapOf<String, File>()
        var lastSpokenVoice: String? = null
        val fakeBackend = object : PhononRuntimeBackend {
            override val activeMode: PhononExecutionMode = PhononExecutionMode.CPU_Q8
            override val sampleRate: Int = 24_000
            override val diagnostics: String = "FakePhonon"
            override fun load(modelDir: File, language: String, preferredBackend: EngineBackend) = Unit
            override fun listVoices(): List<String> = listOf("default") + registered.keys
            override fun registerVoice(voiceId: String, voiceFile: File) {
                registered[voiceId] = voiceFile
            }
            override fun speakStream(
                text: String,
                language: String,
                voiceId: String?,
                onFloatChunk: (FloatArray) -> Boolean,
            ) {
                lastSpokenVoice = voiceId
                onFloatChunk(FloatArray(1920) { i -> (0.2 * sin(2.0 * PI * 200.0 * i / 24_000.0)).toFloat() })
            }
            override fun close() = Unit
        }

        val engine = PhononTtsEngine(backend = fakeBackend)
        engine.initialize(modelDir, EngineRuntimeConfig(preferredBackend = EngineBackend.CPU))
        val chunks = engine.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "ph-v1",
                segIndex = 0,
                text = "こんにちは",
                voiceId = "hbEXKABK1hUi4NQZ",
            ),
            AtomicBoolean(false),
        ).toList()

        assertTrue(chunks.isNotEmpty())
        assertEquals(yuiFile.absolutePath, registered["hbEXKABK1hUi4NQZ"]?.absolutePath)
        assertEquals("hbEXKABK1hUi4NQZ", lastSpokenVoice)
        engine.release()
    }

    @Test
    fun googleTtsSeedVcEngineForwardsRequestedGuideVoiceRateAndPitch() = runTest {
        var capturedVoice: String? = null
        var capturedRate: Float = 0f
        var capturedPitch: Float = 0f

        val guide = object : GuideTtsSource {
            override val engineInfo: String = "FakeGoogleTTS"
            override suspend fun initialize() = Unit
            override fun synthesizeChunks(
                utteranceId: String,
                text: String,
                languageTag: String,
                cancelFlag: AtomicBoolean,
            ): Flow<GuideAudioChunk> = flow {}

            override fun synthesizeChunks(
                utteranceId: String,
                text: String,
                languageTag: String,
                cancelFlag: AtomicBoolean,
                voiceName: String?,
                speechRate: Float,
                pitch: Float,
            ): Flow<GuideAudioChunk> = flow {
                capturedVoice = voiceName
                capturedRate = speechRate
                capturedPitch = pitch
                emit(GuideAudioChunk(sampleRate = 24_000, channelCount = 1, pcm16Le = ByteArray(1600)))
            }

            override suspend fun release() = Unit
        }

        val engine = GoogleTtsSeedVcEngine(guideTts = guide)
        engine.initialize(
            modelDir = null,
            config = EngineRuntimeConfig(
                enableVcFilter = false,
                vcSpeechRate = 1.15f,
                vcPitch = 0.9f,
            ),
        )
        engine.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "g-1",
                segIndex = 0,
                text = "テスト",
                voiceId = "ja-jp-x-jac-local",
            ),
            AtomicBoolean(false),
        ).toList()

        assertEquals("ja-jp-x-jac-local", capturedVoice)
        assertEquals(1.15f, capturedRate, 1e-4f)
        assertEquals(0.9f, capturedPitch, 1e-4f)
        engine.release()
    }

    @Test
    fun withoutVoiceSelectionIgnoresLiveSwitchableVoiceFields() {
        val base = EngineLaunchParams(
            engineId = PhononTtsEngine.ENGINE_ID,
            backend = EngineBackend.CPU,
            selectedVoiceId = "default",
        )
        val switchedVoice = base.copy(selectedVoiceId = "hbEXKABK1hUi4NQZ")
        val changedBackend = base.copy(backend = EngineBackend.QNN_HTP)

        assertEquals(base.withoutVoiceSelection(), switchedVoice.withoutVoiceSelection())
        assertNotEquals(base.withoutVoiceSelection(), changedBackend.withoutVoiceSelection())
    }

    private fun countZeroCrossings(pcm16Le: ByteArray): Int {
        val bb = ByteBuffer.wrap(pcm16Le).order(ByteOrder.LITTLE_ENDIAN)
        val count = pcm16Le.size / 2
        if (count < 2) return 0
        var prev = bb.short.toInt()
        var crossings = 0
        for (i in 1 until count) {
            val cur = bb.short.toInt()
            if ((prev < 0 && cur >= 0) || (prev >= 0 && cur < 0)) {
                crossings++
            }
            prev = cur
        }
        return crossings
    }
}
