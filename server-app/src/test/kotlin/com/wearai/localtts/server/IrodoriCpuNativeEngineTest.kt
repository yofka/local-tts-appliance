package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriCpuRuntimeBackend
import com.wearai.localtts.server.engine.IrodoriCpuStageStats
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean

class IrodoriCpuNativeEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeIrodoriCpuBackend(
        override val supportsFastDecoder: Boolean = true,
        override val defaultSteps: Int = 2,
        override val fixedSteps: Boolean = true,
    ) : IrodoriCpuRuntimeBackend {
        override val diagnostics: String = "irodori-cpu | kernel=neon-i8mm | prec=int8"
        var loadedModel: File? = null
        var loadedFastDecoder: File? = null
        var loadedThreads: Int = 0
        var loadedPrecision: String = ""
        var loadedVoice: File? = null
        var lastText: String = ""
        var lastCaption: String = ""
        var lastStyle: String = ""
        var lastUseFast: Boolean = false
        var lastSteps: Int = -1
        var cancelled: Boolean = false

        override fun sampleRate(useFastDecoder: Boolean): Int =
            if (useFastDecoder && supportsFastDecoder) 24_000 else 48_000

        override fun load(
            modelFile: File,
            fastDecoderFile: File?,
            cpuThreads: Int,
            precision: String,
            lowMemory: Boolean,
        ) {
            loadedModel = modelFile
            loadedFastDecoder = fastDecoderFile
            loadedThreads = cpuThreads
            loadedPrecision = precision
        }

        override fun loadVoice(voiceGgufFile: File): Boolean {
            loadedVoice = voiceGgufFile
            return true
        }

        override fun clearVoice() {
            loadedVoice = null
        }

        override fun synthesize(
            text: String,
            voiceCaption: String,
            styleInstruct: String,
            useFastDecoder: Boolean,
            seed: Long,
            steps: Int,
            onFloatChunk: (FloatArray) -> Boolean,
        ): IrodoriCpuStageStats {
            lastText = text
            lastCaption = voiceCaption
            lastStyle = styleInstruct
            lastUseFast = useFastDecoder
            lastSteps = steps
            val chunk = FloatArray(1920) { i -> kotlin.math.sin(i * 0.05).toFloat() * 0.3f }
            if (onFloatChunk(chunk)) {
                onFloatChunk(chunk)
            }
            return IrodoriCpuStageStats(
                frames = 40,
                tokens = 18,
                steps = 2,
                sampleRate = sampleRate(useFastDecoder),
                audioMs = 1600L,
                textMs = 25L,
                durMs = 10L,
                prepareMs = 15L,
                ditMs = 180L,
                codecMs = 90L,
                totalMs = 320L,
                decoder = if (useFastDecoder) "fast-24k" else "codec",
            )
        }

        override fun cancel() {
            cancelled = true
        }

        override fun close() = Unit
    }

    @Test
    fun resolveModelFiles_prefersPdd2StepAndDetectsFast24kAndVoices() {
        val dir = tempFolder.newFolder("irodori-cpu-native")
        File(dir, "Irodori-TTS-1.3B-MF-v5-Q8_0.gguf").writeBytes(ByteArray(2048))
        val pdd2 = File(dir, "Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf").apply { writeBytes(ByteArray(1024)) }
        val fast = File(dir, "fast-24k.gguf").apply { writeBytes(ByteArray(512)) }
        val voice = File(dir, "narrator.voice.gguf").apply { writeBytes(ByteArray(256)) }

        val resolved = IrodoriCpuNativeEngine.resolveModelFiles(dir)
        assertEquals(pdd2.name, resolved.mainModel.name)
        assertEquals(fast.name, resolved.fastDecoder?.name)
        assertEquals(listOf(voice.name), resolved.voiceFiles.map { it.name })
    }

    @Test
    fun synthesizeStream_emitsPcm16ChunksAndPopulatesStageProfile() = runBlocking {
        val dir = tempFolder.newFolder("irodori-cpu-run")
        File(dir, "Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf").writeBytes(ByteArray(128))
        File(dir, "fast-24k.gguf").writeBytes(ByteArray(64))

        val fake = FakeIrodoriCpuBackend()
        val engine = IrodoriCpuNativeEngine(backend = fake)
        engine.initialize(
            modelDir = dir,
            config = EngineRuntimeConfig(
                cpuThreads = 8,
                preferDistilledDecoder = true,
                irodoriCpuPrecision = "int8,attention=bf16",
            ),
        )

        assertTrue(engine.isReady)
        assertEquals(24_000, engine.capabilities.nativeSampleRate)
        assertEquals(8, fake.loadedThreads)
        assertEquals("int8,attention=bf16", fake.loadedPrecision)

        val cancelFlag = AtomicBoolean(false)
        val chunks = engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "utt-1",
                segIndex = 0,
                text = "[laugh] こんにちは、テストです。",
                voiceId = "irodori_female_bright",
            ),
            cancelFlag = cancelFlag,
        ).toList()

        // Normal completion must NOT flip cancelFlag to true (otherwise SynthesisScheduler emits CancelledAck)
        assertEquals(false, cancelFlag.get())
        // 2 audio chunks + 1 terminal empty isLast chunk
        assertEquals(3, chunks.size)
        assertEquals(1920 * 2, chunks[0].pcmBytes.size)
        assertEquals(24_000, chunks[0].sampleRate)
        assertTrue(chunks.last().isLast)
        assertEquals("[laugh] こんにちは、テストです。", fake.lastText)
        assertTrue(fake.lastCaption.contains("明るく元気"))
        assertTrue(fake.lastUseFast)
        assertEquals(0, fake.lastSteps) // fixedSteps=true passes 0 so PDD uses model default

        val profile = engine.lastStageProfile
        assertNotNull(profile)
        assertEquals(180L, profile!!.ditTotalMs)
        assertEquals(90L, profile.decTotalMs)
        assertEquals("fast-24k", profile.decoderLabel)
    }

    @Test
    fun synthesizeStream_usesStyleInstructWithVoiceGgufWithoutConflict() = runBlocking {
        val dir = tempFolder.newFolder("irodori-cpu-voice")
        File(dir, "Irodori-TTS-1.3B-PDD-2step-v5-Q8_0.gguf").writeBytes(ByteArray(128))
        File(dir, "fast-24k.gguf").writeBytes(ByteArray(64))
        File(dir, "akari.voice.gguf").writeBytes(ByteArray(64))

        val fake = FakeIrodoriCpuBackend()
        val engine = IrodoriCpuNativeEngine(backend = fake)
        engine.initialize(dir, EngineRuntimeConfig())
        engine.setActiveVoiceAndStyle("akari")

        assertEquals("akari.voice.gguf", fake.loadedVoice?.name)

        engine.synthesizeStream(
            request = EngineSynthesisRequest(
                uttId = "utt-2",
                segIndex = 0,
                text = "ゆっくり話します。",
                styleInstruct = "落ち着いた優しい口調で話す。",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()

        // With reference voice loaded, styleInstruct goes to style (not voiceCaption)
        assertEquals("", fake.lastCaption)
        assertEquals("落ち着いた優しい口調で話す。", fake.lastStyle)
    }

    @Test
    fun floatToPcm16Le_scalesFullScaleOvershootByPeak() {
        val pcm = IrodoriCpuNativeEngine.floatToPcm16Le(floatArrayOf(0.5f, 2.0f, -1.0f))
        val bb = java.nio.ByteBuffer.wrap(pcm).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        assertEquals(8192.toShort(), bb.short)
        assertEquals(32767.toShort(), bb.short)
        assertEquals((-16383).toShort(), bb.short)
    }
}
