package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.GuideAudioChunk
import com.wearai.localtts.server.engine.GuideTtsSource
import com.wearai.localtts.server.engine.ResolvedSeedVcModelFiles
import com.wearai.localtts.server.engine.SeedVcAudioFeatures
import com.wearai.localtts.server.engine.SeedVcCfgMode
import com.wearai.localtts.server.engine.SeedVcCondTensor
import com.wearai.localtts.server.engine.SeedVcExecutionMode
import com.wearai.localtts.server.engine.SeedVcFilterBackend
import com.wearai.localtts.server.engine.SeedVcPackLayout
import com.wearai.localtts.server.engine.VoiceProfile
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.sin

class GoogleTtsSeedVcEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeGuideTtsSource(
        private val sampleRate: Int = 24_000,
        private val channels: Int = 1,
        private val durationMs: Int = 320,
    ) : GuideTtsSource {
        override val engineInfo: String = "FakeAndroidDefaultTTS(com.google.android.tts)"
        var initialized = false
        var released = false

        override suspend fun initialize() {
            initialized = true
        }

        override fun synthesizeChunks(
            utteranceId: String,
            text: String,
            languageTag: String,
            cancelFlag: AtomicBoolean,
        ): Flow<GuideAudioChunk> = flow {
            val totalFrames = (sampleRate * durationMs) / 1000
            val chunkFrames = totalFrames / 4
            for (c in 0 until 4) {
                if (cancelFlag.get()) return@flow
                val bytes = ByteArray(chunkFrames * channels * 2)
                val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
                for (f in 0 until chunkFrames) {
                    val sample = (0.25 * 32767 * sin(2.0 * PI * 210.0 * (c * chunkFrames + f) / sampleRate)).toInt().toShort()
                    for (ch in 0 until channels) {
                        bb.putShort(sample)
                    }
                }
                emit(GuideAudioChunk(sampleRate = sampleRate, channelCount = channels, pcm16Le = bytes))
            }
        }

        override suspend fun release() {
            released = true
        }
    }

    private class FakeSeedVcBackend : SeedVcFilterBackend {
        override var activeMode: SeedVcExecutionMode = SeedVcExecutionMode.PASSTHROUGH
        override var diagnostics: String = "Uninitialized"

        var lastResolvedFiles: ResolvedSeedVcModelFiles? = null
        var speakerEncodeCalls = 0
        var f0Calls = 0
        var flowStepCalls = 0
        var v2TokenCalls = 0
        var v2StyleCalls = 0
        var v2RegulatorCalls = 0
        var v2EstimatorSteps = 0
        var lastV2Frames = 0
        var lastV2CfgMode: SeedVcCfgMode? = null
        var lastSpeakerEmbedding: FloatArray? = null
        var lastF0Curve: FloatArray? = null

        override fun load(
            files: ResolvedSeedVcModelFiles,
            requestedBackend: EngineBackend,
            cpuThreads: Int,
            qnnCacheDir: File?,
        ) {
            lastResolvedFiles = files
            activeMode = if (requestedBackend == EngineBackend.QNN_HTP) {
                SeedVcExecutionMode.NPU_QNN_HTP
            } else {
                SeedVcExecutionMode.CPU_INT8
            }
            diagnostics = "Fake(${activeMode.label})"
        }

        override fun encodeTargetSpeaker(refPcmMono: FloatArray): FloatArray {
            speakerEncodeCalls++
            return floatArrayOf(0.5f, 0.25f, 0.75f)
        }

        override fun extractContentFeatures(guidePcm16k: FloatArray): FloatArray {
            return FloatArray(16) { 0.1f }
        }

        override fun extractF0(guidePcm16k: FloatArray): FloatArray {
            f0Calls++
            return floatArrayOf(180f, 190f, 185f)
        }

        override fun runFlowStep(
            melState: FloatArray,
            frames: Int,
            melBins: Int,
            tStart: Float,
            tEnd: Float,
            contentFeatures: FloatArray,
            speakerEmbedding: FloatArray?,
            f0Curve: FloatArray?,
        ): FloatArray {
            flowStepCalls++
            lastSpeakerEmbedding = speakerEmbedding
            lastF0Curve = f0Curve
            return FloatArray(frames * melBins) { 0.02f }
        }

        override fun extractContentTokens(wav16k: FloatArray): LongArray {
            v2TokenCalls++
            val tokenCount = (wav16k.size / 320).coerceAtLeast(4)
            return LongArray(tokenCount) { (it % 128).toLong() }
        }

        override fun encodeCampplusStyle(fbankCentered: FloatArray, frames: Int, melBins: Int): FloatArray {
            v2StyleCalls++
            assertEquals(frames * melBins, fbankCentered.size)
            return FloatArray(192) { 0.1f }
        }

        override fun regulateTokens(tokens: LongArray): SeedVcCondTensor {
            v2RegulatorCalls++
            val dim = 16
            return SeedVcCondTensor(data = FloatArray(tokens.size * dim) { 0.05f }, frames = tokens.size, dim = dim)
        }

        override fun runV2EstimatorCfgStep(
            x: FloatArray,
            promptX: FloatArray,
            frames: Int,
            melBins: Int,
            t: Float,
            style: FloatArray,
            cond: FloatArray,
            condDim: Int,
            cfgMode: SeedVcCfgMode,
            cfgIntel: Float,
            cfgSim: Float,
        ): FloatArray {
            v2EstimatorSteps++
            lastV2Frames = frames
            lastV2CfgMode = cfgMode
            assertEquals(melBins * frames, x.size)
            assertEquals(melBins * frames, promptX.size)
            assertEquals(frames * condDim, cond.size)
            return FloatArray(melBins * frames) { 0.01f }
        }

        override fun decodeVocoder(mel: FloatArray, frames: Int, melBins: Int): FloatArray {
            val sr = 22_050
            val n = sr / 2 // 0.5s
            return FloatArray(n) { i -> (0.3 * sin(2.0 * PI * 240.0 * i / sr)).toFloat() }
        }

        override fun close() {
            activeMode = SeedVcExecutionMode.PASSTHROUGH
        }
    }

    private fun createDummyVcModelDir(includeQdq: Boolean = true, includeF0: Boolean = true): File {
        val dir = tempFolder.newFolder("seedvc_model_${System.nanoTime()}")
        listOf(
            "content_encoder_int8.onnx",
            "speaker_encoder.onnx",
            "seedvc_dit_int8.onnx",
            "vocoder.onnx",
        ).forEach { File(dir, it).writeText("dummy") }
        if (includeQdq) File(dir, "seedvc_dit_qdq.onnx").writeText("dummy-qdq")
        if (includeF0) File(dir, "f0_extractor.onnx").writeText("dummy-f0")
        return dir
    }

    private fun createDummyWav(sampleRate: Int = 24_000, durationMs: Int = 200): File {
        val n = (sampleRate * durationMs) / 1000
        val dataSize = n * 2
        val buf = ByteBuffer.allocate(44 + dataSize).order(ByteOrder.LITTLE_ENDIAN)
        buf.put("RIFF".toByteArray(Charsets.US_ASCII))
        buf.putInt(36 + dataSize)
        buf.put("WAVE".toByteArray(Charsets.US_ASCII))
        buf.put("fmt ".toByteArray(Charsets.US_ASCII))
        buf.putInt(16)
        buf.putShort(1)
        buf.putShort(1)
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * 2)
        buf.putShort(2)
        buf.putShort(16)
        buf.put("data".toByteArray(Charsets.US_ASCII))
        buf.putInt(dataSize)
        for (i in 0 until n) {
            buf.putShort((0.2 * 32767 * sin(2.0 * PI * 180.0 * i / sampleRate)).toInt().toShort())
        }
        return tempFolder.newFile("ref_vc_${System.nanoTime()}.wav").apply { writeBytes(buf.array()) }
    }

    @Test
    fun passthroughModeStreamsImmediatelyWithoutVcModels() = runTest {
        val guide = FakeGuideTtsSource(sampleRate = 24_000, channels = 2, durationMs = 320)
        val vc = FakeSeedVcBackend()
        val engine = GoogleTtsSeedVcEngine(guideTts = guide, vcBackend = vc)

        engine.initialize(
            modelDir = null,
            config = EngineRuntimeConfig(enableVcFilter = true),
        )
        assertTrue(engine.isReady)
        assertEquals(SeedVcExecutionMode.PASSTHROUGH, engine.activeExecutionMode)
        assertTrue(engine.runtimeDiagnostics.contains("PASSTHROUGH"))

        val chunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "pass-1", segIndex = 0, text = "今日は一月一日です。"),
            cancelFlag = AtomicBoolean(false),
        ).toList()

        assertTrue(chunks.isNotEmpty())
        assertTrue(chunks.last().isLast)
        assertEquals(24_000, chunks.first().sampleRate)
        assertEquals(0, vc.flowStepCalls)
        // 320ms * 24000 Hz * 2 bytes/sample (downmixed stereo -> mono) = 15360 bytes
        assertEquals(15_360, chunks.sumOf { it.pcmBytes.size })
        engine.release()
        assertTrue(guide.released)
    }

    @Test
    fun switchesBetweenNpuMaxQdqAndCpuInt8AndHonorsF0Toggle() = runTest {
        val modelDir = createDummyVcModelDir(includeQdq = true, includeF0 = true)
        val refWav = createDummyWav()
        val guide = FakeGuideTtsSource()
        val vc = FakeSeedVcBackend()
        val engine = GoogleTtsSeedVcEngine(guideTts = guide, vcBackend = vc)

        // 1. NPU Max + Prosody Regen (F0 OFF)
        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(
                preferredBackend = EngineBackend.QNN_HTP,
                enableVcFilter = true,
                vcPreserveF0 = false,
                vcSteps = 6,
            ),
        )
        assertEquals(SeedVcExecutionMode.NPU_QNN_HTP, engine.activeExecutionMode)
        assertEquals("seedvc_dit_qdq.onnx", vc.lastResolvedFiles?.vcDit?.name)

        engine.loadVoiceProfile(
            VoiceProfile(id = "fenrir", displayName = "Fenrir", language = "ja", referenceWavPath = refWav),
        )
        assertEquals(1, vc.speakerEncodeCalls)

        val chunksNpu = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "vc-npu", segIndex = 0, text = "自然な抑揚で話します。"),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertEquals(6, vc.flowStepCalls)
        assertEquals(0, vc.f0Calls)
        assertNull(vc.lastF0Curve)
        assertNotNull(vc.lastSpeakerEmbedding)
        assertEquals(22_050, chunksNpu.first().sampleRate)
        assertTrue(chunksNpu.last().isLast)

        // 2. CPU Only + Keep F0 (F0 ON)
        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(
                preferredBackend = EngineBackend.CPU,
                enableVcFilter = true,
                vcPreserveF0 = true,
                vcSteps = 4,
            ),
        )
        assertEquals(SeedVcExecutionMode.CPU_INT8, engine.activeExecutionMode)
        assertEquals("seedvc_dit_int8.onnx", vc.lastResolvedFiles?.vcDit?.name)

        val chunksCpu = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "vc-cpu", segIndex = 1, text = "ピッチを維持します。"),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertEquals(10, vc.flowStepCalls) // 6 + 4
        assertEquals(1, vc.f0Calls)
        assertNotNull(vc.lastF0Curve)
        assertTrue(chunksCpu.isNotEmpty())
        engine.release()
    }

    @Test
    fun honorsBargeInCancellationFlag() = runTest {
        val modelDir = createDummyVcModelDir(includeQdq = false)
        val guide = FakeGuideTtsSource()
        val vc = FakeSeedVcBackend()
        val engine = GoogleTtsSeedVcEngine(guideTts = guide, vcBackend = vc)

        engine.initialize(modelDir, EngineRuntimeConfig(preferredBackend = EngineBackend.CPU, enableVcFilter = true))
        val chunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "cancel", segIndex = 0, text = "中断テスト"),
            cancelFlag = AtomicBoolean(true),
        ).toList()
        assertTrue(chunks.isEmpty())
        assertEquals(0, vc.flowStepCalls)
        engine.release()
    }

    @Test
    fun registryRegistersGoogleTtsVcWhenGuideFactoryProvided() {
        val registry = EngineRegistry(guideTtsFactory = { FakeGuideTtsSource() })
        assertTrue(registry.availableEngineIds().contains(GoogleTtsSeedVcEngine.ENGINE_ID))
        val engine = registry.create(GoogleTtsSeedVcEngine.ENGINE_ID)
        assertEquals(GoogleTtsSeedVcEngine.ENGINE_ID, engine.id)
        assertFalse(engine.isReady)
    }

    @Test
    fun runsPublicSeedVcV2OnnxPipelineWithAndWithoutReferenceWav() = runTest {
        val modelDir = tempFolder.newFolder("seedvc_v2_${System.nanoTime()}")
        val int8Dir = File(modelDir, "int8").apply { mkdirs() }
        listOf("content.onnx", "campplus.onnx", "regulator.onnx", "estimator.onnx", "vocoder.onnx").forEach {
            File(int8Dir, it).writeText("dummy")
        }
        // Write valid NumPy v1.0 mel_basis.npy (80 x 513 <f4)
        val basis = SeedVcAudioFeatures.buildDefaultSlaneyMelBasis()
        val headerText = "{'descr': '<f4', 'fortran_order': False, 'shape': (80, 513), }\n"
        val padLen = (16 - ((10 + headerText.length) % 16)) % 16
        val headerBytes = (headerText + " ".repeat(padLen)).toByteArray(Charsets.US_ASCII)
        val npyBuf = ByteBuffer.allocate(10 + headerBytes.size + basis.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        npyBuf.put(0x93.toByte())
        npyBuf.put("NUMPY".toByteArray(Charsets.US_ASCII))
        npyBuf.put(1)
        npyBuf.put(0)
        npyBuf.putShort(headerBytes.size.toShort())
        npyBuf.put(headerBytes)
        basis.forEach { npyBuf.putFloat(it) }
        File(int8Dir, "mel_basis.npy").writeBytes(npyBuf.array())

        val guide = FakeGuideTtsSource(sampleRate = 24_000, durationMs = 400)
        val vc = FakeSeedVcBackend()
        val engine = GoogleTtsSeedVcEngine(guideTts = guide, vcBackend = vc)

        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(
                preferredBackend = EngineBackend.CPU,
                enableVcFilter = true,
                vcSteps = 5,
                vcCfgMode = SeedVcCfgMode.FAST_NO_CFG,
                vcMaxPromptSec = 2.0f,
            ),
        )
        assertEquals(SeedVcPackLayout.SEED_VC_V2_ONNX, vc.lastResolvedFiles?.layout)
        assertEquals("estimator.onnx", vc.lastResolvedFiles?.vcDit?.name)
        assertNotNull(vc.lastResolvedFiles?.melBasisNpy)

        // 1. Without reference WAV: reuses computed source tokens (no 2nd content.onnx call) & caches self-ref for Seg1+
        val chunksSelf0 = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "v2-self", segIndex = 0, text = "テスト発話です。"),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertTrue(chunksSelf0.isNotEmpty())
        assertEquals(22_050, chunksSelf0.first().sampleRate)
        assertEquals(1, vc.v2TokenCalls) // Only 1 content.onnx call for Seg0 (not 2!)
        assertEquals(5, vc.v2EstimatorSteps)
        assertEquals(1, vc.v2StyleCalls)
        assertEquals(SeedVcCfgMode.FAST_NO_CFG, vc.lastV2CfgMode)
        assertTrue(vc.lastV2Frames > 0)
        assertTrue(engine.runtimeDiagnostics.contains("est(5x1B"))

        // Second segment reuses cached self-reference (no extra campplus call)
        val chunksSelf1 = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "v2-self", segIndex = 1, text = "2文目です。"),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertTrue(chunksSelf1.isNotEmpty())
        assertEquals(2, vc.v2TokenCalls)
        assertEquals(1, vc.v2StyleCalls) // Still 1 (cached from Seg0)

        // 2. With target reference WAV: caches style/prompt in loadVoiceProfile and runs CFG flow steps
        val refWav = createDummyWav(sampleRate = 22_050, durationMs = 300)
        engine.loadVoiceProfile(VoiceProfile(id = "target", displayName = "Target", language = "ja", referenceWavPath = refWav))
        assertEquals(2, vc.v2StyleCalls)
        val chunksRef = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "v2-ref", segIndex = 2, text = "ターゲット話者に変換します。"),
            cancelFlag = AtomicBoolean(false),
        ).toList()
        assertTrue(chunksRef.isNotEmpty())
        assertEquals(15, vc.v2EstimatorSteps)
        assertEquals(2, vc.v2StyleCalls) // cached from loadVoiceProfile, not recomputed
        engine.release()
    }

    @Test
    fun seedVcAudioFeaturesComputesMelFbankNearestAndSchedule() {
        val wav22 = FloatArray(4410) { i -> (0.2 * sin(2.0 * PI * 300.0 * i / 22050.0)).toFloat() }
        val basis = SeedVcAudioFeatures.buildDefaultSlaneyMelBasis()
        val (mel, frames) = SeedVcAudioFeatures.computeMelSpectrogram(wav22, basis)
        assertTrue(frames > 10)
        assertEquals(80 * frames, mel.size)
        assertTrue(mel.all { it.isFinite() })

        val wav16 = SeedVcAudioFeatures.resampleSinc(wav22, 22_050, 16_000)
        val (fbank, fbFrames) = SeedVcAudioFeatures.computeKaldiFbankCentered(wav16)
        assertTrue(fbFrames > 10)
        assertEquals(fbFrames * 80, fbank.size)
        // Per-bin mean should be ~0 after centering
        var bin0Sum = 0.0
        for (t in 0 until fbFrames) bin0Sum += fbank[t * 80]
        assertEquals(0.0, bin0Sum / fbFrames, 1e-4)

        val nearest = SeedVcAudioFeatures.nearestTokens(longArrayOf(10L, 20L, 30L), 6)
        assertEquals(listOf(10L, 10L, 20L, 20L, 30L, 30L), nearest.toList())

        val ts = SeedVcAudioFeatures.cfmTimeSchedule(4)
        assertEquals(5, ts.size)
        assertEquals(0.0f, ts.first(), 1e-5f)
        assertEquals(1.0f, ts.last(), 1e-5f)
        assertTrue(ts[1] < 0.25f) // cosine-warped schedule concentrates early steps near t=0
    }
}
