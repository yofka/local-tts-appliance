package com.wearai.localtts.server

import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.HuggingFaceUnigramTokenizer
import com.wearai.localtts.server.engine.IrodoriExecutionMode
import com.wearai.localtts.server.engine.IrodoriGraphLayout
import com.wearai.localtts.server.engine.IrodoriInferenceBackend
import com.wearai.localtts.server.engine.IrodoriRichContextKv
import com.wearai.localtts.server.engine.IrodoriSamplerType
import com.wearai.localtts.server.engine.IrodoriSpeakerEncoding
import com.wearai.localtts.server.engine.IrodoriTextEncoding
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.JapaneseTextNormalizer
import com.wearai.localtts.server.engine.ResolvedIrodoriModelFiles
import com.wearai.localtts.server.engine.VoiceProfile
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
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.PI
import kotlin.math.sin

class IrodoriTtsOnnxEngineTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    private class FakeIrodoriBackend(
        private val silentOutput: Boolean = false,
    ) : IrodoriInferenceBackend {
        override var activeMode: IrodoriExecutionMode = IrodoriExecutionMode.CPU_INT8
        override var diagnostics: String = ""

        var lastRequestedBackend: EngineBackend? = null
        var lastResolvedFiles: ResolvedIrodoriModelFiles? = null
        var speakerEncodeCalls: Int = 0
        var ditStepCalls: Int = 0
        var lastSpeakerLatentPassed: FloatArray? = null

        override fun load(
            files: ResolvedIrodoriModelFiles,
            requestedBackend: EngineBackend,
            cpuThreads: Int,
            qnnCacheDir: File?,
        ) {
            lastRequestedBackend = requestedBackend
            lastResolvedFiles = files
            activeMode = if (requestedBackend == EngineBackend.QNN_HTP) {
                IrodoriExecutionMode.NPU_QNN_HTP
            } else {
                IrodoriExecutionMode.CPU_INT8
            }
            diagnostics = "Fake(${activeMode.label})"
        }

        override fun encodeSpeakerReference(pcmFloat48k: FloatArray): FloatArray {
            speakerEncodeCalls++
            return floatArrayOf(0.25f, 0.5f, 0.75f, 1.0f)
        }

        override fun encodeText(tokenIds: LongArray, attentionMask: LongArray): FloatArray {
            return FloatArray(tokenIds.size * 4) { 0.1f }
        }

        override fun predictLatentFrames(textHidden: FloatArray, tokenCount: Int, maxFrames: Int): Int {
            return 25 // ~1.0 second at 25 Hz latent rate
        }

        override fun buildContextKv(textHidden: FloatArray, speakerLatent: FloatArray?): FloatArray {
            lastSpeakerLatentPassed = speakerLatent
            return floatArrayOf(1.0f, 2.0f)
        }

        override fun runDitStep(
            latents: FloatArray,
            frames: Int,
            latentDim: Int,
            tStart: Float,
            tEnd: Float,
            contextKv: FloatArray,
        ): FloatArray {
            ditStepCalls++
            return FloatArray(frames * latentDim) { 0.05f }
        }

        override fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int): FloatArray {
            val n = 48_000 / 2 // 0.5 s at 48 kHz
            if (silentOutput) return FloatArray(n)
            return FloatArray(n) { i -> (0.25 * sin(2.0 * PI * 220.0 * i / 48_000.0)).toFloat() }
        }

        override fun close() = Unit
    }

    private fun createDummyModelDir(includeQdq: Boolean = true, includeVocos: Boolean = false): File {
        val dir = tempFolder.newFolder("irodori_model_${System.nanoTime()}")
        listOf(
            "text_encoder_int8.onnx",
            "duration.onnx",
            "context_kv.onnx",
            "dit_step_int8.onnx",
            "speaker_encoder.onnx",
            "dacvae_decode.onnx",
        ).forEach { File(dir, it).writeText("dummy") }
        if (includeQdq) File(dir, "dit_step_qdq.onnx").writeText("dummy-qdq")
        if (includeVocos) File(dir, "vocos_decode.onnx").writeText("dummy-vocos")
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
        buf.putShort(1) // PCM
        buf.putShort(1) // mono
        buf.putInt(sampleRate)
        buf.putInt(sampleRate * 2)
        buf.putShort(2)
        buf.putShort(16)
        buf.put("data".toByteArray(Charsets.US_ASCII))
        buf.putInt(dataSize)
        for (i in 0 until n) {
            buf.putShort((0.2 * 32767 * sin(2.0 * PI * 180.0 * i / sampleRate)).toInt().toShort())
        }
        return tempFolder.newFile("ref_${System.nanoTime()}.wav").apply { writeBytes(buf.array()) }
    }

    @Test
    fun japaneseNormalizerHandlesUnitsGlossaryAndV5Tags() {
        val raw = "[calm, natural]Galaxy S26 Ultra の USB-C で 48kHz、遅延 120ms、残量 78%、15:30 に ¥1,500 です。"
        val normalized = JapaneseTextNormalizer.normalize(raw)
        assertTrue(normalized.startsWith("[calm, natural]"))
        assertTrue(normalized.contains("ギャラクシー エス26 ウルトラ"))
        assertTrue(normalized.contains("ユーエスビー シー"))
        assertTrue(normalized.contains("48キロヘルツ"))
        assertTrue(normalized.contains("120ミリ秒"))
        assertTrue(normalized.contains("78パーセント"))
        assertTrue(normalized.contains("15時30分"))
        assertTrue(normalized.contains("1500円"))
    }

    @Test
    fun switchesBetweenNpuMaxQnnHtpAndCpuOnlyModes() = runTest {
        val modelDir = createDummyModelDir(includeQdq = true, includeVocos = true)
        val backend = FakeIrodoriBackend()
        val engine = IrodoriTtsOnnxEngine(backend = backend)

        // 1. NPU Max mode selects QNN_HTP + static QDQ DiT + optional Vocos light decoder
        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(preferredBackend = EngineBackend.QNN_HTP, irodoriSteps = 4),
        )
        assertTrue(engine.isReady)
        assertEquals(IrodoriExecutionMode.NPU_QNN_HTP, engine.activeExecutionMode)
        assertEquals("dit_step_qdq.onnx", backend.lastResolvedFiles?.ditStep?.name)
        assertTrue(backend.lastResolvedFiles?.usingLightDecoder == true)

        // 2. Switching to CPU-only mode uses dit_step_int8.onnx strictly on CPU
        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(preferredBackend = EngineBackend.CPU, cpuThreads = 4, irodoriSteps = 4),
        )
        assertEquals(IrodoriExecutionMode.CPU_INT8, engine.activeExecutionMode)
        assertEquals("dit_step_int8.onnx", backend.lastResolvedFiles?.ditStep?.name)
        engine.release()
    }

    @Test
    fun cachesSpeakerLatentAndStreams48kPcmInFourMeanFlowSteps() = runTest {
        val modelDir = createDummyModelDir(includeQdq = false)
        val refWav = createDummyWav(sampleRate = 24_000, durationMs = 200)
        val backend = FakeIrodoriBackend()
        val engine = IrodoriTtsOnnxEngine(backend = backend)

        engine.initialize(
            modelDir,
            EngineRuntimeConfig(
                preferredBackend = EngineBackend.QNN_HTP,
                irodoriVariantId = "v5-mf",
                irodoriSteps = 4,
            ),
        )
        engine.loadVoiceProfile(
            VoiceProfile(
                id = "fenrir_like",
                displayName = "Fenrir-like",
                language = "ja",
                referenceWavPath = refWav,
            ),
        )
        assertEquals(1, backend.speakerEncodeCalls)

        val chunks = engine.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "utt-1",
                segIndex = 0,
                text = "WebSocket で 48kHz 出力します。",
                language = "ja",
                styleInstruct = "calm, warm",
            ),
            cancelFlag = AtomicBoolean(false),
        ).toList()

        assertEquals(4, backend.ditStepCalls)
        assertNotNull(backend.lastSpeakerLatentPassed)
        assertTrue(chunks.isNotEmpty())
        assertTrue(chunks.last().isLast)
        assertEquals(48_000, chunks.first().sampleRate)
        val totalBytes = chunks.sumOf { it.pcmBytes.size }
        assertEquals(48_000, totalBytes) // 0.5s * 48000 samples/s * 2 bytes/sample
        engine.release()
    }

    @Test
    fun runsDenaPddTwoStepWithDistilled24kDecoderAndStreamingChunks() = runTest {
        val modelDir = createDummyModelDir(includeQdq = true)
        File(modelDir, "distilled_decoder.onnx").writeText("dummy-dena-6.15m")

        var decodeCalls = 0
        val pddBackend = object : IrodoriInferenceBackend {
            override var activeMode = com.wearai.localtts.server.engine.IrodoriExecutionMode.NPU_QNN_HTP
            override var diagnostics = "FakePDD"
            var ditCalls = 0
            var resolved: ResolvedIrodoriModelFiles? = null

            override fun load(files: ResolvedIrodoriModelFiles, requestedBackend: EngineBackend, cpuThreads: Int, qnnCacheDir: File?) {
                resolved = files
            }
            override fun encodeSpeakerReference(pcmFloat48k: FloatArray) = floatArrayOf(1f)
            override fun encodeText(tokenIds: LongArray, attentionMask: LongArray) = FloatArray(tokenIds.size * 4) { 0.1f }
            override fun predictLatentFrames(textHidden: FloatArray, tokenCount: Int, maxFrames: Int) = 60 // > 25 triggers streaming decode
            override fun buildContextKv(textHidden: FloatArray, speakerLatent: FloatArray?) = floatArrayOf(1f)
            override fun runDitStep(latents: FloatArray, frames: Int, latentDim: Int, tStart: Float, tEnd: Float, contextKv: FloatArray): FloatArray {
                ditCalls++
                // Return 2-head concatenated PDD output (frames * 2 * latentDim)
                return FloatArray(frames * 2 * latentDim) { 0.05f }
            }
            override fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int): FloatArray {
                decodeCalls++
                val samplesPerFrame = 960 // 24000 / 25
                return FloatArray(frames * samplesPerFrame) { i -> (0.2 * sin(2.0 * PI * 220.0 * i / 24_000.0)).toFloat() }
            }
            override fun close() = Unit
        }

        val schedule = IrodoriTtsOnnxEngine.pddTimeSchedule(2)
        assertEquals(3, schedule.size)
        assertEquals(1.0f, schedule[0], 1e-5f)
        assertEquals(0.0f, schedule[2], 1e-5f)
        assertTrue(schedule[1] in 0.65f..0.75f) // cos(pi/4) ~= 0.7071

        val engine = IrodoriTtsOnnxEngine(backend = pddBackend)
        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(
                preferredBackend = EngineBackend.QNN_HTP,
                irodoriVariantId = "v5-pdd-2step",
                preferDistilledDecoder = true,
                enableStreamingDecode = true,
            ),
        )
        assertEquals(24_000, engine.capabilities.nativeSampleRate)
        assertEquals("dena-distilled", pddBackend.resolved?.decoderLabel)

        val chunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "pdd2-stream", segIndex = 0, text = "DeNA の 2 ステップ蒸留モデルをストリーミング再生します。"),
            cancelFlag = AtomicBoolean(false),
        ).toList()

        assertEquals(2, pddBackend.ditCalls)
        assertEquals(3, decodeCalls) // 60 frames / 25 frames per streaming window = 3 decode windows
        assertTrue(chunks.isNotEmpty())
        assertTrue(chunks.last().isLast)
        assertEquals(24_000, chunks.first().sampleRate)
        engine.release()
    }

    @Test
    fun honorsBargeInCancellationFlag() = runTest {
        val modelDir = createDummyModelDir(includeQdq = false)
        val backend = FakeIrodoriBackend()
        val engine = IrodoriTtsOnnxEngine(backend = backend)

        engine.initialize(modelDir, EngineRuntimeConfig(preferredBackend = EngineBackend.CPU))
        val cancelled = AtomicBoolean(true)
        val chunks = engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "utt-cancel", segIndex = 0, text = "キャンセル確認"),
            cancelFlag = cancelled,
        ).toList()

        assertTrue(chunks.isEmpty())
        assertEquals(0, backend.ditStepCalls)
        engine.release()
    }

    @Test
    fun registryProvidesIrodoriTtsOnnxEngine() {
        val registry = EngineRegistry()
        assertTrue(registry.availableEngineIds().contains(IrodoriTtsOnnxEngine.ENGINE_ID))
        val created = registry.create(IrodoriTtsOnnxEngine.ENGINE_ID)
        assertEquals(IrodoriTtsOnnxEngine.ENGINE_ID, created.id)
        assertFalse(created.isReady)
    }

    @Test
    fun unigramTokenizerSegmentsJapaneseWithMetaspaceAndByteFallback() {
        val tokJson = """
            {
              "version": "1.0",
              "added_tokens": [
                {"id": 0, "content": "<unk>", "special": true},
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true},
                {"id": 3, "content": "<pad>", "special": true}
              ],
              "pre_tokenizer": {
                "type": "Metaspace",
                "replacement": "▁",
                "prepend_scheme": "never",
                "split": false
              },
              "model": {
                "type": "Unigram",
                "unk_id": 0,
                "byte_fallback": true,
                "vocab": [
                  ["<unk>", 0.0],
                  ["<s>", 0.0],
                  ["</s>", 0.0],
                  ["<pad>", 0.0],
                  ["こんにちは", -3.0],
                  ["こん", -4.0],
                  ["にちは", -4.0],
                  ["▁", -2.0],
                  ["世界", -3.5],
                  ["<0x21>", -9.0]
                ]
              }
            }
        """.trimIndent()

        val tokenizer = HuggingFaceUnigramTokenizer.fromJsonString(tokJson)
        assertEquals(1, tokenizer.bosTokenId)
        assertEquals(3, tokenizer.padTokenId)

        // "こんにちは 世界!" -> [<s>(1), こんにちは(4), ▁(7), 世界(8), <0x21>(9)]
        val ids = tokenizer.encode("こんにちは 世界!", addBos = true)
        assertEquals(listOf(1L, 4L, 7L, 8L, 9L), ids.toList())

        val noBos = tokenizer.encode("こんにちは", addBos = false)
        assertEquals(listOf(4L), noBos.toList())
    }

    @Test
    fun resolveModelFilesReadsExportConfigJsonAndDetectsMeanFlowAndTokenizer() {
        val modelDir = createDummyModelDir(includeQdq = false)
        File(modelDir, "config.json").writeText(
            """
            {
              "model": {
                "flow_parameterization": "meanflow",
                "latent_dim": 32,
                "num_layers": 12,
                "text_add_bos": true,
                "text_dim": 512,
                "speaker_dim": 768,
                "caption_dim": 512,
                "use_caption_condition": true
              },
              "export": {
                "sample_rate": 48000,
                "hop_length": 1920,
                "default_num_steps": 4,
                "has_caption": true,
                "flow_parameterization": "meanflow"
              }
            }
            """.trimIndent(),
        )
        val tokDir = File(modelDir, "tokenizer").apply { mkdirs() }
        File(tokDir, "tokenizer.json").writeText("{}")

        val resolved = IrodoriTtsOnnxEngine.resolveModelFiles(
            modelDir = modelDir,
            preferredBackend = EngineBackend.QNN_HTP,
            variantId = "v5-pdd-2step", // Even if UI defaults to PDD, config.json overrides to MeanFlow
            preferDistilledDecoder = true,
        )
        assertEquals(IrodoriSamplerType.MEANFLOW, resolved.samplerType)
        assertEquals(48_000, resolved.effectiveSampleRate)
        assertEquals(4, resolved.manifest.defaultSteps)
        assertEquals(12, resolved.manifest.numLayers)
        assertTrue(resolved.manifest.textAddBos)
        assertNotNull(resolved.tokenizerFile)
        assertEquals("tokenizer.json", resolved.tokenizerFile?.name)
    }

    @Test
    fun trimsTrailingSilenceWhilePreservingShortTailMargin() {
        val sr = 48_000
        // 1.0s tone followed by 1.5s silence
        val audio = FloatArray((sr * 2.5).toInt()) { i ->
            if (i < sr) (0.25 * sin(2.0 * PI * 220.0 * i / sr)).toFloat() else 0.0f
        }
        val trimmed = IrodoriTtsOnnxEngine.trimTrailingSilence(audio, sr)
        // Expected length: ~1.0s + 0.12s margin = ~1.12s (far shorter than 2.5s)
        assertTrue("Expected trimmed < 1.3s, got ${trimmed.size / sr.toDouble()}s", trimmed.size < (sr * 1.3).toInt())
        assertTrue("Expected trimmed >= 1.0s, got ${trimmed.size / sr.toDouble()}s", trimmed.size >= sr)
    }

    @Test
    fun autoLocksSpeakerAcrossSegmentsAndEnforcesFourStepsForMeanFlowConfig() = runTest {
        val modelDir = createDummyModelDir(includeQdq = false)
        File(modelDir, "config.json").writeText(
            """
            {
              "model": { "flow_parameterization": "meanflow", "latent_dim": 32, "num_layers": 12 },
              "export": { "sample_rate": 48000, "hop_length": 1920, "default_num_steps": 4, "flow_parameterization": "meanflow" }
            }
            """.trimIndent(),
        )

        var speakerExtractCalls = 0
        val seenSpeakers = mutableListOf<IrodoriSpeakerEncoding?>()
        var ditStepsInLastSeg = 0
        val backend = object : IrodoriInferenceBackend {
            override val activeMode = IrodoriExecutionMode.CPU_INT8
            override val diagnostics = "FakeAutoSpeaker"
            override fun load(files: ResolvedIrodoriModelFiles, requestedBackend: EngineBackend, cpuThreads: Int, qnnCacheDir: File?) = Unit
            override fun encodeSpeakerReference(pcmFloat48k: FloatArray) = floatArrayOf()
            override fun encodeSpeakerFromLatents(latents: FloatArray, frames: Int, latentDim: Int): IrodoriSpeakerEncoding {
                speakerExtractCalls++
                return IrodoriSpeakerEncoding(
                    speakerState = FloatArray(4 * 768) { 0.5f },
                    speakerMask = FloatArray(4) { 1.0f },
                    frameCount = 4,
                    hiddenDim = 768,
                )
            }
            override fun encodeText(tokenIds: LongArray, attentionMask: LongArray) = FloatArray(tokenIds.size * 512) { 0.1f }
            override fun predictLatentFrames(textHidden: FloatArray, tokenCount: Int, maxFrames: Int) = 24
            override fun buildContextKv(textHidden: FloatArray, speakerLatent: FloatArray?) = floatArrayOf(1f)
            override fun buildContextKvRich(
                textEncoding: IrodoriTextEncoding,
                captionEncoding: IrodoriTextEncoding?,
                speakerLatent: FloatArray?,
                speakerEncoding: IrodoriSpeakerEncoding?,
                styleEncoding: IrodoriTextEncoding?,
            ): IrodoriRichContextKv {
                seenSpeakers.add(speakerEncoding)
                ditStepsInLastSeg = 0
                return super.buildContextKvRich(textEncoding, captionEncoding, speakerLatent, speakerEncoding, styleEncoding)
            }
            override fun runDitStep(latents: FloatArray, frames: Int, latentDim: Int, tStart: Float, tEnd: Float, contextKv: FloatArray): FloatArray {
                ditStepsInLastSeg++
                return FloatArray(frames * latentDim) { 0.02f }
            }
            override fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int): FloatArray {
                return FloatArray(24_000) { i -> (0.2 * sin(2.0 * PI * 220.0 * i / 48_000.0)).toFloat() }
            }
            override fun close() = Unit
        }

        val engine = IrodoriTtsOnnxEngine(backend = backend)
        // Initialize with default PDD 2-step UI settings against MeanFlow 4-step config.json
        engine.initialize(
            modelDir = modelDir,
            config = EngineRuntimeConfig(
                preferredBackend = EngineBackend.CPU,
                irodoriVariantId = "v5-pdd-2step",
                irodoriSteps = 2,
                enableStreamingDecode = false,
                irodoriAsyncSpeakerLock = false,
            ),
        )

        // Segment 0: no speaker locked yet; should run 4 steps and then lock speaker via speaker_encoder
        engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "utt-multi", segIndex = 0, text = "一文目です。"),
            AtomicBoolean(false),
        ).toList()
        assertEquals(4, ditStepsInLastSeg)
        assertEquals(1, speakerExtractCalls)
        assertEquals(null, seenSpeakers[0])

        // Segment 1: reuses locked speaker automatically
        engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "utt-multi", segIndex = 1, text = "二文目です。"),
            AtomicBoolean(false),
        ).toList()
        assertEquals(4, ditStepsInLastSeg)
        assertEquals(1, speakerExtractCalls) // Reused without re-encoding
        assertNotNull(seenSpeakers[1])
        engine.release()
    }

    @Test
    fun boundsDurationMaxFramesForShortJapaneseUtterancesWithoutClippingNormalText() {
        val tiny = IrodoriTtsOnnxEngine.maxReasonableFramesForText("はい。", 25.0f, 256)
        assertEquals(32, tiny)

        val shortClause = IrodoriTtsOnnxEngine.maxReasonableFramesForText("確認しますね。", 25.0f, 256)
        assertTrue("Expected short clause cap in 55..75 frames, got $shortClause", shortClause in 55..75)

        val groupedShort = IrodoriTtsOnnxEngine.maxReasonableFramesForText("あ、わかりました。確認しますね。", 25.0f, 256)
        assertTrue("Expected grouped 16-char reply >= 100 frames (4.0s), got $groupedShort", groupedShort >= 100)

        val longText = IrodoriTtsOnnxEngine.maxReasonableFramesForText(
            "今日は一月一日です。辛い料理を食べに行きます。日本橋で待ち合わせましょう。",
            25.0f,
            256,
        )
        assertEquals(256, longText)
    }

    @Test
    fun resolvesFast24kDecoderRecordsStageProfileAndCachesStyleCaption() = runTest {
        val modelDir = createDummyModelDir(includeQdq = false)
        File(modelDir, "fast_decoder_24k.onnx").writeText("dummy-fast-24k")
        File(modelDir, "config.json").writeText(
            """
            {
              "model": {
                "flow_parameterization": "meanflow",
                "latent_dim": 32,
                "num_layers": 12,
                "text_dim": 512,
                "speaker_dim": 768,
                "caption_dim": 512,
                "use_caption_condition": true
              },
              "export": {
                "sample_rate": 48000,
                "hop_length": 1920,
                "default_num_steps": 4,
                "has_caption": true,
                "flow_parameterization": "meanflow"
              }
            }
            """.trimIndent(),
        )

        var textEncodeCalls = 0
        val backend = object : IrodoriInferenceBackend {
            override var activeMode = IrodoriExecutionMode.CPU_INT8
            override var diagnostics = "FakeHybrid"
            override val submodelProviders = mapOf("dit" to "CPU_MLAS(8T)", "dec" to "CPU_XNN(8T)")
            var resolved: ResolvedIrodoriModelFiles? = null

            override fun load(files: ResolvedIrodoriModelFiles, requestedBackend: EngineBackend, cpuThreads: Int, qnnCacheDir: File?) {
                resolved = files
            }
            override fun encodeSpeakerReference(pcmFloat48k: FloatArray) = floatArrayOf(1f)
            override fun encodeText(tokenIds: LongArray, attentionMask: LongArray): FloatArray {
                textEncodeCalls++
                return FloatArray(tokenIds.size * 512) { 0.1f }
            }
            override fun predictLatentFrames(textHidden: FloatArray, tokenCount: Int, maxFrames: Int) = 45
            override fun buildContextKv(textHidden: FloatArray, speakerLatent: FloatArray?) = floatArrayOf(1f)
            override fun runDitStep(latents: FloatArray, frames: Int, latentDim: Int, tStart: Float, tEnd: Float, contextKv: FloatArray): FloatArray =
                FloatArray(frames * latentDim) { 0.02f }
            override fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int): FloatArray =
                FloatArray(frames * 960) { i -> (0.2 * sin(2.0 * PI * 220.0 * i / 24_000.0)).toFloat() }
            override fun close() = Unit
        }

        val engine = IrodoriTtsOnnxEngine(backend = backend)
        engine.initialize(
            modelDir = modelDir,
            config = EngineLaunchParams.recommendedForEngine(IrodoriTtsOnnxEngine.ENGINE_ID).toRuntimeConfig(),
        )

        assertEquals("fast_decoder_24k.onnx", backend.resolved?.decoder?.name)
        assertEquals("fast-24k", backend.resolved?.decoderLabel)
        assertEquals(24_000, engine.capabilities.nativeSampleRate)

        val style = "落ち着いた優しい女性の声"
        engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "u1", segIndex = 0, text = "一回目の発話です。", styleInstruct = style),
            AtomicBoolean(false),
        ).toList()
        assertEquals(2, textEncodeCalls) // text + caption
        val p1 = engine.lastStageProfile
        assertNotNull(p1)
        assertEquals("fast-24k", p1!!.decoderLabel)
        assertEquals(false, p1.capCached)
        assertEquals(true, p1.streamingDecode)
        assertEquals(15, p1.streamChunkFrames)
        assertEquals(4, p1.streamOverlapFrames)
        assertEquals(3, p1.decWindows) // 45 frames / 15-frame windows

        engine.synthesizeStream(
            EngineSynthesisRequest(uttId = "u2", segIndex = 0, text = "二回目の発話です。", styleInstruct = style),
            AtomicBoolean(false),
        ).toList()
        assertEquals(3, textEncodeCalls) // text only; caption served from cache!
        val p2 = engine.lastStageProfile
        assertNotNull(p2)
        assertEquals(true, p2!!.capCached)
        assertTrue(engine.runtimeDiagnostics.contains("cap=0ms(hit)"))
        engine.release()
    }

    @Test
    fun resolvesWithgumiV5EightModelPackAndSwapsInFastDecoder24k() = runTest {
        val dir = tempFolder.newFolder("irodori_v5_withgumi")
        listOf(
            "text_frontend.int8.onnx",
            "style_frontend.int8.onnx",
            "voice_frontend.int8.onnx",
            "speaker_encoder.int8.onnx",
            "prefix_encoder.int8.onnx",
            "duration.int8.onnx",
            "dit.int8_dyn.onnx",
            "dacvae_decoder.fp32_dyn.onnx",
            "dacvae_decoder.int8_dyn.onnx",
            "fast_decoder_24k.onnx",
            "tokenizer.json",
        ).forEach { File(dir, it).writeText("dummy") }

        val resolvedFast = IrodoriTtsOnnxEngine.resolveModelFiles(
            modelDir = dir,
            preferredBackend = EngineBackend.CPU,
            preferDistilledDecoder = true,
        )
        assertEquals(IrodoriGraphLayout.V5_EIGHT_MODEL, resolvedFast.graphLayout)
        assertEquals("text_frontend.int8.onnx", resolvedFast.textEncoder.name)
        assertEquals("voice_frontend.int8.onnx", resolvedFast.voiceFrontend?.name)
        assertEquals("style_frontend.int8.onnx", resolvedFast.styleFrontend?.name)
        assertEquals("prefix_encoder.int8.onnx", resolvedFast.prefixEncoder?.name)
        assertEquals("duration.int8.onnx", resolvedFast.duration.name)
        assertEquals("dit.int8_dyn.onnx", resolvedFast.ditStep.name)
        assertEquals(null, resolvedFast.contextKv)
        assertEquals("fast_decoder_24k.onnx", resolvedFast.decoder.name)
        assertEquals("fast-24k", resolvedFast.decoderLabel)
        assertEquals(24_000, resolvedFast.effectiveSampleRate)

        val resolved48k = IrodoriTtsOnnxEngine.resolveModelFiles(
            modelDir = dir,
            preferredBackend = EngineBackend.CPU,
            preferDistilledDecoder = false,
        )
        // Must pick FP32 decoder, never noisy dacvae_decoder.int8_dyn.onnx
        assertEquals("dacvae_decoder.fp32_dyn.onnx", resolved48k.decoder.name)
        assertEquals(48_000, resolved48k.effectiveSampleRate)
    }

    @Test
    fun v5EightModelRoutesVoiceCaptionToVoiceFrontendWithoutPrependingBracketTag() = runTest {
        val dir = tempFolder.newFolder("irodori_v5_route")
        listOf(
            "text_frontend.int8.onnx",
            "style_frontend.int8.onnx",
            "voice_frontend.int8.onnx",
            "speaker_encoder.int8.onnx",
            "prefix_encoder.int8.onnx",
            "duration.int8.onnx",
            "dit.int8_dyn.onnx",
            "dacvae_decoder.fp32_dyn.onnx",
            "fast_decoder_24k.onnx",
        ).forEach { File(dir, it).writeText("dummy") }

        var textCalls = 0
        var voiceCalls = 0
        var styleCalls = 0
        val backend = object : IrodoriInferenceBackend {
            override var activeMode = IrodoriExecutionMode.CPU_INT8
            override var diagnostics = "FakeV5"
            override fun load(files: ResolvedIrodoriModelFiles, requestedBackend: EngineBackend, cpuThreads: Int, qnnCacheDir: File?) = Unit
            override fun encodeSpeakerReference(pcmFloat48k: FloatArray) = floatArrayOf(1f)
            override fun encodeText(tokenIds: LongArray, attentionMask: LongArray): FloatArray {
                textCalls++
                return FloatArray(tokenIds.size * 512) { 0.1f }
            }
            override fun encodeVoiceCaptionRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding {
                voiceCalls++
                return IrodoriTextEncoding(FloatArray(tokenIds.size * 512) { 0.2f }, null, tokenIds.size, 512, FloatArray(tokenIds.size) { 1f })
            }
            override fun encodeStyleInstructRich(tokenIds: LongArray, attentionMask: LongArray): IrodoriTextEncoding {
                styleCalls++
                return IrodoriTextEncoding(FloatArray(tokenIds.size * 512) { 0.3f }, null, tokenIds.size, 512, FloatArray(tokenIds.size) { 1f })
            }
            override fun predictLatentFrames(textHidden: FloatArray, tokenCount: Int, maxFrames: Int) = 25
            override fun buildContextKv(textHidden: FloatArray, speakerLatent: FloatArray?) = floatArrayOf(1f)
            override fun runDitStep(latents: FloatArray, frames: Int, latentDim: Int, tStart: Float, tEnd: Float, contextKv: FloatArray) =
                FloatArray(frames * latentDim) { 0.05f }
            override fun decodeWaveform(latents: FloatArray, frames: Int, latentDim: Int) =
                FloatArray(24_000 / 2) { i -> (0.2 * sin(2.0 * PI * 220.0 * i / 24_000.0)).toFloat() }
            override fun close() = Unit
        }

        val engine = IrodoriTtsOnnxEngine(backend = backend)
        engine.initialize(dir, EngineRuntimeConfig(preferredBackend = EngineBackend.CPU, irodoriSteps = 4))
        engine.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "v5-1",
                segIndex = 0,
                text = "[laugh] テスト発話です。",
                voiceId = "irodori_female_bright",
                styleInstruct = "style: 優しくゆっくり話す",
            ),
            AtomicBoolean(false),
        ).toList()

        assertEquals(1, textCalls)
        assertEquals(1, voiceCalls)
        assertEquals(1, styleCalls)
        engine.release()
    }

    @Test
    fun v5TokenSplitsTsvLoadsAndReplacesMisreadTokensWhilePreservingTags() {
        val assetTsv = File("src/main/assets/irodori/v5_token_splits.tsv")
        assertTrue("Bundled v5_token_splits.tsv must exist", assetTsv.isFile)
        val count = com.wearai.localtts.server.engine.IrodoriV5TokenSplits.loadFromFile(assetTsv)
        assertEquals(1644, count)

        val miniVocabJson = """
            {
              "added_tokens": [{"id": 1, "content": "<s>", "special": true}],
              "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always"},
              "model": {
                "type": "Unigram",
                "unk_id": 0,
                "byte_fallback": false,
                "vocab": [
                  ["<unk>", 0.0],
                  ["<s>", 0.0],
                  ["▁", -1.0],
                  ["GOOGLE", -2.0],
                  ["Google", -3.0],
                  ["SOFTWARE", -2.0],
                  ["Soft", -3.0],
                  ["ware", -3.0],
                  ["[", -1.0],
                  ["]", -1.0]
                ]
              }
            }
        """.trimIndent()
        val tok = HuggingFaceUnigramTokenizer.fromJsonString(miniVocabJson)
            .withTokenSplits(com.wearai.localtts.server.engine.IrodoriV5TokenSplits.currentSplits())
        assertEquals(2, tok.tokenSplitCount)

        // With splits OFF: GOOGLE stays id 3, SOFTWARE stays id 5
        val rawIds = tok.encode("GOOGLE SOFTWARE", addBos = false, applyTokenSplits = false).toList()
        assertEquals(listOf(2L, 3L, 2L, 5L), rawIds)

        // With splits ON: GOOGLE -> Google (4), SOFTWARE -> Soft|ware (6, 7)
        val splitIds = tok.encode("GOOGLE SOFTWARE", addBos = false, applyTokenSplits = true).toList()
        assertEquals(listOf(2L, 4L, 2L, 6L, 7L), splitIds)

        // Annotation tags ([GOOGLE]) keep original token IDs untouched
        val tagIds = tok.encode("[GOOGLE] SOFTWARE", addBos = false, applyTokenSplits = true).toList()
        assertEquals(listOf(2L, 8L, 3L, 9L, 2L, 6L, 7L), tagIds)
    }

    @Test
    fun peakGuardScalesOvershootsWithoutClippingAndLeavesNormalSignalUntouched() {
        val normal = floatArrayOf(-0.5f, 0.25f, 0.8f)
        assertEquals(1.0f, IrodoriTtsOnnxEngine.computePeakGuardGain(normal), 1e-6f)

        val overshoot = floatArrayOf(1.0f, 2.0f, -1.0f)
        val gain = IrodoriTtsOnnxEngine.computePeakGuardGain(overshoot)
        assertEquals(0.5f, gain, 1e-6f)
        val pcm = IrodoriTtsOnnxEngine.floatToPcm16Le(overshoot, 0, overshoot.size, gain)
        val buf = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(16384.toShort(), buf.short)
        assertEquals(32767.toShort(), buf.short)
        assertEquals((-16383).toShort(), buf.short)
    }
}
