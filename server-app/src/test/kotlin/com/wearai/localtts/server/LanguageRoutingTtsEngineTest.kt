package com.wearai.localtts.server

import com.wearai.localtts.server.engine.AndroidSystemTtsSource
import com.wearai.localtts.server.engine.EngineBackend
import com.wearai.localtts.server.engine.EngineCapabilities
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.LanguageDetectionMode
import com.wearai.localtts.server.engine.LanguageResolver
import com.wearai.localtts.server.engine.LanguageRoutingTtsEngine
import com.wearai.localtts.server.engine.MlKitLanguageDetector
import com.wearai.localtts.server.engine.NeuTtsMiniEngine
import com.wearai.localtts.server.engine.PcmAudioChunk
import com.wearai.localtts.server.engine.PureKotlinLanguageDetector
import com.wearai.localtts.server.engine.Qwen3TtsMnnEngine
import com.wearai.localtts.server.engine.RoutingLoadPolicy
import com.wearai.localtts.server.engine.TtsEngine
import com.wearai.localtts.server.engine.VoiceProfile
import com.wearai.localtts.server.service.TtsForegroundService
import com.wearai.localtts.server.systemtts.SystemTtsLocaleVoiceMapper
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

class LanguageRoutingTtsEngineTest {

    private class FakeSubEngine(
        override val id: String,
        private val sampleRate: Int = 24_000,
        private val sampleCount: Int = 480,
    ) : TtsEngine {
        var initCount = 0
        var releaseCount = 0
        var lastConfig: EngineRuntimeConfig? = null
        val receivedRequests = mutableListOf<EngineSynthesisRequest>()

        override val capabilities: EngineCapabilities = EngineCapabilities(
            supportedLanguages = setOf("auto", "ja", "en", "es"),
            nativeSampleRate = sampleRate,
            supportsStyleInstruct = true,
            supportsStreaming = true,
            requiresReferenceAudio = false,
        )

        override var isReady: Boolean = false
            private set

        override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) {
            initCount++
            lastConfig = config
            isReady = true
        }

        override suspend fun loadVoiceProfile(profile: VoiceProfile) = Unit

        override fun synthesizeStream(
            request: EngineSynthesisRequest,
            cancelFlag: AtomicBoolean,
        ): Flow<PcmAudioChunk> = flow {
            receivedRequests.add(request)
            val bytes = ByteArray(sampleCount * 2)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until sampleCount) {
                bb.putShort(((i % 64) * 100).toShort())
            }
            emit(PcmAudioChunk(seqNo = 0, sampleRate = sampleRate, pcmBytes = bytes, isLast = true))
        }

        override suspend fun release() {
            releaseCount++
            isReady = false
        }
    }

    @Test
    fun pureKotlinDetectorClassifiesJapaneseMixedEnglishAndSpanish() = runTest {
        val detector = PureKotlinLanguageDetector()

        assertEquals("ja", detector.detect("こんにちは、今日はいい天気ですね。").language)
        assertEquals(
            "ja",
            detector.detect("Galaxy S26 Ultra の USB-C で WebSocket 経由の 48kHz Raw PCM をストリーミングしています。").language,
        )
        assertEquals("en", detector.detect("Hello, how are you doing today? Please check the server status.").language)
        assertEquals("en", detector.detect("I'm testing offline speech synthesis on this device.").language)
        assertEquals("es", detector.detect("¡Hola! ¿Cómo estás hoy? Muchas gracias por tu ayuda.").language)
        assertEquals("es", detector.detect("Hola, como estas? Gracias por tu ayuda con el servidor hoy.").language)
        assertEquals("ja", detector.detect("123456").language)
    }

    @Test
    fun languageResolverPrioritizesExplicitRequestOverAutoDetection() = runTest {
        val resolver = LanguageResolver(PureKotlinLanguageDetector())

        // Explicit language overrides text content
        val forcedEs = resolver.resolve("es", "Hello world")
        assertEquals("es", forcedEs.language)
        assertEquals("req", forcedEs.source)

        val forcedEn = resolver.resolve("en-US", "Buenos días amigo")
        assertEquals("en", forcedEn.language)
        assertEquals("req", forcedEn.source)

        // Blank or "auto" invokes auto-detection
        val autoEs = resolver.resolve("auto", "¡Hola! Estoy probando el servidor local.")
        assertEquals("es", autoEs.language)
        assertEquals("kotlin", autoEs.source)

        val autoEn = resolver.resolve("", "This is a local speech synthesis test.")
        assertEquals("en", autoEn.language)
        assertEquals("kotlin", autoEn.source)
    }

    @Test
    fun mlKitDetectorFallsBackCleanlyOnJvmAndPreservesJapaneseMixedFastPath() = runTest {
        val detector = MlKitLanguageDetector()
        val mixedJa = detector.detect("API のレスポンスを WebSocket で返します。")
        assertEquals("ja", mixedJa.language)

        // On JVM unit tests ML Kit client is unavailable, so fallback classifies accurately
        val en = detector.detect("Hello, welcome to the local speech synthesis system.")
        assertEquals("en", en.language)
        val es = detector.detect("¡Hola! Gracias por usar este sistema de voz.")
        assertEquals("es", es.language)
        detector.close()
    }

    @Test
    fun eagerRoutingLoadsBothEnginesAndRoutesRandomJaEnEsWithCorrectVoicesAndResampling() = runTest {
        val jaFake = FakeSubEngine(id = "irodori-cpu-native", sampleRate = 48_000, sampleCount = 960)
        val nonJaFake = FakeSubEngine(id = NeuTtsMiniEngine.ENGINE_ID, sampleRate = 24_000, sampleCount = 480)

        val router = LanguageRoutingTtsEngine(
            jaEngineId = "irodori-cpu-native",
            nonJaEngineId = NeuTtsMiniEngine.ENGINE_ID,
            engineFactory = { id ->
                when (id) {
                    "irodori-cpu-native" -> jaFake
                    NeuTtsMiniEngine.ENGINE_ID -> nonJaFake
                    else -> error("Unexpected engineId=$id")
                }
            },
            modelDirResolver = { null },
        )

        router.initialize(
            modelDir = null,
            config = EngineRuntimeConfig(
                preferredBackend = EngineBackend.CPU,
                multilingualRoutingEnabled = true,
                nonJaEngineId = NeuTtsMiniEngine.ENGINE_ID,
                nonJaBackend = EngineBackend.CPU,
                routingLoadPolicy = RoutingLoadPolicy.EAGER,
                languageDetectionMode = LanguageDetectionMode.PURE_KOTLIN,
                routingEnVoiceId = "oscar",
                routingEsVoiceId = "diego",
            ),
        )

        // EAGER loads both engines at startup
        assertEquals(1, jaFake.initCount)
        assertEquals(1, nonJaFake.initCount)
        assertTrue(router.isReady)

        // 1. Japanese (auto) -> jaFake, resampled from 48kHz (960 samples) to 24kHz (480 samples)
        val jaChunks = router.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "u1",
                segIndex = 0,
                text = "あ、わかりました。確認しますね。",
                language = "auto",
                voiceId = "irodori_female_calm",
                styleInstruct = "落ち着いた女性の声",
            ),
            AtomicBoolean(false),
        ).toList()
        assertEquals(1, jaFake.receivedRequests.size)
        assertEquals("ja", jaFake.receivedRequests.last().language)
        assertEquals(24_000, jaChunks.first().sampleRate)
        assertEquals(480 * 2, jaChunks.first().pcmBytes.size)

        // 2. English (auto) -> nonJaFake with configured "oscar" voice, Japanese caption stripped
        val enChunks = router.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "u2",
                segIndex = 0,
                text = "Hello! I am testing the local speech server.",
                language = "auto",
                voiceId = "irodori_female_calm",
                styleInstruct = "落ち着いた女性の声",
            ),
            AtomicBoolean(false),
        ).toList()
        assertEquals(1, nonJaFake.receivedRequests.size)
        assertEquals("en", nonJaFake.receivedRequests.last().language)
        assertEquals("oscar", nonJaFake.receivedRequests.last().voiceId)
        assertEquals(null, nonJaFake.receivedRequests.last().styleInstruct)
        assertEquals(24_000, enChunks.first().sampleRate)

        // 3. Spanish (explicit request) -> nonJaFake with configured "diego" voice
        router.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "u3",
                segIndex = 0,
                text = "Buenos días, todo listo.",
                language = "es",
                voiceId = "default",
            ),
            AtomicBoolean(false),
        ).toList()
        assertEquals(2, nonJaFake.receivedRequests.size)
        assertEquals("es", nonJaFake.receivedRequests.last().language)
        assertEquals("diego", nonJaFake.receivedRequests.last().voiceId)
        assertTrue(router.runtimeDiagnostics.contains("route=es(req)->neutts-mini-1[diego]"))

        // 4. Live voice switch without reload
        router.updateNonJaVoices(enVoice = "amelia", esVoice = "lucia")
        router.synthesizeStream(
            EngineSynthesisRequest(
                uttId = "u4",
                segIndex = 0,
                text = "¡Hola! Gracias por tu ayuda.",
                language = "auto",
                voiceId = "default",
            ),
            AtomicBoolean(false),
        ).toList()
        assertEquals("lucia", nonJaFake.receivedRequests.last().voiceId)

        router.release()
        assertEquals(1, jaFake.releaseCount)
        assertEquals(1, nonJaFake.releaseCount)
        assertFalse(router.isReady)
    }

    @Test
    fun lazyRoutingDefersSecondaryEngineLoadUntilFirstNonJapaneseUtterance() = runTest {
        val jaFake = FakeSubEngine(id = "chibi-tts")
        val nonJaFake = FakeSubEngine(id = "lfm3-audio-gguf")

        val router = LanguageRoutingTtsEngine(
            jaEngineId = "chibi-tts",
            nonJaEngineId = "lfm3-audio-gguf",
            engineFactory = { id -> if (id == "chibi-tts") jaFake else nonJaFake },
            modelDirResolver = { null },
        )

        router.initialize(
            modelDir = null,
            config = EngineRuntimeConfig(
                multilingualRoutingEnabled = true,
                nonJaEngineId = "lfm3-audio-gguf",
                nonJaBackend = EngineBackend.OPENCL,
                routingLoadPolicy = RoutingLoadPolicy.LAZY,
                languageDetectionMode = LanguageDetectionMode.PURE_KOTLIN,
            ),
        )

        // LAZY initializes only JA engine at startup
        assertEquals(1, jaFake.initCount)
        assertEquals(0, nonJaFake.initCount)
        assertTrue(router.runtimeDiagnostics.contains("lazy-pending"))

        // Japanese utterance does not trigger non-JA load
        router.synthesizeStream(
            EngineSynthesisRequest(uttId = "u1", segIndex = 0, text = "テストです。", language = "auto"),
            AtomicBoolean(false),
        ).toList()
        assertEquals(0, nonJaFake.initCount)

        // First Spanish utterance lazily initializes non-JA engine once
        router.synthesizeStream(
            EngineSynthesisRequest(uttId = "u2", segIndex = 0, text = "¡Hola mundo!", language = "auto"),
            AtomicBoolean(false),
        ).toList()
        assertEquals(1, nonJaFake.initCount)
        assertEquals(EngineBackend.OPENCL, nonJaFake.lastConfig?.preferredBackend)
        assertEquals("es", nonJaFake.receivedRequests.last().language)
        assertEquals("es_female", nonJaFake.receivedRequests.last().voiceId)

        // Second English utterance reuses already-loaded non-JA engine
        router.synthesizeStream(
            EngineSynthesisRequest(uttId = "u3", segIndex = 0, text = "Good morning!", language = "auto"),
            AtomicBoolean(false),
        ).toList()
        assertEquals(1, nonJaFake.initCount)
        assertEquals("en_female", nonJaFake.receivedRequests.last().voiceId)
    }

    @Test
    fun samePrimaryAndSecondaryEngineSharesSingleInstance() = runTest {
        var createdCount = 0
        val sharedFake = FakeSubEngine(id = NeuTtsMiniEngine.ENGINE_ID)
        val router = LanguageRoutingTtsEngine(
            jaEngineId = NeuTtsMiniEngine.ENGINE_ID,
            nonJaEngineId = NeuTtsMiniEngine.ENGINE_ID,
            engineFactory = {
                createdCount++
                sharedFake
            },
            modelDirResolver = { null },
        )

        router.initialize(
            modelDir = null,
            config = EngineRuntimeConfig(
                multilingualRoutingEnabled = true,
                nonJaEngineId = NeuTtsMiniEngine.ENGINE_ID,
                routingLoadPolicy = RoutingLoadPolicy.EAGER,
            ),
        )

        assertTrue(router.sharesSingleEngine)
        assertEquals(1, createdCount)
        assertEquals(1, sharedFake.initCount)
        router.release()
        assertEquals(1, sharedFake.releaseCount)
    }

    @Test
    fun launchParamsRoundTripRoutingFieldsAndSpanishEngineSupport() {
        val params = EngineLaunchParams(
            engineId = "irodori-cpu-native",
            multilingualRoutingEnabled = true,
            nonJaEngineId = NeuTtsMiniEngine.ENGINE_ID,
            nonJaBackend = EngineBackend.CPU,
            routingLoadPolicy = RoutingLoadPolicy.LAZY,
            languageDetectionMode = LanguageDetectionMode.ML_KIT,
            routingEnVoiceId = "amelia",
            routingEsVoiceId = "lucia",
        )
        val encoded = TtsForegroundService.encodeLaunchParams(params)
        val decoded = Json { ignoreUnknownKeys = true }.decodeFromString<EngineLaunchParams>(encoded)
        assertEquals(params, decoded)
        assertTrue(decoded.compactTag().contains("+EN/ES:neutts-mini-1/lazy/mlkit"))

        // Changing live routing voices must not force a restart
        assertEquals(
            params.withoutVoiceSelection(),
            params.copy(routingEnVoiceId = "oscar", routingEsVoiceId = "diego").withoutVoiceSelection(),
        )
        // Changing detection mode or load policy DOES trigger restart detection
        assertNotEquals(
            params.withoutVoiceSelection(),
            params.copy(languageDetectionMode = LanguageDetectionMode.PURE_KOTLIN).withoutVoiceSelection(),
        )
        assertNotEquals(
            params.withoutVoiceSelection(),
            params.copy(routingLoadPolicy = RoutingLoadPolicy.EAGER).withoutVoiceSelection(),
        )

        // Verify Spanish additions across engines & mappers (NeuTTS 2.1 defaults: valeria/nora/haruka, v2.0 voices retained)
        val neuVoices = EngineVoiceCatalog.buildNeuTtsVoices(null)
        assertTrue(neuVoices.any { it.id == "valeria" && it.language == "es" })
        assertTrue(neuVoices.any { it.id == "javier" && it.language == "es" })
        assertTrue(neuVoices.any { it.id == "lucia" && it.language == "es" })
        assertTrue(neuVoices.any { it.id == "carmen" && it.language == "es" })
        assertTrue(neuVoices.any { it.id == "diego" && it.language == "es" })
        assertEquals("valeria", NeuTtsMiniEngine.resolveVoiceForLanguage("haruka", "es"))
        assertEquals("nora", NeuTtsMiniEngine.resolveVoiceForLanguage("haruka", "en"))
        assertEquals("haruka", NeuTtsMiniEngine.resolveVoiceForLanguage("haruka", "ja"))

        assertEquals("spanish", Qwen3TtsMnnEngine.mapLanguageTag("es"))
        assertEquals("spanish", Qwen3TtsMnnEngine.mapLanguageTag("es-ES"))
        assertEquals(Locale("es", "ES"), AndroidSystemTtsSource.resolveLocaleForLanguageTag("es"))
        assertEquals(
            android.speech.tts.TextToSpeech.LANG_AVAILABLE,
            SystemTtsLocaleVoiceMapper.checkLanguageAvailability(
                engineId = "chibi-tts",
                lang = "spa",
                country = null,
                multilingualRoutingEnabled = true,
            ),
        )
    }
}
