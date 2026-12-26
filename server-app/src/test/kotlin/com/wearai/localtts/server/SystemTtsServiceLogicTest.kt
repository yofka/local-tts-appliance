package com.wearai.localtts.server

import android.content.ComponentCallbacks2
import android.speech.tts.TextToSpeech
import com.wearai.localtts.server.engine.AndroidSystemTtsSource
import com.wearai.localtts.server.engine.ChibiReaderMode
import com.wearai.localtts.server.engine.ChibiTtsEngine
import com.wearai.localtts.server.engine.EngineCapabilities
import com.wearai.localtts.server.engine.EngineLaunchParams
import com.wearai.localtts.server.engine.EngineRegistry
import com.wearai.localtts.server.engine.EngineRuntimeConfig
import com.wearai.localtts.server.engine.EngineSynthesisRequest
import com.wearai.localtts.server.engine.GoogleTtsSeedVcEngine
import com.wearai.localtts.server.engine.IrodoriCpuNativeEngine
import com.wearai.localtts.server.engine.IrodoriTtsOnnxEngine
import com.wearai.localtts.server.engine.PcmAudioChunk
import com.wearai.localtts.server.engine.PhononTtsEngine
import com.wearai.localtts.server.engine.TtsEngine
import com.wearai.localtts.server.engine.VoiceProfile
import com.wearai.localtts.server.systemtts.AutoDetectEngineSelector
import com.wearai.localtts.server.systemtts.LocalTtsSystemService
import com.wearai.localtts.server.systemtts.ResolvedSystemTtsConfig
import com.wearai.localtts.server.systemtts.SharedTtsEngineHost
import com.wearai.localtts.server.systemtts.SystemTtsLocaleVoiceMapper
import com.wearai.localtts.server.systemtts.SystemTtsModelMissingException
import com.wearai.localtts.server.systemtts.SystemTtsRuntimeStatus
import com.wearai.localtts.server.voice.EngineVoiceCatalog
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.test.advanceTimeBy
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.File
import java.nio.file.Files
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

class SystemTtsServiceLogicTest {

    @Test
    fun externalTtsSelectorExcludesSelfAndPrefersGoogleTts() {
        val selfPkg = "com.wearai.localtts.server"
        assertEquals(
            AndroidSystemTtsSource.GOOGLE_TTS_PACKAGE,
            AndroidSystemTtsSource.selectExternalEnginePackage(
                installedPackages = listOf(selfPkg, "com.samsung.SMT", AndroidSystemTtsSource.GOOGLE_TTS_PACKAGE),
                selfPackage = selfPkg,
            ),
        )
        assertEquals(
            "com.samsung.SMT",
            AndroidSystemTtsSource.selectExternalEnginePackage(
                installedPackages = listOf(selfPkg, "com.samsung.SMT"),
                selfPackage = selfPkg,
            ),
        )
        assertNull(
            AndroidSystemTtsSource.selectExternalEnginePackage(
                installedPackages = listOf(selfPkg),
                selfPackage = selfPkg,
            ),
        )
    }

    @Test
    fun autoDetectFollowsDocumentedPriorityAndNeverSilentlyFallsBackOnExplicitConfig() {
        val root = Files.createTempDirectory("localtts_autodetect_test").toFile()
        try {
            // 1. Nothing on disk + no external TTS -> null (never auto-selects mock-pcm)
            assertNull(
                AutoDetectEngineSelector.resolveEffectiveConfig(
                    explicitParams = null,
                    modelsRootDirs = listOf(root),
                    hasNativePhonon = false,
                    hasNativeIrodoriCpu = false,
                    hasExternalTtsEngine = false,
                ),
            )

            // 2. External TTS only -> google-tts-vc (rank 5)
            val rank5 = AutoDetectEngineSelector.resolveEffectiveConfig(
                explicitParams = null,
                modelsRootDirs = listOf(root),
                hasNativePhonon = false,
                hasNativeIrodoriCpu = false,
                hasExternalTtsEngine = true,
            )
            assertNotNull(rank5)
            assertEquals(GoogleTtsSeedVcEngine.ENGINE_ID, rank5!!.launchParams.engineId)
            assertTrue(rank5.isAutoDetected)

            // 3. Add irodori-cpu-native GGUF -> rank 4 wins over rank 5
            val cpuDir = File(root, IrodoriCpuNativeEngine.ENGINE_ID).apply { mkdirs() }
            File(cpuDir, "irodori-v5.gguf").writeBytes(byteArrayOf(1, 2, 3))
            val rank4 = AutoDetectEngineSelector.resolveEffectiveConfig(
                explicitParams = null,
                modelsRootDirs = listOf(root),
                hasNativePhonon = false,
                hasNativeIrodoriCpu = true,
                hasExternalTtsEngine = true,
            )
            assertEquals(IrodoriCpuNativeEngine.ENGINE_ID, rank4!!.launchParams.engineId)

            // 4. Add phonon-40m-ja -> rank 3 wins over rank 4
            val phononDir = File(root, PhononTtsEngine.ENGINE_ID).apply { mkdirs() }
            File(phononDir, "model.q8.gguf").writeBytes(byteArrayOf(1, 2, 3))
            val rank3 = AutoDetectEngineSelector.resolveEffectiveConfig(
                explicitParams = null,
                modelsRootDirs = listOf(root),
                hasNativePhonon = true,
                hasNativeIrodoriCpu = true,
                hasExternalTtsEngine = true,
            )
            assertEquals(PhononTtsEngine.ENGINE_ID, rank3!!.launchParams.engineId)

            // 5. Add chibi-tts (Mecari only) -> rank 2 wins and selects MECARI reader mode
            val chibiDir = File(root, ChibiTtsEngine.ENGINE_ID).apply { mkdirs() }
            File(chibiDir, "chibi-tts-int4.gguf").writeBytes(byteArrayOf(1, 2, 3))
            File(chibiDir, "mecari_prons_pitch.bin.xz").writeBytes(byteArrayOf(1, 2, 3))
            val rank2 = AutoDetectEngineSelector.resolveEffectiveConfig(
                explicitParams = null,
                modelsRootDirs = listOf(root),
                hasNativePhonon = true,
                hasNativeIrodoriCpu = true,
                hasExternalTtsEngine = true,
            )
            assertEquals(ChibiTtsEngine.ENGINE_ID, rank2!!.launchParams.engineId)
            assertEquals(ChibiReaderMode.MECARI, rank2.launchParams.chibiReaderMode)

            // 6. Add irodori-tts-onnx (3+ onnx files) -> rank 1 wins
            val irodoriDir = File(root, IrodoriTtsOnnxEngine.ENGINE_ID).apply { mkdirs() }
            File(irodoriDir, "text_encoder_int8.onnx").writeBytes(byteArrayOf(1))
            File(irodoriDir, "dit_step_int8.onnx").writeBytes(byteArrayOf(1))
            File(irodoriDir, "fast_decoder_24k.onnx").writeBytes(byteArrayOf(1))
            val rank1 = AutoDetectEngineSelector.resolveEffectiveConfig(
                explicitParams = null,
                modelsRootDirs = listOf(root),
                hasNativePhonon = true,
                hasNativeIrodoriCpu = true,
                hasExternalTtsEngine = true,
            )
            assertEquals(IrodoriTtsOnnxEngine.ENGINE_ID, rank1!!.launchParams.engineId)

            // 7. Explicit config is strictly honored even if its model directory is empty
            val explicit = EngineLaunchParams(engineId = "qwen3-tts-mnn")
            val resolvedExplicit = AutoDetectEngineSelector.resolveEffectiveConfig(
                explicitParams = explicit,
                modelsRootDirs = listOf(root),
                hasNativePhonon = true,
                hasNativeIrodoriCpu = true,
                hasExternalTtsEngine = true,
            )
            assertNotNull(resolvedExplicit)
            assertEquals("qwen3-tts-mnn", resolvedExplicit!!.launchParams.engineId)
            assertFalse(resolvedExplicit.isAutoDetected)
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun localeVoiceMapperHandlesIso3CodesAndVoiceRoundTrip() {
        assertEquals("ja", SystemTtsLocaleVoiceMapper.normalizeLanguageToIso2("jpn"))
        assertEquals("en", SystemTtsLocaleVoiceMapper.normalizeLanguageToIso2("ENG"))
        assertEquals("zh", SystemTtsLocaleVoiceMapper.normalizeLanguageToIso2("zho"))
        assertEquals("ko", SystemTtsLocaleVoiceMapper.normalizeLanguageToIso2("kor"))

        assertEquals(
            TextToSpeech.LANG_COUNTRY_AVAILABLE,
            SystemTtsLocaleVoiceMapper.checkLanguageAvailability(IrodoriTtsOnnxEngine.ENGINE_ID, "jpn", "JPN"),
        )
        assertEquals(
            TextToSpeech.LANG_NOT_SUPPORTED,
            SystemTtsLocaleVoiceMapper.checkLanguageAvailability(IrodoriTtsOnnxEngine.ENGINE_ID, "eng", "USA"),
        )
        assertEquals(
            TextToSpeech.LANG_COUNTRY_AVAILABLE,
            SystemTtsLocaleVoiceMapper.checkLanguageAvailability(GoogleTtsSeedVcEngine.ENGINE_ID, "eng", "USA"),
        )

        val encoded = SystemTtsLocaleVoiceMapper.encodeAndroidVoiceName(ChibiTtsEngine.ENGINE_ID, "mio")
        assertEquals(ChibiTtsEngine.ENGINE_ID to "mio", SystemTtsLocaleVoiceMapper.decodeAndroidVoiceName(encoded))

        val descriptors = SystemTtsLocaleVoiceMapper.buildVoiceDescriptors(
            engineId = ChibiTtsEngine.ENGINE_ID,
            voiceOptions = EngineVoiceCatalog.CHIBI_VOICES,
        )
        assertEquals(2, descriptors.size)
        val defaultVoice = SystemTtsLocaleVoiceMapper.resolveDefaultVoiceName(
            engineId = ChibiTtsEngine.ENGINE_ID,
            selectedVoiceId = "mio",
            descriptors = descriptors,
            requestedLang = "jpn",
        )
        assertEquals(encoded, defaultVoice)

        assertTrue(SystemTtsLocaleVoiceMapper.sampleTextForLanguage("jpn").contains("ローカルTTS"))
        assertTrue(SystemTtsLocaleVoiceMapper.sampleTextForLanguage("eng").contains("Local TTS"))
    }

    @Test
    fun serviceHelpersNormalizeRateSplitLongTextAndResample() {
        assertNull(LocalTtsSystemService.normalizeAndroidRateOrPitch(100))
        assertNull(LocalTtsSystemService.normalizeAndroidRateOrPitch(101))
        assertEquals(1.5f, LocalTtsSystemService.normalizeAndroidRateOrPitch(150)!!, 0.001f)
        assertEquals(0.5f, LocalTtsSystemService.normalizeAndroidRateOrPitch(30)!!, 0.001f)
        assertEquals(2.0f, LocalTtsSystemService.normalizeAndroidRateOrPitch(400)!!, 0.001f)

        val shortText = "こんにちは、テストです。"
        assertEquals(listOf(shortText), LocalTtsSystemService.splitTextForSystemTts(shortText))

        val longText = "第一文のテストです。これは少し長めの文章を読み上げる際に、ニューラル音声合成のフレーム上限を超えないように適切な区切りで分割するためのテスト文章です。第三文も続きます。"
        val split = LocalTtsSystemService.splitTextForSystemTts(longText)
        assertTrue("Expected multi-segment split, got ${split.size}", split.size >= 2)
        assertTrue(split.all { it.isNotBlank() })

        // Resampling 24kHz -> 48kHz doubles sample count
        val src = ByteArray(200) // 100 samples
        val resampled = LocalTtsSystemService.resamplePcm16LeLinear(src, 24_000, 48_000)
        assertEquals(400, resampled.size)
    }

    @Test
    @Suppress("DEPRECATION")
    fun trimMemoryPolicyIgnoresUiHiddenAndReleasesOnRealPressure() {
        assertFalse(SharedTtsEngineHost.shouldReleaseOnTrimMemory(ComponentCallbacks2.TRIM_MEMORY_UI_HIDDEN))
        assertFalse(SharedTtsEngineHost.shouldReleaseOnTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE))
        assertFalse(SharedTtsEngineHost.shouldReleaseOnTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW))
        assertTrue(SharedTtsEngineHost.shouldReleaseOnTrimMemory(ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL))
        assertTrue(SharedTtsEngineHost.shouldReleaseOnTrimMemory(ComponentCallbacks2.TRIM_MEMORY_MODERATE))
        assertTrue(SharedTtsEngineHost.shouldReleaseOnTrimMemory(ComponentCallbacks2.TRIM_MEMORY_COMPLETE))
    }

    @OptIn(ExperimentalCoroutinesApi::class)
    @Test
    fun sharedHostReusesServerEngineAndLazyLoadsWithIdleUnloadAndSerialization() = runTest {
        val tempDir = Files.createTempDirectory("localtts_host_test").toFile()
        try {
            val initCount = AtomicInteger(0)
            val releaseCount = AtomicInteger(0)
            val activeConcurrent = AtomicInteger(0)
            val maxConcurrent = AtomicInteger(0)
            var lastSpeed: Float? = null

            class FakeEngine(override val id: String) : TtsEngine {
                override val capabilities = EngineCapabilities(setOf("ja", "en"), 24_000)
                private var ready = false
                override val isReady: Boolean get() = ready

                override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) {
                    initCount.incrementAndGet()
                    ready = true
                }

                override suspend fun loadVoiceProfile(profile: VoiceProfile) = Unit

                override fun synthesizeStream(
                    request: EngineSynthesisRequest,
                    cancelFlag: AtomicBoolean,
                ): Flow<PcmAudioChunk> = flow {
                    val cur = activeConcurrent.incrementAndGet()
                    maxConcurrent.updateAndGet { prev -> maxOf(prev, cur) }
                    try {
                        lastSpeed = request.speechRate
                        delay(30L)
                        if (!cancelFlag.get()) {
                            emit(PcmAudioChunk(0, 24_000, ByteArray(160) { 1 }, isLast = true))
                        }
                    } finally {
                        activeConcurrent.decrementAndGet()
                    }
                }

                override suspend fun release() {
                    ready = false
                    releaseCount.incrementAndGet()
                }
            }

            val params = EngineLaunchParams(engineId = "fake-engine")
            var idleTimeoutMs = 0L
            val registry = EngineRegistry(mapOf("fake-engine" to { FakeEngine("fake-engine") }))
            val host = SharedTtsEngineHost(
                engineRegistry = registry,
                modelDirResolver = { tempDir },
                gpuCacheDirProvider = { tempDir },
                voiceStoreProvider = { VoiceProfileStore(tempDir) },
                configResolver = { ResolvedSystemTtsConfig(params, isAutoDetected = false) },
                hasExplicitConfigProvider = { true },
                idleTimeoutProvider = { idleTimeoutMs },
                scope = backgroundScope,
            )

            // 1. Lazy-load on demand + concurrent requests serialized cleanly
            val job1 = async {
                host.synthesize(
                    EngineSynthesisRequest("u1", 0, "テスト1", "ja", speechRate = 1.25f),
                    AtomicBoolean(false),
                ).toList()
            }
            val job2 = async {
                host.synthesize(
                    EngineSynthesisRequest("u2", 0, "テスト2", "ja", speechRate = 1.5f),
                    AtomicBoolean(false),
                ).toList()
            }
            val res1 = job1.await()
            val res2 = job2.await()
            assertEquals(1, res1.size)
            assertEquals(1, res2.size)
            assertEquals(1, initCount.get())
            assertEquals(1, maxConcurrent.get())
            assertNotNull(lastSpeed)
            assertEquals(SystemTtsRuntimeStatus.READY_ONDEMAND, host.state.value.status)

            // 2. Attaching a matching server engine releases duplicate on-demand engine and shares server engine
            val serverEngine = FakeEngine("fake-engine").apply { initialize(tempDir, EngineRuntimeConfig()) }
            host.attachServerEngine(serverEngine, params)
            runCurrent()
            assertEquals(1, releaseCount.get())
            assertEquals(SystemTtsRuntimeStatus.READY_SHARED, host.state.value.status)

            val sharedRes = host.synthesize(
                EngineSynthesisRequest("u3", 0, "共有テスト", "ja"),
                AtomicBoolean(false),
            ).toList()
            assertEquals(1, sharedRes.size)
            assertEquals(2, initCount.get()) // 1 on-demand + 1 serverEngine; no 3rd init

            // 3. Manual / trim release does NOT release the server-owned engine
            host.releaseOnDemandEngine("test")
            assertTrue(serverEngine.isReady)
            assertEquals(1, releaseCount.get())

            // 4. Detach server engine, enable short idle unload, synthesize -> auto-unloads after timeout
            host.detachServerEngine(serverEngine)
            runCurrent()
            idleTimeoutMs = 120L
            host.synthesize(
                EngineSynthesisRequest("u4", 0, "アイドル解放テスト", "ja"),
                AtomicBoolean(false),
            ).toList()
            assertEquals(3, initCount.get())
            advanceTimeBy(250L)
            runCurrent()
            assertEquals(2, releaseCount.get())
            assertFalse(host.state.value.hasOnDemandLoadedEngine)
        } finally {
            tempDir.deleteRecursively()
        }
    }

    @Test
    fun sharedHostThrowsModelMissingWithoutSilentFallback() = runTest {
        val tempDir = Files.createTempDirectory("localtts_missing_test").toFile()
        try {
            val failingEngine = object : TtsEngine {
                override val id = "irodori-tts-onnx"
                override val capabilities = EngineCapabilities(setOf("ja"), 24_000)
                override val isReady = false
                override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) {
                    throw IllegalStateException("modelDir is required for irodori-tts-onnx")
                }
                override suspend fun loadVoiceProfile(profile: VoiceProfile) = Unit
                override fun synthesizeStream(request: EngineSynthesisRequest, cancelFlag: AtomicBoolean): Flow<PcmAudioChunk> =
                    flow {}
                override suspend fun release() = Unit
            }
            val host = SharedTtsEngineHost(
                engineRegistry = EngineRegistry(mapOf("irodori-tts-onnx" to { failingEngine })),
                modelDirResolver = { null },
                gpuCacheDirProvider = { tempDir },
                voiceStoreProvider = { VoiceProfileStore(tempDir) },
                configResolver = {
                    ResolvedSystemTtsConfig(
                        EngineLaunchParams(engineId = "irodori-tts-onnx"),
                        isAutoDetected = false,
                    )
                },
                hasExplicitConfigProvider = { true },
                idleTimeoutProvider = { 0L },
            )
            try {
                host.synthesize(
                    EngineSynthesisRequest("u-err", 0, "失敗テスト", "ja"),
                    AtomicBoolean(false),
                ).toList()
                fail("Expected SystemTtsModelMissingException")
            } catch (_: SystemTtsModelMissingException) {
                assertEquals(SystemTtsRuntimeStatus.ERROR, host.state.value.status)
                assertTrue(host.state.value.lastErrorMessage.contains("モデル未配置"))
            } finally {
                host.close()
            }
        } finally {
            tempDir.deleteRecursively()
        }
    }
}
