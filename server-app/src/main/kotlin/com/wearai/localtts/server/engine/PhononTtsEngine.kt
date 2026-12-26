package com.wearai.localtts.server.engine

import android.content.Context
import com.wearai.localtts.server.voice.VoiceProfileStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt
import kotlin.math.sqrt

enum class PhononExecutionMode(val label: String) {
    QNN_NPU("Phonon QNN NPU"),
    CPU_Q8("Phonon CPU (ptts_ffi Q8)"),
}

/**
 * Low-level JNI bridge to `liblocaltts_phonon_jni.so` (wrapping `gradium-ai/xn-ptts`
 * `libptts_ffi.so` C FFI for `gradium/phonon-40m-ja` on Android arm64-v8a).
 */
internal object PhononNativeBridge {
    @Volatile
    var isNativeLoaded: Boolean = false
        private set

    init {
        isNativeLoaded = try {
            System.loadLibrary("localtts_phonon_jni")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    fun interface FloatChunkCallback {
        /**
         * Invoked from native Rust/C thread for each 80 ms (1,920 samples @ 24 kHz) frame.
         * Returning false immediately aborts generation (barge-in).
         */
        fun onAudio(samples: FloatArray): Boolean
    }

    external fun nativeIsPhononLinked(): Boolean
    external fun nativeInit(modelDir: String, lang: String, cpuThreads: Int, temperature: Float): Long
    external fun nativeLastError(handle: Long): String
    external fun nativeVoices(handle: Long): String
    external fun nativeSetLanguage(handle: Long, lang: String): Boolean
    external fun nativeSetTemperature(handle: Long, temperature: Float): Boolean
    external fun nativeSetVoice(handle: Long, voiceName: String): Boolean
    external fun nativeAddVoice(handle: Long, voiceName: String, voicePath: String): Boolean
    external fun nativeSpeak(handle: Long, text: String, voiceName: String, callback: FloatChunkCallback): Int
    external fun nativeSampleRate(handle: Long): Int
    external fun nativeRelease(handle: Long)
}

/**
 * Abstraction over Phonon native runtimes (QNN AAR or `libptts_ffi.so` CPU) so
 * [PhononTtsEngine] can be unit-tested on JVM without Android native libraries.
 */
interface PhononRuntimeBackend {
    val activeMode: PhononExecutionMode
    val sampleRate: Int
    val diagnostics: String

    fun configure(cpuThreads: Int, temperature: Float) {}
    fun load(modelDir: File, language: String, preferredBackend: EngineBackend)
    fun listVoices(): List<String> = emptyList()
    fun registerVoice(voiceId: String, voiceFile: File)
    fun speakStream(text: String, language: String, voiceId: String?, onFloatChunk: (FloatArray) -> Boolean)
    fun close()
}

/**
 * Production Phonon backend:
 *  - Under [EngineBackend.QNN_HTP], attempts to load the official Gradium QNN Android
 *    runtime (`ai.gradium.phonon.PhononTTS`) via reflection if bundled in `libs/`.
 *  - Otherwise (or under [EngineBackend.CPU]), uses `liblocaltts_phonon_jni.so` +
 *    `libptts_ffi.so` (Rust `xn-ptts`, ~74.6 MB Q8 GGUF, 24 kHz mono, 80 ms frames).
 */
class NativePhononRuntimeBackend(
    private val context: Context? = null,
) : PhononRuntimeBackend {

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var qnnInstance: Any? = null

    @Volatile
    private var _activeMode: PhononExecutionMode = PhononExecutionMode.CPU_Q8
    override val activeMode: PhononExecutionMode get() = _activeMode

    @Volatile
    private var _sampleRate: Int = PhononTtsEngine.NATIVE_SAMPLE_RATE
    override val sampleRate: Int get() = _sampleRate

    @Volatile
    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    @Volatile
    private var configuredCpuThreads: Int = 4

    @Volatile
    private var configuredTemperature: Float = 0.7f

    override fun configure(cpuThreads: Int, temperature: Float) {
        configuredCpuThreads = cpuThreads.coerceIn(1, 8)
        configuredTemperature = temperature.coerceIn(0f, 2f)
        val handle = nativeHandle
        if (handle != 0L && PhononNativeBridge.isNativeLoaded) {
            PhononNativeBridge.nativeSetTemperature(handle, configuredTemperature)
        }
    }

    override fun load(modelDir: File, language: String, preferredBackend: EngineBackend) {
        close()

        // 1. Try official Gradium QNN Android AAR if requested and present on classpath
        val appCtx = context?.applicationContext
        if (preferredBackend == EngineBackend.QNN_HTP && appCtx != null) {
            val qnnLoaded = runCatching {
                val clazz = Class.forName("ai.gradium.phonon.PhononTTS")
                val companionField = clazz.getField("Companion").get(null)
                val loadMethod = companionField.javaClass.getMethod(
                    "load",
                    Context::class.java,
                    File::class.java,
                    String::class.java,
                )
                val instance = loadMethod.invoke(companionField, appCtx, modelDir, language)
                val sr = runCatching {
                    clazz.getMethod("getSampleRate").invoke(instance) as Int
                }.getOrDefault(PhononTtsEngine.NATIVE_SAMPLE_RATE)
                Pair(instance, sr)
            }
            if (qnnLoaded.isSuccess && qnnLoaded.getOrNull()?.first != null) {
                val (inst, sr) = qnnLoaded.getOrThrow()
                qnnInstance = inst
                _sampleRate = sr
                _activeMode = PhononExecutionMode.QNN_NPU
                _diagnostics = "Phonon=QNN_NPU (ai.gradium.phonon) | ${sr}Hz | dir=${modelDir.name}"
                return
            }
        }

        // 2. Fall back to official C/Rust FFI CPU runtime (`libptts_ffi.so`)
        require(PhononNativeBridge.isNativeLoaded) {
            "Native library liblocaltts_phonon_jni.so is not packaged. Run server-app/scripts/build_phonon_android.sh."
        }
        require(PhononNativeBridge.nativeIsPhononLinked()) {
            "JNI bridge built without Phonon (LOCAL_TTS_ENABLE_PHONON=OFF). Run server-app/scripts/build_phonon_android.sh."
        }
        val handle = PhononNativeBridge.nativeInit(
            modelDir = modelDir.absolutePath,
            lang = language,
            cpuThreads = configuredCpuThreads,
            temperature = configuredTemperature,
        )
        if (handle == 0L) {
            val nativeErr = runCatching { PhononNativeBridge.nativeLastError(0L) }.getOrDefault("")
            val suffix = if (nativeErr.isNotBlank()) ": $nativeErr" else ""
            throw IllegalStateException("Failed to initialize Phonon ptts_ffi from ${modelDir.absolutePath}$suffix")
        }
        nativeHandle = handle
        _sampleRate = PhononNativeBridge.nativeSampleRate(handle).takeIf { it > 0 }
            ?: PhononTtsEngine.NATIVE_SAMPLE_RATE
        _activeMode = PhononExecutionMode.CPU_Q8
        val voices = runCatching { PhononNativeBridge.nativeVoices(handle) }.getOrDefault("")
        val voiceInfo = if (voices.isNotBlank()) " | voices=$voices" else ""
        val fallbackNote = if (preferredBackend == EngineBackend.QNN_HTP) " (fallback from QNN AAR)" else ""
        _diagnostics = "Phonon=CPU_Q8(ptts_ffi,t=$configuredCpuThreads)$fallbackNote | ${_sampleRate}Hz$voiceInfo | dir=${modelDir.name}"
    }

    override fun listVoices(): List<String> {
        val handle = nativeHandle
        if (handle == 0L || !PhononNativeBridge.isNativeLoaded) return emptyList()
        return runCatching { PhononNativeBridge.nativeVoices(handle) }
            .getOrDefault("")
            .split(',')
            .map { it.trim() }
            .filter { it.isNotBlank() }
    }

    override fun registerVoice(voiceId: String, voiceFile: File) {
        val handle = nativeHandle
        if (handle != 0L && voiceFile.isFile) {
            PhononNativeBridge.nativeAddVoice(handle, voiceId, voiceFile.absolutePath)
        }
    }

    override fun speakStream(
        text: String,
        language: String,
        voiceId: String?,
        onFloatChunk: (FloatArray) -> Boolean,
    ) {
        val qnn = qnnInstance
        if (qnn != null) {
            val speakMethod = qnn.javaClass.methods.firstOrNull {
                it.name == "speak" && it.parameterCount == 2
            } ?: throw IllegalStateException("ai.gradium.phonon.PhononTTS.speak(String, Function1) not found")
            val cb: (FloatArray) -> Boolean = { pcm -> onFloatChunk(pcm) }
            speakMethod.invoke(qnn, text, cb)
            return
        }

        val handle = nativeHandle
        check(handle != 0L) { "PhononRuntimeBackend is not loaded" }
        PhononNativeBridge.nativeSetLanguage(handle, language)
        val rc = PhononNativeBridge.nativeSpeak(
            handle = handle,
            text = text,
            voiceName = voiceId.orEmpty(),
            callback = { samples -> onFloatChunk(samples) },
        )
        if (rc != 0) {
            val nativeErr = runCatching { PhononNativeBridge.nativeLastError(handle) }.getOrDefault("")
            val suffix = if (nativeErr.isNotBlank()) ": $nativeErr" else ""
            throw IllegalStateException("ptts_speak failed with status=$rc$suffix")
        }
    }

    override fun close() {
        val qnn = qnnInstance
        qnnInstance = null
        if (qnn != null) {
            runCatching { qnn.javaClass.getMethod("close").invoke(qnn) }
        }
        val handle = nativeHandle
        nativeHandle = 0L
        if (handle != 0L && PhononNativeBridge.isNativeLoaded) {
            PhononNativeBridge.nativeRelease(handle)
        }
        _diagnostics = "Closed"
    }
}

/**
 * On-device Japanese TTS engine for Gradium Phonon (`hf://gradium/phonon-40m-ja`).
 *
 * Key characteristics:
 *  - ~40M parameters (74.6 MB Q8 GGUF) + Kyutai Mimi codec at 24 kHz mono.
 *  - Native frame-by-frame streaming (80 ms / 1,920 samples per step) enabling sub-20 ms TTFB.
 *  - Supports instant barge-in cancellation by returning `false` from the native audio callback.
 *  - Note: `gradium/phonon-40m-ja` weights are licensed under CC BY-NC 4.0 (non-commercial).
 */
class PhononTtsEngine(
    private val backend: PhononRuntimeBackend = NativePhononRuntimeBackend(),
) : TtsEngine {

    override val id: String = ENGINE_ID

    @Volatile
    private var initialized: Boolean = false

    @Volatile
    private var activeVoiceName: String? = null

    @Volatile
    private var loadedModelDir: File? = null

    @Volatile
    private var runtimeConfig: EngineRuntimeConfig = EngineRuntimeConfig()

    val activeExecutionMode: PhononExecutionMode
        get() = backend.activeMode

    val runtimeDiagnostics: String
        get() = "${backend.diagnostics} | voice=${activeVoiceName ?: "default"} | lang=${runtimeConfig.phononLanguage} | temp=${"%.2f".format(runtimeConfig.phononTemperature)} | speed=${"%.2fx".format(runtimeConfig.phononSpeed)}"

    fun availableVoices(): List<String> = backend.listVoices()

    fun setActiveVoice(voiceId: String?, voiceFile: File? = null) {
        val normalized = normalizeVoiceId(voiceId)
        if (normalized == null) {
            activeVoiceName = if ("default" in backend.listVoices()) "default" else null
            return
        }
        if (voiceFile != null && voiceFile.isFile && voiceFile.extension.equals("safetensors", ignoreCase = true)) {
            backend.registerVoice(normalized, voiceFile)
            activeVoiceName = normalized
            return
        }
        ensureVoiceRegistered(normalized)
        activeVoiceName = normalized
    }

    override val capabilities: EngineCapabilities
        get() = EngineCapabilities(
            supportedLanguages = setOf("auto", "ja", "japanese", "en", "fr", "de", "es"),
            nativeSampleRate = backend.sampleRate,
            supportsStyleInstruct = false,
            supportsStreaming = true,
            requiresReferenceAudio = false,
        )

    override val isReady: Boolean
        get() = initialized

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) = withContext(Dispatchers.IO) {
        val dir = requireNotNull(modelDir) {
            "modelDir is required for $ENGINE_ID. Push gradium/phonon-40m-ja files to models/$ENGINE_ID/."
        }
        require(dir.isDirectory) { "Phonon model directory does not exist: ${dir.absolutePath}" }
        validateModelDir(dir)

        runtimeConfig = config
        loadedModelDir = dir
        backend.configure(
            cpuThreads = config.cpuThreads,
            temperature = config.phononTemperature,
        )
        backend.load(
            modelDir = dir,
            language = config.phononLanguage.ifBlank { "ja" },
            preferredBackend = config.preferredBackend,
        )
        initialized = true
        if (config.defaultVoiceId.isNotBlank()) {
            setActiveVoice(config.defaultVoiceId)
        }
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) = withContext(Dispatchers.IO) {
        check(initialized) { "$ENGINE_ID must be initialized before loading a voice profile" }
        val voiceFile = profile.referenceWavPath
            ?.takeIf { it.isFile && it.extension.equals("safetensors", ignoreCase = true) }
        if (voiceFile != null) {
            backend.registerVoice(profile.id, voiceFile)
            activeVoiceName = profile.id
        } else {
            val normalized = normalizeVoiceId(profile.id)
            if (normalized != null) {
                if (ensureVoiceRegistered(normalized) || normalized in backend.listVoices()) {
                    activeVoiceName = normalized
                } else {
                    activeVoiceName = null
                }
            } else {
                activeVoiceName = null
            }
        }
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = callbackFlow {
        check(initialized) { "$ENGINE_ID is not initialized" }
        if (cancelFlag.get()) {
            close()
            return@callbackFlow
        }

        val lang = if (request.language.isBlank() || request.language == "auto") {
            runtimeConfig.phononLanguage.ifBlank { "ja" }
        } else {
            mapLanguageCode(request.language)
        }
        val textToSpeak = if (runtimeConfig.enableJapaneseNormalization && lang == "ja") {
            JapaneseTextNormalizer.normalize(request.text)
        } else {
            request.text
        }
        val sr = backend.sampleRate
        var seqNo = 0
        var anyNonSilent = false
        var completedNormally = false
        val requestedVoice = normalizeVoiceId(request.voiceId)
        val effectiveVoice = when {
            requestedVoice != null -> {
                ensureVoiceRegistered(requestedVoice)
                requestedVoice
            }
            else -> activeVoiceName
        }

        withContext(Dispatchers.Default) {
            try {
                backend.speakStream(
                    text = textToSpeak,
                    language = lang,
                    voiceId = effectiveVoice,
                ) { floatFrame ->
                    if (cancelFlag.get()) return@speakStream false
                    if (floatFrame.isEmpty()) return@speakStream true
                    if (!anyNonSilent && computeRms(floatFrame) >= DIGITAL_SILENCE_RMS_THRESHOLD) {
                        anyNonSilent = true
                    }
                    val pcmBytes = floatToPcm16Le(floatFrame)
                    val sent = trySend(
                        PcmAudioChunk(
                            seqNo = seqNo++,
                            sampleRate = sr,
                            pcmBytes = pcmBytes,
                            isLast = false,
                        ),
                    )
                    sent.isSuccess && !cancelFlag.get()
                }
                if (!cancelFlag.get()) {
                    if (seqNo > 0) {
                        check(anyNonSilent) {
                            "Phonon TTS produced near-zero digital silence (mode=${backend.activeMode})"
                        }
                    }
                    trySend(
                        PcmAudioChunk(
                            seqNo = seqNo,
                            sampleRate = sr,
                            pcmBytes = ByteArray(0),
                            isLast = true,
                        ),
                    )
                    completedNormally = true
                }
                close()
            } catch (t: Throwable) {
                if (cancelFlag.get()) close() else close(t)
            }
        }

        awaitClose {
            if (!completedNormally) {
                cancelFlag.set(true)
            }
        }
    }

    override suspend fun release() = withContext(Dispatchers.IO) {
        initialized = false
        activeVoiceName = null
        loadedModelDir = null
        backend.close()
    }

    private fun normalizeVoiceId(raw: String?): String? {
        val trimmed = raw?.trim().orEmpty()
        if (trimmed.isEmpty() || trimmed.equals(VoiceProfileStore.DEFAULT_MOCK_VOICE_ID, ignoreCase = true)) {
            return null
        }
        return trimmed
    }

    private fun ensureVoiceRegistered(voiceId: String): Boolean {
        if (voiceId in backend.listVoices()) return true
        val dir = loadedModelDir ?: return false
        val candidates = listOf(
            File(dir, "voices/$voiceId.safetensors"),
            File(dir, "embeddings/$voiceId.safetensors"),
            File(dir, "$voiceId.safetensors"),
        )
        val found = candidates.firstOrNull { it.isFile } ?: return false
        backend.registerVoice(voiceId, found)
        return true
    }

    companion object {
        const val ENGINE_ID = "phonon-40m-ja"
        const val NATIVE_SAMPLE_RATE = 24_000
        private const val DIGITAL_SILENCE_RMS_THRESHOLD = 1e-4

        fun validateModelDir(dir: File) {
            val hasWeights = dir.listFiles()?.any { f ->
                f.isFile && (f.extension.equals("gguf", ignoreCase = true) || f.extension.equals("safetensors", ignoreCase = true))
            } == true
            require(hasWeights) {
                "No .gguf or .safetensors weights found in ${dir.absolutePath}. Download gradium/phonon-40m-ja (model.q8.gguf + tokenizer + config)."
            }
        }

        internal fun mapLanguageCode(tag: String): String = when (tag.lowercase()) {
            "en", "en-us", "english" -> "en"
            else -> "ja"
        }

        private fun floatToPcm16Le(samples: FloatArray): ByteArray {
            val out = ByteArray(samples.size * 2)
            val bb = ByteBuffer.wrap(out).order(ByteOrder.LITTLE_ENDIAN)
            for (s in samples) {
                val clamped = s.coerceIn(-1.0f, 1.0f)
                bb.putShort((clamped * 32767.0f).roundToInt().toShort())
            }
            return out
        }

        private fun computeRms(samples: FloatArray): Double {
            if (samples.isEmpty()) return 0.0
            var sumSq = 0.0
            for (s in samples) sumSq += s.toDouble() * s.toDouble()
            return sqrt(sumSq / samples.size)
        }
    }
}
