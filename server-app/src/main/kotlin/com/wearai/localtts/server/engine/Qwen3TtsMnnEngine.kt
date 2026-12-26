package com.wearai.localtts.server.engine

import com.wearai.localtts.protocol.TtsProtocolConstants
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.sqrt

/**
 * Low-level JNI bridge to `liblocaltts_qwen3_jni.so` (wrapping Alibaba MNN 3.6.2+
 * with PR #5064 Qwen3-TTS codec prefix & sampling fixes).
 */
internal object Qwen3MnnNativeBridge {
    @Volatile
    var isNativeLoaded: Boolean = false
        private set

    @Volatile
    var loadError: String? = null
        private set

    init {
        isNativeLoaded = try {
            System.loadLibrary("localtts_qwen3_jni")
            loadError = null
            true
        } catch (e: UnsatisfiedLinkError) {
            loadError = e.message ?: e::class.simpleName
            false
        }
    }

    fun interface PcmChunkCallback {
        /**
         * Called from native inference thread as 12Hz codec frame batches decode into PCM16LE.
         * Returning false instructs native C++ to abort generation immediately (barge-in).
         */
        fun onChunk(pcmBytes: ByteArray, seqNo: Int, isLast: Boolean): Boolean
    }

    external fun nativeIsMnnLinked(): Boolean

    external fun nativeInit(
        modelDir: String,
        backend: String,
        threads: Int,
        gpuCacheDir: String,
        useMmap: Boolean,
        temperature: Float,
        topK: Int,
        topP: Float,
        repetitionPenalty: Float,
    ): Long

    external fun nativeLoadSpeakerReference(handle: Long, refWavPath: String): Boolean

    external fun nativeSynthesizeStream(
        handle: Long,
        text: String,
        language: String,
        styleInstruct: String,
        maxFrames: Int,
        callback: PcmChunkCallback,
    ): Int

    external fun nativeRelease(handle: Long)
}

/**
 * Primary v1 neural TTS engine: Qwen3-TTS (12Hz 0.6B INT8 / 1.7B INT4-b128 or INT8) via Alibaba MNN.
 *
 * Key engineering safeguards:
 *  - Persists OpenCL shader cache in `gpuCacheDir` to avoid 10-15s cold-start kernel compilation.
 *  - Pre-computes and holds speaker embedding once in `loadVoiceProfile()`.
 *  - Applies official non-greedy sampling (temperature=0.9, top_k=50, top_p=1.0, rep_penalty=1.05)
 *    to prevent MNN Issue #5062 digital silence loops.
 *  - Monitors chunk RMS to detect anomalous consecutive digital-silence outputs early.
 */
class Qwen3TtsMnnEngine : TtsEngine {
    override val id: String = "qwen3-tts-mnn"

    override val capabilities: EngineCapabilities = EngineCapabilities(
        supportedLanguages = setOf(
            "auto", "japanese", "ja", "english", "en", "chinese", "zh",
            "korean", "ko", "german", "french", "russian", "portuguese", "spanish", "italian",
        ),
        nativeSampleRate = TtsProtocolConstants.DEFAULT_SAMPLE_RATE,
        supportsStyleInstruct = true,
        supportsStreaming = true,
        requiresReferenceAudio = true,
    )

    @Volatile
    private var nativeHandle: Long = 0L

    @Volatile
    private var speakerLoaded: Boolean = false

    override val isReady: Boolean
        get() = nativeHandle != 0L && speakerLoaded

    @Volatile
    var runtimeDiagnostics: String = ""
        private set

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) = withContext(Dispatchers.IO) {
        require(Qwen3MnnNativeBridge.isNativeLoaded) {
            val detail = Qwen3MnnNativeBridge.loadError?.let { " ($it)" }.orEmpty()
            "Native library liblocaltts_qwen3_jni.so is not packaged or failed to load in this build$detail."
        }
        require(Qwen3MnnNativeBridge.nativeIsMnnLinked()) {
            "JNI bridge compiled without MNN (LOCAL_TTS_ENABLE_MNN=OFF). Run server-app/scripts/build_mnn_android.ps1 (or .sh) first."
        }
        val baseDir = requireNotNull(modelDir) { "modelDir is required for Qwen3TtsMnnEngine" }
        require(baseDir.isDirectory) { "Model directory does not exist: ${baseDir.absolutePath}" }

        val quantBits = if (config.qwen3QuantBits == 8) 8 else 4
        val resolvedDir = resolveMnnModelDir(baseDir, quantBits)

        val backendName = when (config.preferredBackend) {
            EngineBackend.OPENCL -> "opencl"
            EngineBackend.QNN_HTP -> "cpu" // MNN Android build links CPU + OpenCL; fall back to CPU when QNN_HTP is selected
            EngineBackend.CPU -> "cpu"
        }
        val cacheDir = config.gpuCacheDir?.apply { mkdirs() }?.absolutePath.orEmpty()

        val handle = Qwen3MnnNativeBridge.nativeInit(
            modelDir = resolvedDir.absolutePath,
            backend = backendName,
            threads = config.cpuThreads,
            gpuCacheDir = cacheDir,
            useMmap = config.useMmap,
            temperature = config.sampling.temperature,
            topK = config.sampling.topK,
            topP = config.sampling.topP,
            repetitionPenalty = config.sampling.repetitionPenalty,
        )
        check(handle != 0L) {
            "Failed to initialize MNN Qwen3-TTS engine (${quantBits}bit, backend=$backendName) from ${resolvedDir.absolutePath}"
        }
        nativeHandle = handle
        runtimeDiagnostics = "Qwen3-TTS MNN (${quantBits}bit / $backendName / ${resolvedDir.name})"
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) = withContext(Dispatchers.IO) {
        val handle = nativeHandle
        check(handle != 0L) { "Qwen3TtsMnnEngine must be initialized before loading voice profile" }
        val refWav = requireNotNull(profile.referenceWavPath) {
            "Qwen3-TTS MNN requires a 24kHz reference WAV file (--ref_audio); zero speaker embedding is unsupported."
        }
        require(refWav.isFile) { "Reference WAV not found: ${refWav.absolutePath}" }
        val ok = Qwen3MnnNativeBridge.nativeLoadSpeakerReference(handle, refWav.absolutePath)
        check(ok) { "Failed to extract/cache speaker embedding from ${refWav.absolutePath}" }
        speakerLoaded = true
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = callbackFlow {
        val handle = nativeHandle
        check(handle != 0L && speakerLoaded) { "Qwen3TtsMnnEngine is not ready (handle=$handle, speakerLoaded=$speakerLoaded)" }

        val normalizedLang = mapLanguageTag(request.language)
        var consecutiveSilentChunks = 0
        var completedNormally = false

        withContext(Dispatchers.Default) {
            val status = Qwen3MnnNativeBridge.nativeSynthesizeStream(
                handle = handle,
                text = request.text,
                language = normalizedLang,
                styleInstruct = request.styleInstruct.orEmpty(),
                maxFrames = request.maxFrames,
                callback = { pcmBytes, seqNo, isLast ->
                    if (cancelFlag.get()) {
                        return@nativeSynthesizeStream false
                    }
                    // Guard against MNN Issue #5062 digital silence runaway
                    if (computeRmsPcm16(pcmBytes) < 1e-4) {
                        consecutiveSilentChunks++
                        if (consecutiveSilentChunks >= 12) {
                            close(IllegalStateException("Detected anomalous digital silence runaway in Qwen3-TTS output"))
                            return@nativeSynthesizeStream false
                        }
                    } else {
                        consecutiveSilentChunks = 0
                    }

                    val sendResult = trySend(
                        PcmAudioChunk(
                            seqNo = seqNo,
                            sampleRate = TtsProtocolConstants.DEFAULT_SAMPLE_RATE,
                            pcmBytes = pcmBytes,
                            isLast = isLast,
                        ),
                    )
                    sendResult.isSuccess && !cancelFlag.get()
                },
            )
            if (status != 0 && !cancelFlag.get()) {
                close(IllegalStateException("Qwen3-TTS native synthesis failed with status=$status"))
            } else {
                if (!cancelFlag.get()) {
                    completedNormally = true
                }
                close()
            }
        }
        awaitClose {
            if (!completedNormally) {
                cancelFlag.set(true)
            }
        }
    }

    override suspend fun release() = withContext(Dispatchers.IO) {
        val handle = nativeHandle
        nativeHandle = 0L
        speakerLoaded = false
        if (handle != 0L && Qwen3MnnNativeBridge.isNativeLoaded) {
            Qwen3MnnNativeBridge.nativeRelease(handle)
        }
    }

    companion object {
        private fun isValidMnnModelDir(dir: File): Boolean {
            if (!dir.isDirectory) return false
            if (!File(dir, "config.json").isFile) return false
            return dir.listFiles()?.any { it.isFile && it.name.endsWith(".mnn", ignoreCase = true) } == true
        }

        internal fun resolveMnnModelDir(baseDir: File, quantBits: Int): File {
            val normalizedBits = if (quantBits == 8) 8 else 4
            val preferredNames = if (normalizedBits == 8) listOf("int8", "q8", "8bit") else listOf("int4", "q4", "4bit")
            val otherBits = if (normalizedBits == 8) 4 else 8
            val otherNames = if (otherBits == 8) listOf("int8", "q8", "8bit") else listOf("int4", "q4", "4bit")

            preferredNames.map { File(baseDir, it) }.firstOrNull(::isValidMnnModelDir)?.let { return it }
            if (isValidMnnModelDir(baseDir)) return baseDir

            val otherAvailable = otherNames.map { File(baseDir, it) }.firstOrNull(::isValidMnnModelDir)
            if (otherAvailable != null) {
                throw IllegalArgumentException(
                    "Qwen3-TTS ${normalizedBits}bit (int${normalizedBits}/) が未配置です（利用可能: ${otherAvailable.name}/）。量子化設定を切り替えるか ${normalizedBits}bit モデルを配置してください。",
                )
            }

            if (File(baseDir, "model.safetensors").isFile) {
                throw IllegalArgumentException(
                    "MNN 変換済みモデル (.mnn / llm_config.json) が見つかりません（未変換の PyTorch safetensors のみ配置されています）。server-app/scripts/export_qwen3_tts_mnn.ps1 で変換して配置してください。",
                )
            }
            throw IllegalArgumentException(
                "MNN 変換済みモデル (.mnn + config.json) が ${baseDir.absolutePath} に見つかりません。",
            )
        }

        fun mapLanguageTag(tag: String): String = when (tag.trim().lowercase().replace('_', '-')) {
            "ja", "ja-jp", "jp", "japanese" -> "japanese"
            "en", "en-us", "en-gb", "english" -> "english"
            "es", "es-es", "es-mx", "es-419", "spanish" -> "spanish"
            "zh", "zh-cn", "zh-tw", "cn", "chinese" -> "chinese"
            "ko", "ko-kr", "kr", "korean" -> "korean"
            "fr", "fr-fr", "french" -> "french"
            "de", "de-de", "german" -> "german"
            "it", "it-it", "italian" -> "italian"
            "pt", "pt-br", "pt-pt", "portuguese" -> "portuguese"
            "ru", "ru-ru", "russian" -> "russian"
            else -> "auto"
        }

        private fun computeRmsPcm16(bytes: ByteArray): Double {
            val n = bytes.size / 2
            if (n <= 0) return 0.0
            val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            var sumSq = 0.0
            for (i in 0 until n) {
                val sample = buf.short.toDouble() / 32768.0
                sumSq += sample * sample
            }
            return sqrt(sumSq / n)
        }
    }
}
