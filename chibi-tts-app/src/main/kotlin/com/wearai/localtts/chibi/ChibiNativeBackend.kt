package com.wearai.localtts.chibi

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.ByteArrayOutputStream

/**
 * JNI bridge to `libchibi_native_jni.so` (Rust `chibi-tts` + `chibi-yomi` compiled natively
 * for `aarch64-linux-android` — zero V8 sandbox, zero JS, zero Base64 IPC).
 */
object ChibiNativeBridge {

    @Volatile
    private var loaded: Boolean = false

    @Volatile
    private var loadError: String? = null

    private fun ensureLibraryLoaded(): Boolean {
        if (loaded) return true
        if (loadError != null) return false
        return synchronized(this) {
            if (loaded) return@synchronized true
            if (loadError != null) return@synchronized false
            try {
                System.loadLibrary("chibi_native_jni")
                loaded = true
                true
            } catch (t: Throwable) {
                loadError = t.message ?: t::class.simpleName
                false
            }
        }
    }

    fun isAvailable(): Boolean = ensureLibraryLoaded()

    fun unavailableReason(): String? {
        ensureLibraryLoaded()
        return loadError
    }

    @JvmStatic
    external fun nativeCreate(ttsPath: String, yomiPath: String, wordsPath: String): Long

    @JvmStatic
    external fun nativeGetMetaJson(handle: Long): String

    @JvmStatic
    external fun nativeReadLayer1Json(handle: Long, text: String): String

    @JvmStatic
    external fun nativeSynthesizePcm16(
        handle: Long,
        ids: IntArray,
        stress: IntArray,
        voiceIndex: Int,
        speed: Float,
    ): ByteArray

    @JvmStatic
    external fun nativeDestroy(handle: Long)
}

@Serializable
private data class NativeMetaJson(
    val voices: List<String> = emptyList(),
    val sampleRate: Int = 24_000,
    val maxTokens: Int = 512,
    val pitchValues: Int = 4,
    val symbols: List<String> = emptyList(),
    val modelBytesMb: Double = 0.0,
)

@Serializable
private data class NativeLayer1Json(
    val symbols: List<String> = emptyList(),
    val pitch: List<Int> = emptyList(),
    val tokens: String = "",
    val error: String? = null,
)

/**
 * Ultra-low-RAM native ARM64 backend executing `chibi-tts` and `chibi-yomi` directly inside
 * the TTS service process via Rust JNI (~10 MB GGUF + ~5 MB workspace, 0 MB V8 sandbox).
 */
class NativeChibiBackend : ChibiRuntimeBackend {

    private val json = Json { ignoreUnknownKeys = true }
    private val mutex = Mutex()

    @Volatile
    private var handle: Long = 0L

    @Volatile
    private var sampleRate: Int = 24_000

    @Volatile
    private var maxTokens: Int = 512

    @Volatile
    private var pitchValues: Int = 4

    @Volatile
    private var converter: ChibiFrontend.Layer1Converter? = null

    @Volatile
    private var _voices: List<String> = ChibiConfig.BUILTIN_VOICES
    override val availableVoices: List<String> get() = _voices

    @Volatile
    private var _diagnostics: String = "待機中 (Native解放済み)"
    override val diagnostics: String get() = _diagnostics

    override val isLoaded: Boolean get() = handle != 0L

    override suspend fun initialize(models: ChibiResolvedModels) = withContext(Dispatchers.IO) {
        mutex.withLock {
            closeInternal()
            if (!ChibiNativeBridge.isAvailable()) {
                throw IllegalStateException(
                    "ARM64 ネイティブライブラリ (libchibi_native_jni.so) が利用できません: ${ChibiNativeBridge.unavailableReason()}",
                )
            }
            val yomiFile = requireNotNull(models.yomiFile) { "chibi-yomi モデルが見つかりません" }
            val wordsPath = models.wordsFile?.takeIf { it.isFile && it.canRead() }?.absolutePath.orEmpty()
            val h = ChibiNativeBridge.nativeCreate(
                models.ttsFile.absolutePath,
                yomiFile.absolutePath,
                wordsPath,
            )
            if (h == 0L) {
                throw IllegalStateException("ネイティブ Chibi モデルの初期化に失敗しました")
            }
            handle = h
            try {
                val meta = json.decodeFromString<NativeMetaJson>(ChibiNativeBridge.nativeGetMetaJson(h))
                _voices = meta.voices.ifEmpty { ChibiConfig.BUILTIN_VOICES }
                sampleRate = meta.sampleRate.takeIf { it > 0 } ?: 24_000
                maxTokens = meta.maxTokens.takeIf { it > 16 } ?: 512
                pitchValues = meta.pitchValues.takeIf { it > 0 } ?: 4
                converter = ChibiFrontend.Layer1Converter(meta.symbols)
                _diagnostics = "稼働中 (Native ARM64/NEON) | ${models.ttsFile.name} | GGUF=${"%.1f".format(meta.modelBytesMb)}MB | V8=0MB"
            } catch (t: Throwable) {
                closeInternal()
                _diagnostics = "初期化エラー (Native): ${t::class.simpleName}: ${t.message}"
                throw t
            }
        }
    }

    override suspend fun splitSentences(text: String): List<String> =
        ChibiFrontend.sentences(ChibiFrontend.finished(text))

    override suspend fun synthesizeSentence(
        sentence: String,
        voiceId: String,
        speed: Float,
    ): ChibiAudioSegment = withContext(Dispatchers.IO) {
        mutex.withLock {
            val h = handle
            val conv = converter
            if (h == 0L || conv == null) {
                throw IllegalStateException("Native Chibi runtime is not loaded")
            }
            val voiceIdx = _voices.indexOfFirst { it.equals(voiceId, ignoreCase = true) }.let { if (it >= 0) it else 0 }
            val clampedSpeed = speed.coerceIn(0.4f, 2.0f)

            val t0 = System.nanoTime()
            val utterances = resolveUtterances(h, conv, sentence)
            val t1 = System.nanoTime()
            if (utterances.isEmpty()) {
                return@withLock ChibiAudioSegment(
                    sampleRate = sampleRate,
                    pcm16Le = ByteArray(0),
                    readerMs = (t1 - t0) / 1_000_000.0,
                    ttsMs = 0.0,
                )
            }

            val pcmOut = ByteArrayOutputStream()
            for (u in utterances) {
                val chunk = ChibiNativeBridge.nativeSynthesizePcm16(h, u.ids, u.stress, voiceIdx, clampedSpeed)
                if (chunk.isNotEmpty()) {
                    pcmOut.write(chunk)
                }
            }
            val t2 = System.nanoTime()
            ChibiAudioSegment(
                sampleRate = sampleRate,
                pcm16Le = pcmOut.toByteArray(),
                readerMs = (t1 - t0) / 1_000_000.0,
                ttsMs = (t2 - t1) / 1_000_000.0,
            )
        }
    }

    private fun resolveUtterances(
        h: Long,
        conv: ChibiFrontend.Layer1Converter,
        sentence: String,
    ): List<ChibiFrontend.ModelInput> {
        val normalized = ChibiFrontend.normalizeNfkc(sentence)
        if (normalized.isEmpty()) return emptyList()
        val raw = ChibiNativeBridge.nativeReadLayer1Json(h, normalized)
        val layer = json.decodeFromString<NativeLayer1Json>(raw)
        val modelInput = if (layer.symbols.isNotEmpty()) {
            conv.fromLayer1(layer.symbols, layer.pitch, pitchValues)
        } else {
            null
        }
        if (modelInput != null && modelInput.ids.size <= maxTokens - 12) {
            return listOf(modelInput)
        }
        val pieces = ChibiFrontend.shorter(sentence)
        if (pieces.isEmpty()) return listOfNotNull(modelInput)
        return pieces.flatMap { part -> resolveUtterances(h, conv, part) }
    }

    override suspend fun close() = withContext(Dispatchers.IO) {
        mutex.withLock {
            closeInternal()
        }
    }

    private fun closeInternal() {
        val h = handle
        handle = 0L
        converter = null
        if (h != 0L) {
            runCatching { ChibiNativeBridge.nativeDestroy(h) }
        }
        _diagnostics = "待機中 (Native解放済み)"
    }
}
