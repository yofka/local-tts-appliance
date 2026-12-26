package com.wearai.localtts.server.engine

import android.content.Context
import androidx.javascriptengine.IsolateStartupParameters
import androidx.javascriptengine.JavaScriptIsolate
import androidx.javascriptengine.JavaScriptSandbox
import com.google.common.util.concurrent.ListenableFuture
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.Base64
import java.util.Locale
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

@Serializable
enum class ChibiReaderMode(
    val id: String,
    val label: String,
    val tag: String,
) {
    CHIBI_YOMI("chibi-yomi", "chibi-yomi (6.8MB・軽量)", "yomi"),
    MECARI("mecari", "Google Mecari (25MB・辞書/高速)", "mecari"),
}

data class ChibiResolvedModelFiles(
    val ttsModelFile: File,
    val yomiModelFile: File?,
    val yomiWordsFile: File?,
    val mecariModelFile: File?,
    val ttsPrecisionLabel: String,
    val yomiPrecisionLabel: String?,
)

data class ChibiInitResult(
    val voices: List<String>,
    val sampleRate: Int,
    val relaxedSimd: Boolean,
    val ttsMemoryMb: Double,
    val readerMemoryMb: Double,
    val wordsCount: Int = 0,
)

data class ChibiSentenceAudio(
    val sampleRate: Int,
    val pcmBytes: ByteArray,
    val reading: String = "",
    val phonemes: String = "",
    val readerMs: Double = 0.0,
    val ttsMs: Double = 0.0,
)

/**
 * Abstraction over the JS/Wasm runtime driving `chibi-tts` + `chibi-yomi` / `google/mecari`
 * so [ChibiTtsEngine] can be unit-tested on JVM without Android's [JavaScriptSandbox].
 */
interface ChibiRuntimeBackend {
    val diagnostics: String

    suspend fun initialize(
        modelFiles: ChibiResolvedModelFiles,
        readerMode: ChibiReaderMode,
    ): ChibiInitResult

    suspend fun splitSentences(text: String): List<String>

    suspend fun synthesizeSentence(
        sentence: String,
        voiceId: String,
        speed: Float,
    ): ChibiSentenceAudio

    suspend fun close()
}

@Serializable
private data class JsTtsInitResponse(
    val voices: List<String> = emptyList(),
    val sampleRate: Int = ChibiTtsEngine.NATIVE_SAMPLE_RATE,
    val maxTokens: Int = 512,
    val pitchValues: Int = 4,
    val wasmMemoryMb: Double = 0.0,
)

@Serializable
private data class JsReaderInitResponse(
    val readerMode: String = "",
    val wordsCount: Int = 0,
    val wasmMemoryMb: Double = 0.0,
)

@Serializable
private data class JsSynthesizeResponse(
    val sampleRate: Int = ChibiTtsEngine.NATIVE_SAMPLE_RATE,
    val numSamples: Int = 0,
    val pcmBase64: String = "",
    val reading: String = "",
    val phonemes: String = "",
    val readerMs: Double = 0.0,
    val ttsMs: Double = 0.0,
)

/**
 * Production Android backend running official `chibi-runtime` (`chibi-tts` + `chibi-yomi`)
 * and `chibi-runtime-mecari` (`google/mecari`) Wasm modules inside Jetpack's out-of-process
 * V8 sandbox (`androidx.javascriptengine.JavaScriptSandbox`).
 */
class AndroidJsEngineChibiBackend(
    private val context: Context,
) : ChibiRuntimeBackend {

    private val json = Json { ignoreUnknownKeys = true }
    private val evalMutex = Mutex()

    @Volatile
    private var sandbox: JavaScriptSandbox? = null

    @Volatile
    private var isolate: JavaScriptIsolate? = null

    @Volatile
    private var _diagnostics: String = "Uninitialized"
    override val diagnostics: String get() = _diagnostics

    override suspend fun initialize(
        modelFiles: ChibiResolvedModelFiles,
        readerMode: ChibiReaderMode,
    ): ChibiInitResult = withContext(Dispatchers.IO) {
        evalMutex.withLock {
            closeInternal()
            if (!JavaScriptSandbox.isSupported()) {
                throw IllegalStateException(
                    "Android JavaScriptSandbox (WebView V8) がこの端末で利用できません。Android System WebView を最新に更新してください。",
                )
            }
            val sb = JavaScriptSandbox.createConnectedInstanceAsync(context).awaitSuspend()
            sandbox = sb
            try {
                if (!sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_PROVIDE_CONSUME_ARRAY_BUFFER)) {
                    throw IllegalStateException(
                        "Android System WebView が JS_FEATURE_PROVIDE_CONSUME_ARRAY_BUFFER (Wasm バイナリ転送) に対応していません。",
                    )
                }
                if (!sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_PROMISE_RETURN)) {
                    throw IllegalStateException(
                        "Android System WebView が JS_FEATURE_PROMISE_RETURN に対応していません。",
                    )
                }

                val startupParams = IsolateStartupParameters().apply {
                    if (sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_ISOLATE_MAX_HEAP_SIZE)) {
                        // Mecari expands ~182 MB in Wasm linear memory; give generous headroom.
                        val heapLimitBytes = if (readerMode == ChibiReaderMode.MECARI) {
                            512L * 1024L * 1024L
                        } else {
                            256L * 1024L * 1024L
                        }
                        setMaxHeapSizeBytes(heapLimitBytes)
                    }
                    if (sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_EVALUATE_WITHOUT_TRANSACTION_LIMIT)) {
                        setMaxEvaluationReturnSizeBytes(32 * 1024 * 1024)
                    }
                }

                val iso = sb.createIsolate(startupParams)
                isolate = iso

                // 1. Load bridge polyfills + shared frontend + chibi-tts glue
                iso.evaluateJavaScriptAsync(readAssetText("chibi/chibi_bridge.js")).awaitSuspend()
                iso.evaluateJavaScriptAsync(readAssetText("chibi/frontend.js")).awaitSuspend()
                iso.evaluateJavaScriptAsync(readAssetText("chibi/chibi_tts.js")).awaitSuspend()

                val relaxedSimd = iso.evaluateJavaScriptAsync("__chibiDetectRelaxedSimd()").awaitSuspend() == "true"
                val simdLabel = if (relaxedSimd) "relaxed-simd" else "simd"

                // 2. Initialize chibi-tts Wasm + GGUF
                val ttsWasmAsset = if (relaxedSimd) "chibi/chibi_tts_relaxed.wasm" else "chibi/chibi_tts_simd.wasm"
                provideRequiredData(iso, "tts_wasm", readAssetBytes(ttsWasmAsset))
                provideRequiredData(iso, "tts_model", modelFiles.ttsModelFile.readBytes())
                val ttsInitJson = iso.evaluateJavaScriptAsync(
                    "__chibiInitTts('tts_wasm', 'tts_model')",
                ).awaitSuspend()
                val ttsInit = json.decodeFromString<JsTtsInitResponse>(ttsInitJson)

                // 3. Initialize chosen Japanese reader (chibi-yomi OR Google Mecari)
                val readerInit = when (readerMode) {
                    ChibiReaderMode.CHIBI_YOMI -> {
                        val yomiFile = requireNotNull(modelFiles.yomiModelFile) {
                            "chibi-yomi のモデルファイル (.gguf) が見つかりません。"
                        }
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/chibi_yomi.js")).awaitSuspend()
                        val yomiWasmAsset = if (relaxedSimd) {
                            "chibi/chibi_yomi_relaxed.wasm"
                        } else {
                            "chibi/chibi_yomi_simd.wasm"
                        }
                        provideRequiredData(iso, "yomi_wasm", readAssetBytes(yomiWasmAsset))
                        provideRequiredData(iso, "yomi_model", yomiFile.readBytes())
                        val wordsKey = if (modelFiles.yomiWordsFile != null && modelFiles.yomiWordsFile.isFile) {
                            provideRequiredData(iso, "yomi_words", modelFiles.yomiWordsFile.readBytes())
                            "'yomi_words'"
                        } else {
                            "''"
                        }
                        val readerJson = iso.evaluateJavaScriptAsync(
                            "__chibiInitYomi('yomi_wasm', 'yomi_model', $wordsKey)",
                        ).awaitSuspend()
                        json.decodeFromString<JsReaderInitResponse>(readerJson)
                    }

                    ChibiReaderMode.MECARI -> {
                        val mecariFile = requireNotNull(modelFiles.mecariModelFile) {
                            "Google Mecari のモデルファイル (mecari_prons_pitch.bin.xz) が見つかりません。"
                        }
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/layer1.js")).awaitSuspend()
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/mecari_wasm_wrapper.js")).awaitSuspend()
                        provideRequiredData(iso, "mecari_wasm", readAssetBytes("chibi/mecari_wasm_wrapper.wasm"))

                        // Stream compressed .bin.xz into V8 in 4 MiB chunks so peak memory stays low
                        val chunkKeys = provideFileInChunks(iso, "mecari_model", mecariFile, CHUNK_BYTES)
                        val chunkKeysArg = json.encodeToString(chunkKeys)
                        val readerJson = iso.evaluateJavaScriptAsync(
                            "__chibiInitMecari('mecari_wasm', ${json.encodeToString(chunkKeysArg)})",
                        ).awaitSuspend()
                        json.decodeFromString<JsReaderInitResponse>(readerJson)
                    }
                }

                val result = ChibiInitResult(
                    voices = ttsInit.voices.ifEmpty { listOf("yamato", "mio") },
                    sampleRate = ttsInit.sampleRate.takeIf { it > 0 } ?: ChibiTtsEngine.NATIVE_SAMPLE_RATE,
                    relaxedSimd = relaxedSimd,
                    ttsMemoryMb = ttsInit.wasmMemoryMb,
                    readerMemoryMb = readerInit.wasmMemoryMb,
                    wordsCount = readerInit.wordsCount,
                )
                _diagnostics = buildString {
                    append("Chibi-TTS (Wasm/V8 ").append(simdLabel).append(")")
                    append(" | tts=").append(modelFiles.ttsModelFile.name)
                    append(" (").append(modelFiles.ttsPrecisionLabel).append(", ").append(result.ttsMemoryMb).append("MB)")
                    append(" | reader=").append(readerMode.id)
                    if (readerMode == ChibiReaderMode.CHIBI_YOMI) {
                        append(" (").append(modelFiles.yomiPrecisionLabel ?: "?").append(", ")
                        append(result.readerMemoryMb).append("MB, dict=").append(result.wordsCount).append(")")
                    } else {
                        append(" (mecari_prons_pitch, ").append(result.readerMemoryMb).append("MB)")
                    }
                    append(" | voices=").append(result.voices.joinToString(","))
                }
                result
            } catch (t: Throwable) {
                closeInternal()
                throw t
            }
        }
    }

    override suspend fun splitSentences(text: String): List<String> = withContext(Dispatchers.IO) {
        evalMutex.withLock {
            val iso = isolate ?: throw IllegalStateException("ChibiTTS isolate is not initialized")
            val raw = iso.evaluateJavaScriptAsync(
                "__chibiSplitSentences(${json.encodeToString(text)})",
            ).awaitSuspend()
            json.decodeFromString<List<String>>(raw)
        }
    }

    override suspend fun synthesizeSentence(
        sentence: String,
        voiceId: String,
        speed: Float,
    ): ChibiSentenceAudio = withContext(Dispatchers.IO) {
        evalMutex.withLock {
            val iso = isolate ?: throw IllegalStateException("ChibiTTS isolate is not initialized")
            val speedLiteral = String.format(Locale.US, "%.4f", speed.coerceIn(0.4f, 2.0f))
            val raw = iso.evaluateJavaScriptAsync(
                "__chibiSynthesizeSentence(${json.encodeToString(sentence)}, ${json.encodeToString(voiceId)}, $speedLiteral)",
            ).awaitSuspend()
            val resp = json.decodeFromString<JsSynthesizeResponse>(raw)
            val pcmBytes = if (resp.pcmBase64.isNotEmpty()) {
                Base64.getDecoder().decode(resp.pcmBase64)
            } else {
                ByteArray(0)
            }
            ChibiSentenceAudio(
                sampleRate = resp.sampleRate.takeIf { it > 0 } ?: ChibiTtsEngine.NATIVE_SAMPLE_RATE,
                pcmBytes = pcmBytes,
                reading = resp.reading,
                phonemes = resp.phonemes,
                readerMs = resp.readerMs,
                ttsMs = resp.ttsMs,
            )
        }
    }

    override suspend fun close() = withContext(Dispatchers.IO) {
        evalMutex.withLock {
            closeInternal()
        }
    }

    private fun closeInternal() {
        val iso = isolate
        isolate = null
        if (iso != null) {
            runCatching { iso.close() }
        }
        val sb = sandbox
        sandbox = null
        if (sb != null) {
            runCatching { sb.close() }
        }
    }

    private fun provideRequiredData(isolate: JavaScriptIsolate, name: String, data: ByteArray) {
        try {
            isolate.provideNamedData(name, data)
        } catch (t: Throwable) {
            throw IllegalStateException(
                "JavaScriptIsolate.provideNamedData('$name', ${data.size} B) が失敗しました: ${t.message}",
                t,
            )
        }
    }

    private fun provideFileInChunks(
        isolate: JavaScriptIsolate,
        prefix: String,
        file: File,
        chunkSize: Int,
    ): List<String> {
        val keys = mutableListOf<String>()
        val buf = ByteArray(chunkSize)
        var idx = 0
        file.inputStream().buffered().use { input ->
            while (true) {
                var filled = 0
                while (filled < chunkSize) {
                    val n = input.read(buf, filled, chunkSize - filled)
                    if (n <= 0) break
                    filled += n
                }
                if (filled <= 0) break
                val key = "${prefix}_$idx"
                val slice = if (filled == chunkSize) buf.copyOf() else buf.copyOf(filled)
                provideRequiredData(isolate, key, slice)
                keys += key
                idx += 1
            }
        }
        return keys
    }

    private fun readAssetText(path: String): String =
        context.assets.open(path).bufferedReader(Charsets.UTF_8).use { it.readText() }

    private fun readAssetBytes(path: String): ByteArray =
        context.assets.open(path).use { it.readBytes() }

    companion object {
        private const val CHUNK_BYTES = 4 * 1024 * 1024
        private val DIRECT_EXECUTOR = Executor { command -> command.run() }

        private suspend fun <T> ListenableFuture<T>.awaitSuspend(): T =
            suspendCancellableCoroutine { cont ->
                addListener(
                    {
                        try {
                            cont.resume(get())
                        } catch (e: ExecutionException) {
                            cont.resumeWithException(e.cause ?: e)
                        } catch (t: Throwable) {
                            cont.resumeWithException(t)
                        }
                    },
                    DIRECT_EXECUTOR,
                )
                cont.invokeOnCancellation { cancel(true) }
            }
    }
}

/**
 * On-device ultra-lightweight Japanese TTS engine (`simulacra-inc/chibi-tts`, 4.5M params, 24 kHz)
 * with switchable Japanese reading & pitch-accent frontend:
 *  - [ChibiReaderMode.CHIBI_YOMI]: `simulacra-inc/chibi-yomi` (~6.8 MB int4)
 *  - [ChibiReaderMode.MECARI]: Google `google/mecari` (`mecari_prons_pitch.bin.xz`, ~24 MB)
 *
 * Executed via Android's out-of-process V8 WebAssembly sandbox (`androidx.javascriptengine`).
 */
class ChibiTtsEngine(
    private val backend: ChibiRuntimeBackend,
) : TtsEngine {

    override val id: String = ENGINE_ID

    override val capabilities: EngineCapabilities = EngineCapabilities(
        supportedLanguages = setOf("auto", "ja"),
        nativeSampleRate = NATIVE_SAMPLE_RATE,
        supportsStyleInstruct = false,
        supportsStreaming = true,
        requiresReferenceAudio = false,
    )

    @Volatile
    private var _isReady: Boolean = false
    override val isReady: Boolean get() = _isReady

    @Volatile
    private var activeVoiceId: String = DEFAULT_VOICE_ID

    @Volatile
    private var availableVoices: List<String> = listOf("yamato", "mio")

    @Volatile
    private var activeReaderMode: ChibiReaderMode = ChibiReaderMode.CHIBI_YOMI

    @Volatile
    private var speechSpeed: Float = 1.0f

    @Volatile
    private var enableJapaneseNormalization: Boolean = true

    @Volatile
    private var baseDiagnostics: String = "Uninitialized"

    @Volatile
    private var lastUtteranceDiagnostics: String = ""

    val runtimeDiagnostics: String
        get() = if (lastUtteranceDiagnostics.isBlank()) {
            baseDiagnostics
        } else {
            "$baseDiagnostics | $lastUtteranceDiagnostics"
        }

    fun availableVoiceIds(): List<String> = availableVoices

    fun setActiveVoice(voiceId: String) {
        val trimmed = voiceId.trim()
        if (trimmed.isNotEmpty()) {
            activeVoiceId = trimmed
        }
    }

    override suspend fun initialize(modelDir: File?, config: EngineRuntimeConfig) {
        if (modelDir == null || !modelDir.isDirectory) {
            throw IllegalStateException(
                "modelDir is required for $ENGINE_ID. モデル管理画面から chibi-tts モデルをダウンロードしてください。",
            )
        }
        val readerMode = config.chibiReaderMode
        val resolved = resolveModelFiles(
            modelDir = modelDir,
            readerMode = readerMode,
            preferInt8 = config.chibiUseInt8,
        )
        val initResult = backend.initialize(resolved, readerMode)
        availableVoices = initResult.voices.ifEmpty { listOf("yamato", "mio") }
        activeReaderMode = readerMode
        speechSpeed = config.chibiSpeed.coerceIn(0.5f, 1.8f)
        enableJapaneseNormalization = config.enableJapaneseNormalization
        activeVoiceId = config.defaultVoiceId
            .takeIf { it.isNotBlank() && it in availableVoices }
            ?: availableVoices.firstOrNull()
            ?: DEFAULT_VOICE_ID
        baseDiagnostics = backend.diagnostics
        lastUtteranceDiagnostics = ""
        _isReady = true
    }

    override suspend fun loadVoiceProfile(profile: VoiceProfile) {
        if (profile.id.isNotBlank()) {
            setActiveVoice(profile.id)
        }
    }

    override fun synthesizeStream(
        request: EngineSynthesisRequest,
        cancelFlag: AtomicBoolean,
    ): Flow<PcmAudioChunk> = flow {
        check(isReady) { "ChibiTtsEngine is not initialized" }
        val rawText = request.text.trim()
        if (rawText.isEmpty() || cancelFlag.get()) return@flow

        val inputText = if (enableJapaneseNormalization) {
            JapaneseTextNormalizer.normalize(rawText)
        } else {
            rawText
        }
        val chosenVoice = resolveVoiceId(request.voiceId)
        val sentenceList = backend.splitSentences(inputText).ifEmpty { listOf(inputText) }

        var seqNo = 0
        var totalReaderMs = 0.0
        var totalTtsMs = 0.0
        var totalSamples = 0
        val readings = mutableListOf<String>()

        val effectiveSpeed = (request.speechRate ?: speechSpeed).coerceIn(0.5f, 1.8f)

        sentenceList.forEachIndexed { sentenceIdx, sentence ->
            if (cancelFlag.get()) return@flow
            val result = backend.synthesizeSentence(
                sentence = sentence,
                voiceId = chosenVoice,
                speed = effectiveSpeed,
            )
            totalReaderMs += result.readerMs
            totalTtsMs += result.ttsMs
            totalSamples += result.pcmBytes.size / 2
            if (result.reading.isNotBlank()) {
                readings += result.reading
            }
            if (result.pcmBytes.isEmpty()) return@forEachIndexed

            val isFinalSentence = sentenceIdx == sentenceList.lastIndex
            val frameChunkBytes = (result.sampleRate / 10) * 2 // 100 ms PCM16LE slices
            var offset = 0
            while (offset < result.pcmBytes.size) {
                if (cancelFlag.get()) return@flow
                val end = (offset + frameChunkBytes).coerceAtMost(result.pcmBytes.size)
                val slice = result.pcmBytes.copyOfRange(offset, end)
                val isLast = isFinalSentence && end >= result.pcmBytes.size
                emit(
                    PcmAudioChunk(
                        seqNo = seqNo++,
                        sampleRate = result.sampleRate,
                        pcmBytes = slice,
                        isLast = isLast,
                    ),
                )
                offset = end
            }
        }

        if (seqNo > 0) {
            val audioSec = totalSamples.toDouble() / NATIVE_SAMPLE_RATE.toDouble()
            val totalMs = totalReaderMs + totalTtsMs
            val rtf = if (audioSec > 0.0) (totalMs / 1000.0) / audioSec else 0.0
            val readingPreview = readings.joinToString(" ").take(60)
            lastUtteranceDiagnostics = buildString {
                append("last(").append(activeReaderMode.tag).append("/").append(chosenVoice).append("): ")
                append("reader=").append(String.format(Locale.US, "%.1f", totalReaderMs)).append("ms, ")
                append("tts=").append(String.format(Locale.US, "%.1f", totalTtsMs)).append("ms, ")
                append("RTF=").append(String.format(Locale.US, "%.3f", rtf))
                if (readingPreview.isNotBlank()) {
                    append(" | 読み: ").append(readingPreview)
                }
            }
        }
    }.flowOn(Dispatchers.IO)

    override suspend fun release() {
        _isReady = false
        backend.close()
    }

    private fun resolveVoiceId(requestedVoiceId: String): String {
        val req = requestedVoiceId.trim()
        if (req.isNotEmpty() && req != "default" && req in availableVoices) {
            return req
        }
        if (activeVoiceId in availableVoices) {
            return activeVoiceId
        }
        return availableVoices.firstOrNull() ?: DEFAULT_VOICE_ID
    }

    companion object {
        const val ENGINE_ID = "chibi-tts"
        const val NATIVE_SAMPLE_RATE = 24_000
        const val DEFAULT_VOICE_ID = "yamato"

        fun resolveModelFiles(
            modelDir: File,
            readerMode: ChibiReaderMode,
            preferInt8: Boolean,
        ): ChibiResolvedModelFiles {
            val allFiles = modelDir.walkTopDown()
                .filter { it.isFile && !it.name.endsWith(".part") }
                .toList()

            val ttsFile = pickGguf(
                files = allFiles.filter { f ->
                    val n = f.name.lowercase(Locale.ROOT)
                    n.endsWith(".gguf") && !n.contains("yomi")
                },
                preferInt8 = preferInt8,
            ) ?: throw IllegalStateException(
                "chibi-tts のモデルファイル (chibi-tts-int4.gguf 等) が ${modelDir.absolutePath} に見つかりません。モデル管理画面からダウンロードしてください。",
            )

            val yomiFile = pickGguf(
                files = allFiles.filter { f ->
                    val n = f.name.lowercase(Locale.ROOT)
                    n.endsWith(".gguf") && n.contains("yomi")
                },
                preferInt8 = preferInt8,
            )
            val wordsFile = allFiles.firstOrNull { it.name.equals("words.tsv", ignoreCase = true) }
            val mecariFile = allFiles
                .filter { it.name.lowercase(Locale.ROOT).endsWith(".bin.xz") }
                .sortedBy { if (it.name.lowercase(Locale.ROOT).contains("prons_pitch")) 0 else 1 }
                .firstOrNull()

            when (readerMode) {
                ChibiReaderMode.CHIBI_YOMI -> {
                    if (yomiFile == null) {
                        throw IllegalStateException(
                            "chibi-yomi モデル (chibi-yomi-int4.gguf 等) が ${modelDir.absolutePath} に見つかりません。モデル管理画面からダウンロードするか、リーダーを Google Mecari に切り替えてください。",
                        )
                    }
                }
                ChibiReaderMode.MECARI -> {
                    if (mecariFile == null) {
                        throw IllegalStateException(
                            "Google Mecari モデル (mecari_prons_pitch.bin.xz) が ${modelDir.absolutePath} に見つかりません。モデル管理画面からダウンロードするか、リーダーを chibi-yomi に切り替えてください。",
                        )
                    }
                }
            }

            return ChibiResolvedModelFiles(
                ttsModelFile = ttsFile,
                yomiModelFile = yomiFile,
                yomiWordsFile = wordsFile,
                mecariModelFile = mecariFile,
                ttsPrecisionLabel = detectPrecisionLabel(ttsFile.name),
                yomiPrecisionLabel = yomiFile?.let { detectPrecisionLabel(it.name) },
            )
        }

        private fun pickGguf(files: List<File>, preferInt8: Boolean): File? {
            if (files.isEmpty()) return null
            val preferredTag = if (preferInt8) "int8" else "int4"
            val fallbackTag = if (preferInt8) "int4" else "int8"
            return files.firstOrNull { it.name.lowercase(Locale.ROOT).contains(preferredTag) }
                ?: files.firstOrNull { it.name.lowercase(Locale.ROOT).contains(fallbackTag) }
                ?: files.first()
        }

        private fun detectPrecisionLabel(fileName: String): String {
            val lower = fileName.lowercase(Locale.ROOT)
            return when {
                lower.contains("int8") || lower.contains("q8") -> "int8"
                lower.contains("int4") || lower.contains("q4") -> "int4"
                else -> "gguf"
            }
        }
    }
}
