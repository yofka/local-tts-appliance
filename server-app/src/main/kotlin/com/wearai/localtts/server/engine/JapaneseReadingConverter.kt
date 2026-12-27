package com.wearai.localtts.server.engine

import android.content.Context
import androidx.javascriptengine.IsolateStartupParameters
import androidx.javascriptengine.JavaScriptIsolate
import androidx.javascriptengine.JavaScriptSandbox
import com.google.common.util.concurrent.ListenableFuture
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import java.io.File
import java.util.concurrent.ExecutionException
import java.util.concurrent.Executor
import kotlin.coroutines.resume
import kotlin.coroutines.resumeWithException

/**
 * Optional Japanese kanji-to-kana reading preprocessor for autoregressive multilingual
 * engines such as `qwen3-tts-mnn` (0.6B Base lacks a Japanese morphological dictionary and
 * frequently misreads difficult kanji unless assisted by Mecari / chibi-yomi).
 */
@Serializable
enum class Qwen3JaReadingMode(
    val id: String,
    val label: String,
    val tag: String,
) {
    OFF("off", "OFF (原文そのまま)", "raw"),
    AUTO("auto", "自動 (Mecari優先→yomi)", "jaAuto"),
    MECARI("mecari", "Google Mecari 辞書 (高精度)", "jaMecari"),
    CHIBI_YOMI("chibi-yomi", "chibi-yomi (6.8MB・軽量)", "jaYomi"),
}

@Serializable
data class MecariReadingToken(
    val surface: String = "",
    val kana: String = "",
    val pause: Boolean = false,
)

data class JapaneseReadingConversionResult(
    val text: String,
    val readerMs: Double = 0.0,
    val converted: Boolean = false,
)

/**
 * Abstraction over a Japanese kanji-to-kana reading frontend (Google Mecari or chibi-yomi)
 * so [Qwen3TtsMnnEngine] can be unit-tested on JVM without Android's [JavaScriptSandbox].
 */
interface JapaneseKanaReadingConverter {
    val isReady: Boolean
    val activeModeLabel: String

    suspend fun initialize(
        chibiModelDir: File,
        mode: Qwen3JaReadingMode,
    ): Boolean

    suspend fun convertToKana(text: String): JapaneseReadingConversionResult

    /**
     * Converts Japanese text into an accented katakana reading string preserving pitch-accent
     * downsteps (`'`) and phrase boundaries (`/`, `_`) as well as sentence punctuation, suitable
     * for engines trained on Japanese pitch-accent phonetic tokens (such as Pokka 1.0 `<ja:...>`).
     */
    suspend fun convertToAccentedReading(text: String): JapaneseReadingConversionResult =
        convertToKana(text)

    suspend fun close()
}

/**
 * Pure-Kotlin formatting & gating utilities for Japanese kanji-to-kana preprocessing.
 */
object JapaneseKanaReadingFormatter {

    private val clauseSplitRegex = Regex("""([^、。！？!?,\n]+)([、。！？!?,\n]*)""")

    fun isKanjiChar(ch: Char): Boolean {
        val code = ch.code
        return (code in 0x4E00..0x9FFF) ||
            (code in 0x3400..0x4DBF) ||
            (code in 0xF900..0xFAFF) ||
            ch == '々' || ch == 'ヶ' || ch == 'ヵ' || ch == '〇'
    }

    fun isKanaChar(ch: Char): Boolean {
        val code = ch.code
        return (code in 0x3040..0x309F) || (code in 0x30A0..0x30FF)
    }

    fun containsKanji(text: String): Boolean = text.any(::isKanjiChar)

    fun containsJapaneseKana(text: String): Boolean = text.any(::isKanaChar)

    fun containsJapaneseScript(text: String): Boolean = text.any { isKanjiChar(it) || isKanaChar(it) }

    /**
     * Normalizes an accented reading string from Google Mecari or chibi-yomi for Pokka `<ja:...>`
     * token mapping: keeps katakana, pitch downstep `'`, phrase boundaries `/` and `_`, converts
     * any remaining hiragana to katakana, and collapses whitespace.
     */
    fun formatAccentedReadingForPokka(rawReading: String): String {
        if (rawReading.isBlank()) return ""
        val sb = StringBuilder(rawReading.length)
        for (ch in rawReading.trim()) {
            val code = ch.code
            when {
                code in 0x3041..0x3096 -> sb.append((code + 0x60).toChar())
                ch == '↓' -> sb.append('\'')
                ch.isWhitespace() -> Unit
                else -> sb.append(ch)
            }
        }
        return sb.toString()
    }

    /**
     * Returns true when Japanese kanji-to-kana reading conversion should run for the request:
     *  - Explicit `japanese` (or `ja`): always apply when text contains kanji.
     *  - `auto`: apply only when text contains both kanji and hiragana/katakana (avoids mangling pure Chinese).
     *  - Non-Japanese languages (`english`, `spanish`, `chinese`, etc.): never apply.
     */
    fun shouldApplyJapaneseReading(normalizedLang: String, text: String): Boolean {
        if (!containsKanji(text)) return false
        return when (normalizedLang.trim().lowercase()) {
            "japanese", "ja", "ja-jp", "jp" -> true
            "auto" -> containsJapaneseKana(text)
            else -> false
        }
    }

    /**
     * Converts katakana characters (`ァ`..`ヶ`) to hiragana (`ぁ`..`ゖ`) while preserving
     * prolonged sound mark `ー`, punctuation, and non-kana characters.
     */
    fun katakanaToHiragana(input: String): String {
        val sb = StringBuilder(input.length)
        for (ch in input) {
            val code = ch.code
            if (code in 0x30A1..0x30F6) {
                sb.append((code - 0x60).toChar())
            } else {
                sb.append(ch)
            }
        }
        return sb.toString()
    }

    /**
     * Builds natural Japanese text from Mecari per-token analysis:
     *  - Tokens containing Kanji are replaced with Mecari's hiragana reading (`'` stripped).
     *  - Non-kanji tokens (hiragana particles `は`/`へ`/`を`, katakana loanwords, punctuation
     *    `、` `。` `！` `？`, ASCII) are preserved verbatim so phrasing & prosody stay natural.
     */
    fun formatMecariTokens(tokens: List<MecariReadingToken>): String {
        if (tokens.isEmpty()) return ""
        val sb = StringBuilder()
        for (tok in tokens) {
            val surface = tok.surface
            if (surface.isEmpty()) continue
            if (containsKanji(surface)) {
                val cleaned = tok.kana
                    .replace("'", "")
                    .replace("/", "")
                    .replace("_", "")
                    .trim()
                if (cleaned.isNotEmpty()) {
                    sb.append(katakanaToHiragana(cleaned))
                } else {
                    sb.append(surface)
                }
            } else {
                sb.append(surface)
            }
        }
        return sb.toString()
    }

    /**
     * Formats `chibi-yomi` reading output (katakana with `'` accent marks and `/` boundaries)
     * into smooth hiragana without accent markers.
     */
    fun formatYomiReading(rawReading: String): String {
        if (rawReading.isBlank()) return ""
        val cleaned = rawReading
            .replace("'", "")
            .replace("/", "")
            .replace("_", "、")
            .trim()
        return katakanaToHiragana(cleaned)
    }

    /**
     * Splits text into `(body, trailingPunctuation)` pairs so `chibi-yomi` (which drops
     * punctuation inside `read_layer1`) preserves original Japanese commas & periods.
     */
    fun splitClausesPreservingPunctuation(text: String): List<Pair<String, String>> {
        val matches = clauseSplitRegex.findAll(text).toList()
        if (matches.isEmpty()) return listOf(text to "")
        return matches.map { it.groupValues[1] to it.groupValues[2] }
    }

    /**
     * Resolves which concrete reader mode & model files are available under `models/chibi-tts/`.
     */
    fun resolveReaderChoice(
        chibiModelDir: File,
        requestedMode: Qwen3JaReadingMode,
    ): Pair<ChibiReaderMode, ChibiResolvedModelFiles>? {
        if (requestedMode == Qwen3JaReadingMode.OFF || !chibiModelDir.isDirectory) return null

        val allFiles = chibiModelDir.walkTopDown()
            .filter { it.isFile && !it.name.endsWith(".part") }
            .toList()
        val mecariFile = allFiles
            .filter { it.name.lowercase().endsWith(".bin.xz") }
            .sortedBy { if (it.name.lowercase().contains("prons_pitch")) 0 else 1 }
            .firstOrNull()
        val yomiCandidates = allFiles.filter { f ->
            val n = f.name.lowercase()
            n.endsWith(".gguf") && n.contains("yomi")
        }
        val yomiFile = yomiCandidates.firstOrNull { it.name.lowercase().contains("int4") }
            ?: yomiCandidates.firstOrNull { it.name.lowercase().contains("int8") }
            ?: yomiCandidates.firstOrNull()
        val wordsFile = allFiles.firstOrNull { it.name.equals("words.tsv", ignoreCase = true) }

        val chosenMode = when (requestedMode) {
            Qwen3JaReadingMode.OFF -> return null
            Qwen3JaReadingMode.MECARI -> if (mecariFile != null) ChibiReaderMode.MECARI else return null
            Qwen3JaReadingMode.CHIBI_YOMI -> if (yomiFile != null) ChibiReaderMode.CHIBI_YOMI else return null
            Qwen3JaReadingMode.AUTO -> when {
                mecariFile != null -> ChibiReaderMode.MECARI
                yomiFile != null -> ChibiReaderMode.CHIBI_YOMI
                else -> return null
            }
        }

        // Reader-only mode does not load chibi-tts synthesis weights; pass dummy placeholder File.
        val files = ChibiResolvedModelFiles(
            ttsModelFile = File(chibiModelDir, "chibi-tts-int4.gguf"),
            yomiModelFile = yomiFile,
            yomiWordsFile = wordsFile,
            mecariModelFile = mecariFile,
            ttsPrecisionLabel = "unused",
            yomiPrecisionLabel = if (yomiFile?.name?.contains("int8", ignoreCase = true) == true) "int8" else "int4",
        )
        return chosenMode to files
    }
}

@Serializable
private data class JsReadTokensResponse(
    val mode: String = "",
    val tokens: List<MecariReadingToken> = emptyList(),
    val reading: String = "",
    val readerMs: Double = 0.0,
)

/**
 * Lightweight reader-only V8 WebAssembly backend loading ONLY Google Mecari or chibi-yomi
 * (no `chibi_tts.wasm` synthesis model) for kanji-to-kana preprocessing before Qwen3-TTS.
 */
class AndroidJsEngineJapaneseReadingConverter(
    private val context: Context,
) : JapaneseKanaReadingConverter {

    private val json = Json { ignoreUnknownKeys = true }
    private val evalMutex = Mutex()

    @Volatile
    private var sandbox: JavaScriptSandbox? = null

    @Volatile
    private var isolate: JavaScriptIsolate? = null

    @Volatile
    private var activeReaderMode: ChibiReaderMode? = null

    @Volatile
    private var _activeModeLabel: String = "off"
    override val activeModeLabel: String get() = _activeModeLabel

    override val isReady: Boolean
        get() = isolate != null && activeReaderMode != null

    override suspend fun initialize(
        chibiModelDir: File,
        mode: Qwen3JaReadingMode,
    ): Boolean = withContext(Dispatchers.IO) {
        evalMutex.withLock {
            closeInternal()
            val resolved = JapaneseKanaReadingFormatter.resolveReaderChoice(chibiModelDir, mode)
            if (resolved == null) {
                _activeModeLabel = if (mode == Qwen3JaReadingMode.OFF) "off" else "off(辞書未配置)"
                return@withLock false
            }
            val (readerMode, files) = resolved
            if (!JavaScriptSandbox.isSupported()) {
                _activeModeLabel = "off(V8非対応)"
                return@withLock false
            }
            val sb = JavaScriptSandbox.createConnectedInstanceAsync(context).awaitSuspend()
            sandbox = sb
            try {
                if (!sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_PROVIDE_CONSUME_ARRAY_BUFFER) ||
                    !sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_PROMISE_RETURN)
                ) {
                    closeInternal()
                    _activeModeLabel = "off(WebView旧版)"
                    return@withLock false
                }

                val startupParams = IsolateStartupParameters().apply {
                    if (sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_ISOLATE_MAX_HEAP_SIZE)) {
                        val heapLimitBytes = if (readerMode == ChibiReaderMode.MECARI) {
                            512L * 1024L * 1024L
                        } else {
                            256L * 1024L * 1024L
                        }
                        setMaxHeapSizeBytes(heapLimitBytes)
                    }
                    if (sb.isFeatureSupported(JavaScriptSandbox.JS_FEATURE_EVALUATE_WITHOUT_TRANSACTION_LIMIT)) {
                        setMaxEvaluationReturnSizeBytes(16 * 1024 * 1024)
                    }
                }
                val iso = sb.createIsolate(startupParams)
                isolate = iso

                iso.evaluateJavaScriptAsync(readAssetText("chibi/chibi_bridge.js")).awaitSuspend()
                val relaxedSimd = iso.evaluateJavaScriptAsync("__chibiDetectRelaxedSimd()").awaitSuspend() == "true"

                when (readerMode) {
                    ChibiReaderMode.MECARI -> {
                        val mecariFile = requireNotNull(files.mecariModelFile)
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/layer1.js")).awaitSuspend()
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/mecari_wasm_wrapper.js")).awaitSuspend()
                        iso.provideNamedData("mecari_wasm", readAssetBytes("chibi/mecari_wasm_wrapper.wasm"))
                        val chunkKeys = provideFileInChunks(iso, "mecari_model", mecariFile, CHUNK_BYTES)
                        val chunkKeysArg = json.encodeToString(chunkKeys)
                        iso.evaluateJavaScriptAsync(
                            "__chibiInitMecari('mecari_wasm', ${json.encodeToString(chunkKeysArg)})",
                        ).awaitSuspend()
                        activeReaderMode = ChibiReaderMode.MECARI
                        _activeModeLabel = "mecari"
                    }

                    ChibiReaderMode.CHIBI_YOMI -> {
                        val yomiFile = requireNotNull(files.yomiModelFile)
                        iso.evaluateJavaScriptAsync(readAssetText("chibi/chibi_yomi.js")).awaitSuspend()
                        val yomiWasmAsset = if (relaxedSimd) {
                            "chibi/chibi_yomi_relaxed.wasm"
                        } else {
                            "chibi/chibi_yomi_simd.wasm"
                        }
                        iso.provideNamedData("yomi_wasm", readAssetBytes(yomiWasmAsset))
                        iso.provideNamedData("yomi_model", yomiFile.readBytes())
                        val wordsKey = if (files.yomiWordsFile != null && files.yomiWordsFile.isFile) {
                            iso.provideNamedData("yomi_words", files.yomiWordsFile.readBytes())
                            "'yomi_words'"
                        } else {
                            "''"
                        }
                        iso.evaluateJavaScriptAsync(
                            "__chibiInitYomi('yomi_wasm', 'yomi_model', $wordsKey)",
                        ).awaitSuspend()
                        activeReaderMode = ChibiReaderMode.CHIBI_YOMI
                        _activeModeLabel = "chibi-yomi"
                    }
                }
                true
            } catch (t: Throwable) {
                closeInternal()
                _activeModeLabel = "off(読込失敗)"
                false
            }
        }
    }

    override suspend fun convertToKana(text: String): JapaneseReadingConversionResult = withContext(Dispatchers.IO) {
        evalMutex.withLock {
            val iso = isolate ?: return@withLock JapaneseReadingConversionResult(text = text)
            val mode = activeReaderMode ?: return@withLock JapaneseReadingConversionResult(text = text)
            if (!JapaneseKanaReadingFormatter.containsKanji(text)) {
                return@withLock JapaneseReadingConversionResult(text = text)
            }
            when (mode) {
                ChibiReaderMode.MECARI -> {
                    val raw = iso.evaluateJavaScriptAsync(
                        "__chibiReadTokens(${json.encodeToString(text)})",
                    ).awaitSuspend()
                    val resp = json.decodeFromString<JsReadTokensResponse>(raw)
                    val formatted = JapaneseKanaReadingFormatter.formatMecariTokens(resp.tokens)
                    if (formatted.isBlank()) {
                        JapaneseReadingConversionResult(text = text, readerMs = resp.readerMs, converted = false)
                    } else {
                        JapaneseReadingConversionResult(text = formatted, readerMs = resp.readerMs, converted = true)
                    }
                }

                ChibiReaderMode.CHIBI_YOMI -> {
                    val clauses = JapaneseKanaReadingFormatter.splitClausesPreservingPunctuation(text)
                    val sb = StringBuilder(text.length * 2)
                    var totalMs = 0.0
                    var anyConverted = false
                    for ((body, punct) in clauses) {
                        if (!JapaneseKanaReadingFormatter.containsKanji(body)) {
                            sb.append(body).append(punct)
                            continue
                        }
                        val raw = iso.evaluateJavaScriptAsync(
                            "__chibiReadTokens(${json.encodeToString(body)})",
                        ).awaitSuspend()
                        val resp = json.decodeFromString<JsReadTokensResponse>(raw)
                        totalMs += resp.readerMs
                        val kana = JapaneseKanaReadingFormatter.formatYomiReading(resp.reading)
                        if (kana.isNotBlank()) {
                            sb.append(kana).append(punct)
                            anyConverted = true
                        } else {
                            sb.append(body).append(punct)
                        }
                    }
                    JapaneseReadingConversionResult(
                        text = sb.toString().ifBlank { text },
                        readerMs = totalMs,
                        converted = anyConverted,
                    )
                }
            }
        }
    }

    override suspend fun convertToAccentedReading(text: String): JapaneseReadingConversionResult =
        withContext(Dispatchers.IO) {
            evalMutex.withLock {
                val iso = isolate ?: return@withLock JapaneseReadingConversionResult(text = text)
                if (activeReaderMode == null || !JapaneseKanaReadingFormatter.containsJapaneseScript(text)) {
                    return@withLock JapaneseReadingConversionResult(text = text)
                }
                val clauses = JapaneseKanaReadingFormatter.splitClausesPreservingPunctuation(text)
                val sb = StringBuilder(text.length * 2)
                var totalMs = 0.0
                var anyConverted = false
                for ((body, punct) in clauses) {
                    if (!JapaneseKanaReadingFormatter.containsJapaneseScript(body)) {
                        sb.append(body).append(punct)
                        continue
                    }
                    val raw = iso.evaluateJavaScriptAsync(
                        "__chibiReadTokens(${json.encodeToString(body)})",
                    ).awaitSuspend()
                    val resp = json.decodeFromString<JsReadTokensResponse>(raw)
                    totalMs += resp.readerMs
                    val accented = JapaneseKanaReadingFormatter.formatAccentedReadingForPokka(resp.reading)
                    if (accented.isNotBlank()) {
                        sb.append(accented).append(punct)
                        anyConverted = true
                    } else {
                        sb.append(body).append(punct)
                    }
                }
                JapaneseReadingConversionResult(
                    text = sb.toString().ifBlank { text },
                    readerMs = totalMs,
                    converted = anyConverted,
                )
            }
        }

    override suspend fun close() = withContext(Dispatchers.IO) {
        evalMutex.withLock {
            closeInternal()
        }
    }

    private fun closeInternal() {
        activeReaderMode = null
        val iso = isolate
        isolate = null
        if (iso != null) runCatching { iso.close() }
        val sb = sandbox
        sandbox = null
        if (sb != null) runCatching { sb.close() }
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
                isolate.provideNamedData(key, slice)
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
