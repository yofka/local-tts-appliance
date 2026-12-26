package com.wearai.localtts.server.engine

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.doubleOrNull
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import kotlin.math.min

/**
 * Pure-Kotlin loader and encoder for Hugging Face `tokenizer.json` SentencePiece Unigram models
 * (e.g., ModernBERT-ja-310m used by Aratako/Irodori-TTS v4.1 / v5).
 *
 * Implements:
 *  - Metaspace pre-tokenization (`" "` -> `"▁"`, respecting `prepend_scheme`)
 *  - Viterbi DP maximum-likelihood segmentation over the Unigram vocabulary
 *  - UTF-8 `<0xXX>` byte fallback for out-of-vocabulary characters
 *  - Optional BOS (`<s>`) prepending per `config.json`'s `text_add_bos`
 */
class HuggingFaceUnigramTokenizer private constructor(
    private val pieceToId: Map<String, Int>,
    private val scores: FloatArray,
    private val maxPieceLength: Int,
    private val unkPenalty: Float,
    val unkTokenId: Int,
    val bosTokenId: Int?,
    val eosTokenId: Int?,
    val padTokenId: Int?,
    private val byteFallback: Boolean,
    private val byteTokenIds: IntArray,
    private val metaspaceReplacement: String?,
    private val metaspacePrepend: Boolean,
) {
    val vocabSize: Int get() = scores.size

    fun encode(text: String, addBos: Boolean = true): LongArray {
        val out = ArrayList<Long>(text.length + 2)
        if (addBos && bosTokenId != null) {
            out.add(bosTokenId.toLong())
        }
        if (text.isEmpty()) {
            return out.toLongArray()
        }

        val preprocessed = applyPreTokenizer(text)
        encodeUnigramViterbi(preprocessed, out)
        return out.toLongArray()
    }

    private fun applyPreTokenizer(text: String): String {
        val rep = metaspaceReplacement ?: return text
        val replaced = text.replace(" ", rep)
        return if (metaspacePrepend && !replaced.startsWith(rep)) {
            rep + replaced
        } else {
            replaced
        }
    }

    private fun encodeUnigramViterbi(s: String, out: MutableList<Long>) {
        val n = s.length
        if (n == 0) return

        val bestScore = DoubleArray(n + 1) { Double.NEGATIVE_INFINITY }
        val bestPrev = IntArray(n + 1) { -1 }
        val bestToken = IntArray(n + 1) { -1 }
        bestScore[0] = 0.0

        var i = 0
        while (i < n) {
            val base = bestScore[i]
            if (base == Double.NEGATIVE_INFINITY) {
                i++
                continue
            }

            var matchedSingleChar = false
            val cpLen = Character.charCount(s.codePointAt(i))
            val maxLen = min(maxPieceLength, n - i)
            for (len in 1..maxLen) {
                val piece = s.substring(i, i + len)
                val id = pieceToId[piece]
                if (id != null && id != unkTokenId) {
                    val candidate = base + scores[id].toDouble()
                    if (candidate > bestScore[i + len]) {
                        bestScore[i + len] = candidate
                        bestPrev[i + len] = i
                        bestToken[i + len] = id
                    }
                    if (len == cpLen) {
                        matchedSingleChar = true
                    }
                }
            }

            if (!matchedSingleChar) {
                val next = i + cpLen
                val candidate = base + unkPenalty.toDouble()
                if (candidate > bestScore[next]) {
                    bestScore[next] = candidate
                    bestPrev[next] = i
                    bestToken[next] = FALLBACK_TOKEN_MARKER
                }
            }
            i++
        }

        // Backtrack segments from end to start
        val starts = ArrayList<Int>(n)
        val ends = ArrayList<Int>(n)
        val tokens = ArrayList<Int>(n)
        var pos = n
        while (pos > 0) {
            val prev = bestPrev[pos]
            if (prev < 0) {
                // Defensive fallback if DP state was unreachable
                val stepStart = (pos - 1).coerceAtLeast(0)
                starts.add(stepStart)
                ends.add(pos)
                tokens.add(FALLBACK_TOKEN_MARKER)
                pos = stepStart
            } else {
                starts.add(prev)
                ends.add(pos)
                tokens.add(bestToken[pos])
                pos = prev
            }
        }

        for (idx in tokens.size - 1 downTo 0) {
            val tok = tokens[idx]
            if (tok >= 0) {
                out.add(tok.toLong())
            } else {
                val chunk = s.substring(starts[idx], ends[idx])
                if (byteFallback) {
                    val bytes = chunk.toByteArray(Charsets.UTF_8)
                    for (b in bytes) {
                        val bId = byteTokenIds[b.toInt() and 0xFF]
                        out.add((if (bId >= 0) bId else unkTokenId).toLong())
                    }
                } else {
                    out.add(unkTokenId.toLong())
                }
            }
        }
    }

    @Serializable
    private data class RawTokenizerFile(
        @SerialName("added_tokens") val addedTokens: List<RawAddedToken> = emptyList(),
        @SerialName("pre_tokenizer") val preTokenizer: JsonObject? = null,
        val model: RawModel = RawModel(),
    )

    @Serializable
    private data class RawAddedToken(
        val id: Int = -1,
        val content: String = "",
        val special: Boolean = false,
    )

    @Serializable
    private data class RawModel(
        val type: String = "Unigram",
        @SerialName("unk_id") val unkId: Int = 0,
        @SerialName("byte_fallback") val byteFallback: Boolean = false,
        val vocab: List<JsonArray> = emptyList(),
    )

    companion object {
        private const val FALLBACK_TOKEN_MARKER = -2
        private val json = Json { ignoreUnknownKeys = true }

        fun fromFile(tokenizerJsonFile: File): HuggingFaceUnigramTokenizer {
            require(tokenizerJsonFile.isFile) { "tokenizer.json not found: ${tokenizerJsonFile.absolutePath}" }
            return fromJsonString(tokenizerJsonFile.readText(Charsets.UTF_8))
        }

        fun fromJsonString(jsonText: String): HuggingFaceUnigramTokenizer {
            val parsed = json.decodeFromString(RawTokenizerFile.serializer(), jsonText)
            val vocabList = parsed.model.vocab
            require(vocabList.isNotEmpty()) { "Tokenizer vocabulary is empty" }

            val pieceToId = HashMap<String, Int>(vocabList.size * 2)
            val scores = FloatArray(vocabList.size)
            val byteTokenIds = IntArray(256) { -1 }
            var maxPieceLen = 1
            var minScore = 0.0f

            val specialLookup = HashMap<String, Int>()
            val specialTokenIds = HashSet<Int>()
            for (tok in parsed.addedTokens) {
                if (tok.id >= 0 && tok.content.isNotEmpty()) {
                    specialLookup[tok.content] = tok.id
                    if (tok.special) {
                        specialTokenIds.add(tok.id)
                    }
                }
            }

            for (idx in vocabList.indices) {
                val entry = vocabList[idx]
                if (entry.size < 2) continue
                val piece = entry[0].jsonPrimitive.contentOrNull ?: continue
                val score = entry[1].jsonPrimitive.doubleOrNull?.toFloat() ?: 0.0f
                scores[idx] = score
                if (score < minScore) minScore = score

                // Register byte fallback tokens (<0x00>.. <0xFF>)
                if (piece.length == 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
                    val byteVal = piece.substring(3, 5).toIntOrNull(16)
                    if (byteVal != null && byteVal in 0..255) {
                        byteTokenIds[byteVal] = idx
                    }
                } else if (piece.isNotEmpty() && idx !in specialTokenIds && !pieceToId.containsKey(piece)) {
                    pieceToId[piece] = idx
                    if (piece.length > maxPieceLen) {
                        maxPieceLen = piece.length
                    }
                }
            }

            fun findSpecial(name: String): Int? = specialLookup[name] ?: pieceToId[name]

            var metaspaceReplacement: String? = null
            var metaspacePrepend = false
            val pt = parsed.preTokenizer
            if (pt != null) {
                val ptType = pt["type"]?.jsonPrimitive?.contentOrNull
                if (ptType.equals("Metaspace", ignoreCase = true)) {
                    metaspaceReplacement = pt["replacement"]?.jsonPrimitive?.contentOrNull ?: "\u2581"
                    val prependScheme = pt["prepend_scheme"]?.jsonPrimitive?.contentOrNull?.lowercase()
                    val addPrefixSpace = pt["add_prefix_space"]?.jsonPrimitive?.contentOrNull?.toBooleanStrictOrNull()
                    metaspacePrepend = when {
                        prependScheme != null -> prependScheme == "always" || prependScheme == "first"
                        addPrefixSpace != null -> addPrefixSpace
                        else -> true
                    }
                }
            }

            return HuggingFaceUnigramTokenizer(
                pieceToId = pieceToId,
                scores = scores,
                maxPieceLength = maxPieceLen.coerceAtMost(64),
                unkPenalty = minScore - 10.0f,
                unkTokenId = parsed.model.unkId,
                bosTokenId = findSpecial("<s>"),
                eosTokenId = findSpecial("</s>"),
                padTokenId = findSpecial("<pad>"),
                byteFallback = parsed.model.byteFallback,
                byteTokenIds = byteTokenIds,
                metaspaceReplacement = metaspaceReplacement,
                metaspacePrepend = metaspacePrepend,
            )
        }
    }
}
