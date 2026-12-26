package com.wearai.localtts.chibi

import java.text.Normalizer

/**
 * Pure Kotlin line-for-line port of `chibi-runtime`'s `frontend.js` (sentence splitting,
 * Japanese layer-1 symbol lookup, `devoice-v2` vowel devoicing, and pitch-level adaptation)
 * so [NativeChibiBackend] runs completely without V8 / JavaScript.
 */
object ChibiFrontend {

    private const val PAD = "<pad>"
    private const val BOS = "<bos>"
    private const val EOS = "<eos>"
    private const val SP = "<sp>"
    private const val UNK = "<unk>"
    private val PUNCTUATION = setOf("_", "?", "!")

    private const val HIGH = 2
    private const val FALL = 3

    private val MORA_END = setOf("a", "i", "u", "e", "o", "A", "I", "U", "E", "O", "N", "cl")
    private val VOICELESS_ONSETS = setOf(
        "k", "s", "t", "h", "p", "f", "sh", "ch", "ts", "ky", "hy", "py", "fy", "ty", "kw",
    )
    private val FRICATIVES = setOf("s", "sh", "h", "f", "hy", "fy")
    private val FINAL = setOf("_", "?", "!", EOS)

    private const val ENDS = "。．！？!?…"
    private const val OPENING = "「『（(【〈《“‘"
    private const val CLOSING = "」』）)】〉》\"'”’"
    private val SPACE_REGEX = Regex("[\\s\uFEFF]+")
    private val LINE_SPLIT_REGEX = Regex("[\\r\\n]+")
    private val HAS_LETTER_OR_NUMBER = Regex("[\\p{L}\\p{N}]")
    private val SHORTER_SPLIT = Regex("(?<=[、，,；;：:])")

    data class ModelInput(
        val symbols: List<String>,
        val ids: IntArray,
        val stress: IntArray,
    )

    class Layer1Converter(symbols: List<String>) {
        private val idMap: Map<String, Int> = symbols.withIndex().associate { (idx, sym) -> sym to idx }
        private val specials: Set<String> = setOf(PAD, BOS, EOS, SP, UNK) + PUNCTUATION
        private val phones: Set<String> = symbols.filterNot { it in specials }.toSet()

        fun fromLayer1(layer: List<String>, pitch: List<Int>, pitchLevels: Int): ModelInput? {
            if (layer.size != pitch.size || layer.size < 2) return null
            if (layer.first() != BOS || layer.last() != EOS) return null
            val named = layer.map { s -> if (idMap.containsKey(s)) s else UNK }
            if (named.none { it in phones || it == UNK }) return null
            val stress = IntArray(pitch.size) { i ->
                val p = pitch[i]
                if (pitchLevels == 4) p else if (p == FALL) HIGH else p
            }
            val devoiced = devoice(named, pitch)
            val unkId = idMap[UNK] ?: 0
            val ids = IntArray(devoiced.size) { i -> idMap[devoiced[i]] ?: unkId }
            return ModelInput(symbols = devoiced, ids = ids, stress = stress)
        }

        private data class Mora(
            val onset: List<String>,
            val end: Int,
            val pitch: Int,
            var after: String = "",
        )

        private fun devoice(symbols: List<String>, stress: List<Int>): List<String> {
            val morae = ArrayList<Mora>()
            var onset = ArrayList<String>()
            for (i in symbols.indices) {
                val s = symbols[i]
                if (s == SP || s == EOS || s in PUNCTUATION) {
                    val last = morae.lastOrNull()
                    if (last != null && (last.after.isEmpty() || last.after == SP)) {
                        last.after = s
                    }
                    continue
                }
                if (s in MORA_END) {
                    morae.add(Mora(onset = onset, end = i, pitch = stress[i]))
                    onset = ArrayList()
                } else if (s in phones) {
                    onset.add(s)
                }
            }

            val out = symbols.toMutableList()
            val done = BooleanArray(morae.size)

            fun candidate(m: Mora): Boolean =
                (out[m.end] == "i" || out[m.end] == "u") &&
                    m.onset.isNotEmpty() &&
                    m.onset.last() in VOICELESS_ONSETS

            fun canGo(k: Int): Boolean {
                val m = morae[k]
                if (m.after in FINAL || k + 1 == morae.size) {
                    return m.onset.last() == "s" && out[m.end] == "u"
                }
                val next = morae[k + 1]
                return m.pitch != FALL &&
                    symbols[next.end] != "cl" &&
                    next.onset.isNotEmpty() &&
                    next.onset.first() in VOICELESS_ONSETS
            }

            var k = 0
            while (k < morae.size) {
                if (!candidate(morae[k]) || (k > 0 && done[k - 1]) || !canGo(k)) {
                    k += 1
                    continue
                }
                val next = if (k + 1 < morae.size) morae[k + 1] else null
                if (next != null &&
                    morae[k].after !in FINAL &&
                    next.onset.isNotEmpty() &&
                    next.onset.first() in FRICATIVES &&
                    candidate(next) &&
                    canGo(k + 1)
                ) {
                    done[k + 1] = true
                    k += 2
                    continue
                }
                done[k] = true
                k += 1
            }

            for (j in morae.indices) {
                if (done[j]) {
                    val endIdx = morae[j].end
                    out[endIdx] = out[endIdx].uppercase()
                }
            }
            return out
        }
    }

    fun normalizeNfkc(text: String): String =
        Normalizer.normalize(text, Normalizer.Form.NFKC).trim()

    fun finished(text: String): String {
        val body = text.trimEnd { it.isWhitespace() || it == '\uFEFF' }
        if (body.isEmpty()) return text
        var end = body.length
        while (end > 0 && CLOSING.indexOf(body[end - 1]) >= 0) {
            end -= 1
        }
        val last = if (end > 0) body[end - 1] else '\u0000'
        return if (last != '\u0000' && (ENDS.indexOf(last) >= 0 || "、，,".indexOf(last) >= 0)) {
            text
        } else {
            "$body。"
        }
    }

    private fun toCodePointStrings(text: String): List<String> {
        val out = ArrayList<String>(text.length)
        var i = 0
        while (i < text.length) {
            val cp = text.codePointAt(i)
            out.add(String(Character.toChars(cp)))
            i += Character.charCount(cp)
        }
        return out
    }

    private fun isDecimalDigit(s: String): Boolean =
        s.isNotEmpty() && Character.getType(s.codePointAt(0)) == Character.DECIMAL_DIGIT_NUMBER.toInt()

    private fun isDecimalPoint(chars: List<String>, i: Int): Boolean =
        chars[i] == "．" && i > 0 && i < chars.lastIndex && isDecimalDigit(chars[i - 1]) && isDecimalDigit(chars[i + 1])

    fun sentences(text: String): List<String> {
        val parts = ArrayList<String>()
        for (line in LINE_SPLIT_REGEX.split(text)) {
            val collapsed = SPACE_REGEX.replace(line, " ").trim()
            val chars = toCodePointStrings(collapsed)
            val current = StringBuilder()
            var depth = 0
            var ended = false
            for (i in chars.indices) {
                val ch = chars[i]
                if (ended && (CLOSING.contains(ch) || ENDS.contains(ch))) {
                    if (parts.isNotEmpty()) {
                        parts[parts.lastIndex] = parts.last() + ch
                    }
                    continue
                }
                ended = false
                current.append(ch)
                if (OPENING.contains(ch)) {
                    depth += 1
                } else if (CLOSING.contains(ch) && depth > 0) {
                    depth -= 1
                } else if (ENDS.contains(ch) && depth == 0 && !isDecimalPoint(chars, i)) {
                    parts.add(current.toString())
                    current.setLength(0)
                    ended = true
                }
            }
            if (current.toString().trim().isNotEmpty()) {
                parts.add(current.toString())
            }
        }
        val merged = ArrayList<String>()
        for (part in parts) {
            if (merged.isNotEmpty() && !HAS_LETTER_OR_NUMBER.containsMatchIn(part)) {
                merged[merged.lastIndex] = merged.last() + part
            } else {
                merged.add(part)
            }
        }
        return merged
            .filter { HAS_LETTER_OR_NUMBER.containsMatchIn(it) }
            .map { it.trim() }
    }

    fun shorter(text: String): List<String> {
        val pieces = SHORTER_SPLIT.split(text).filter { it.isNotEmpty() }
        if (pieces.size > 1) return pieces
        val chars = toCodePointStrings(text)
        if (chars.size < 2) return emptyList()
        val half = (chars.size + 1) / 2
        return listOf(
            chars.subList(0, half).joinToString(""),
            chars.subList(half, chars.size).joinToString(""),
        )
    }
}
