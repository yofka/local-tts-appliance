package com.wearai.localtts.server.engine

import android.content.Context
import java.io.BufferedReader
import java.io.File
import java.io.InputStream
import java.io.InputStreamReader
import java.util.Locale

/**
 * Offline English-to-Katakana converter for Japanese TTS voices.
 *
 * Multilingual audio LLMs (such as LFM3-Audio-2B) automatically code-switch into native English
 * pronunciation whenever raw ASCII words appear in Japanese text. Converting embedded English
 * tokens into natural Japanese katakana before synthesis forces Japanese-accented pronunciation
 * ("カタカナ英語") with sub-millisecond latency and zero network dependency.
 *
 * Resolution pipeline (highest priority first):
 *  1. Curated multi-word / IT / AI / high-frequency supplement dictionary (built-in)
 *  2. Bundled Apache-2.0 `assets/ja_katakana/en_katakana_words.tsv` (8,899 curated words from chibi-yomi)
 *  3. Contraction & English inflection stemming (`'s`, `-ies`, `-es`, `-s`, `-ed`, `-ing`, `-er`, `-ly`)
 *  4. CamelCase & alphanumeric splitting (`VoiceProfile`, `LFM3-Audio-2B`, `S26`, `4K`)
 *  5. All-caps acronym letter-by-letter spelling (`TTS`, `SQL`, `HDMI`)
 *  6. Rule-based English phonics -> Katakana fallback for arbitrary unknown words
 */
object EnglishToKatakanaConverter {

    const val BUNDLED_ASSET_PATH = "ja_katakana/en_katakana_words.tsv"

    private val tagSplitRegex = Regex("""(\[[^\[\]]+])""")
    private val celsiusAfterNumberRegex = Regex("""(?<=[0-9０-９])°C(?![A-Za-z0-9])""")
    // Matches contiguous Latin words (including internal apostrophes like don't / Apple's) or mixed alpha-digit tokens like S26 / 4K / LFM3
    private val latinTokenRegex = Regex("""[A-Za-zＡ-Ｚａ-ｚ][A-Za-zＡ-Ｚａ-ｚ0-9'’]*|[0-9]+[A-Za-zＡ-Ｚａ-ｚ][A-Za-zＡ-Ｚａ-ｚ0-9]*""")
    private val camelOrDigitSplitRegex = Regex("""(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])""")

    @Volatile
    private var assetDictionary: Map<String, String> = emptyMap()

    @Volatile
    private var assetLoadAttempted: Boolean = false

    private val loadLock = Any()

    val isAssetDictionaryLoaded: Boolean
        get() = assetDictionary.isNotEmpty()

    val dictionarySize: Int
        get() = assetDictionary.size + SUPPLEMENT_WORDS.size

    /**
     * Lazily loads `assets/ja_katakana/en_katakana_words.tsv` once per process.
     * Safe to call repeatedly from any thread.
     */
    fun ensureLoaded(context: Context?) {
        if (assetDictionary.isNotEmpty() || context == null) return
        synchronized(loadLock) {
            if (assetDictionary.isNotEmpty() || assetLoadAttempted) return
            assetLoadAttempted = true
            runCatching {
                context.applicationContext.assets.open(BUNDLED_ASSET_PATH).use { stream ->
                    loadFromStream(stream)
                }
            }
        }
    }

    fun loadFromFile(file: File): Int {
        if (!file.isFile) return 0
        return file.inputStream().use { loadFromStream(it) }
    }

    fun loadFromStream(stream: InputStream): Int {
        val parsed = HashMap<String, String>(9500)
        BufferedReader(InputStreamReader(stream, Charsets.UTF_8)).useLines { lines ->
            lines.forEach { rawLine ->
                val line = rawLine.trim()
                if (line.isEmpty() || line.startsWith("#")) return@forEach
                val tabIdx = line.indexOf('\t')
                if (tabIdx <= 0 || tabIdx >= line.lastIndex) return@forEach
                val word = line.substring(0, tabIdx).trim().lowercase(Locale.ROOT)
                val reading = line.substring(tabIdx + 1).trim()
                if (word.isNotEmpty() && reading.isNotEmpty()) {
                    parsed[word] = reading
                }
            }
        }
        synchronized(loadLock) {
            assetDictionary = parsed
            assetLoadAttempted = true
        }
        return parsed.size
    }

    /**
     * Converts embedded English words/acronyms in [input] into Japanese katakana while preserving
     * Japanese prose, numbers, punctuation, and bracketed inline delivery tags (`[calm]`).
     */
    fun convert(input: String): String {
        if (input.isEmpty()) return input
        if (!containsLatinLetter(input)) return input

        val sb = StringBuilder(input.length + 32)
        var lastIndex = 0
        for (match in tagSplitRegex.findAll(input)) {
            if (match.range.first > lastIndex) {
                sb.append(convertSegment(input.substring(lastIndex, match.range.first)))
            }
            sb.append(match.value)
            lastIndex = match.range.last + 1
        }
        if (lastIndex < input.length) {
            sb.append(convertSegment(input.substring(lastIndex)))
        }
        return sb.toString()
    }

    private fun convertSegment(segment: String): String {
        if (!containsLatinLetter(segment)) return segment
        var text = normalizeFullWidthLatin(segment)
        text = celsiusAfterNumberRegex.replace(text, "度")

        // 1. Multi-word phrases (longest first) so common collocations read naturally
        for ((regex, replacement) in MULTI_WORD_PATTERNS) {
            text = regex.replace(text, replacement)
        }

        // 2. Replace remaining Latin / alphanumeric tokens
        return latinTokenRegex.replace(text) { match ->
            convertToken(match.value)
        }
    }

    internal fun convertToken(rawToken: String): String {
        val token = rawToken.replace('’', '\'')
        val lower = token.lowercase(Locale.ROOT)

        // Exact case-sensitive short all-caps acronyms that collide with lowercase English words (e.g., IT vs it, US vs us)
        CASE_SENSITIVE_ACRONYMS[token]?.let { return it }

        // Direct lookup (priority supplement -> bundled chibi-yomi dictionary)
        lookupExact(lower)?.let { return it }

        // Common English contractions / possessives
        if (lower.contains('\'')) {
            CONTRACTIONS[lower]?.let { return it }
            if (lower.endsWith("'s") && lower.length > 2) {
                val base = token.substring(0, token.length - 2)
                return appendPluralS(convertToken(base), base.lowercase(Locale.ROOT))
            }
            val cleaned = token.replace("'", "")
            if (cleaned.isNotEmpty() && cleaned != token) {
                return convertToken(cleaned)
            }
        }

        // Pure letters: try inflection stemming BEFORE CamelCase/phonics
        if (token.all { it in 'A'..'Z' || it in 'a'..'z' }) {
            // Check acronym first ONLY if all-caps 2..5 letters and NOT a common dictionary word (already checked above)
            if (token.length in 1..5 && token.all { it in 'A'..'Z' }) {
                // Single letter or short uppercase acronym (e.g., SQL, HDMI, A, B)
                return spellAcronym(token)
            }
            lookupInflected(lower)?.let { return it }
        }

        // Split CamelCase or letter/digit boundaries (e.g. LFM3, VoiceProfile, S26, 4K, Q4, 2B)
        val parts = camelOrDigitSplitRegex.split(token).filter { it.isNotEmpty() }
        if (parts.size > 1) {
            return parts.joinToString("") { part ->
                if (part.all { it.isDigit() }) {
                    part
                } else {
                    convertSimpleWordPart(part)
                }
            }
        }

        return convertSimpleWordPart(token)
    }

    private fun convertSimpleWordPart(part: String): String {
        CASE_SENSITIVE_ACRONYMS[part]?.let { return it }
        val lower = part.lowercase(Locale.ROOT)
        lookupExact(lower)?.let { return it }
        if (part.all { it in 'A'..'Z' } && part.length in 1..5) {
            return spellAcronym(part)
        }
        if (part.length == 1 && part[0] in 'a'..'z') {
            return spellAcronym(part.uppercase(Locale.ROOT))
        }
        if (part.all { it in 'A'..'Z' || it in 'a'..'z' }) {
            lookupInflected(lower)?.let { return it }
            return phonicsFallback(lower)
        }
        return part
    }

    private fun lookupExact(lower: String): String? {
        SUPPLEMENT_WORDS[lower]?.let { return it }
        assetDictionary[lower]?.let { return it }
        return null
    }

    private fun lookupInflected(lower: String): String? {
        if (lower.length < 4) return null

        // -ies -> -y (e.g., libraries -> library, replies -> reply)
        if (lower.endsWith("ies") && lower.length > 4) {
            val stem = lower.dropLast(3) + "y"
            lookupExact(stem)?.let { return appendPluralS(it, stem) }
        }
        // -es (e.g., boxes, matches, updates)
        if (lower.endsWith("es") && lower.length > 4) {
            val stemDropS = lower.dropLast(1)
            lookupExact(stemDropS)?.let { return appendPluralS(it, stemDropS) }
            val stemDropEs = lower.dropLast(2)
            lookupExact(stemDropEs)?.let { return it + "ズ" }
        }
        // -s plural / 3rd person (e.g., models, tokens, meetings)
        if (lower.endsWith("s") && !lower.endsWith("ss") && lower.length > 3) {
            val stem = lower.dropLast(1)
            lookupExact(stem)?.let { return appendPluralS(it, stem) }
        }
        // -ing (e.g., streaming, updating, running)
        if (lower.endsWith("ing") && lower.length > 5) {
            val stem = lower.dropLast(3)
            lookupExact(stem)?.let { return appendIng(it) }
            lookupExact(stem + "e")?.let { return appendIng(it) }
            if (stem.length >= 3 && stem[stem.lastIndex] == stem[stem.lastIndex - 1]) {
                lookupExact(stem.dropLast(1))?.let { return appendIng(it) }
            }
        }
        // -ed (e.g., updated, installed, clicked, stopped)
        if (lower.endsWith("ed") && lower.length > 4) {
            val stemDropD = lower.dropLast(1)
            lookupExact(stemDropD)?.let { return appendEd(it, stemDropD) }
            val stemDropEd = lower.dropLast(2)
            lookupExact(stemDropEd)?.let { return appendEd(it, stemDropEd) }
            if (lower.endsWith("ied") && lower.length > 5) {
                val stemY = lower.dropLast(3) + "y"
                lookupExact(stemY)?.let { return it + "ド" }
            }
            if (stemDropEd.length >= 3 && stemDropEd[stemDropEd.lastIndex] == stemDropEd[stemDropEd.lastIndex - 1]) {
                val single = stemDropEd.dropLast(1)
                lookupExact(single)?.let { return appendEd(it, single) }
            }
        }
        // -ly (e.g., quickly, naturally)
        if (lower.endsWith("ly") && lower.length > 5) {
            val stem = lower.dropLast(2)
            lookupExact(stem)?.let { return it + "リー" }
        }
        // -er (e.g., faster, slower)
        if (lower.endsWith("er") && lower.length > 4) {
            val stem = lower.dropLast(2)
            lookupExact(stem)?.let { return it + "アー" }
            lookupExact(stem + "e")?.let { return it + "アー" }
        }
        return null
    }

    private fun appendPluralS(katakana: String, stemLower: String): String {
        val last = stemLower.lastOrNull() ?: return katakana + "ズ"
        return when (last) {
            'p', 't', 'k', 'f' -> if (katakana.endsWith("ト")) katakana.dropLast(1) + "ツ" else katakana + "ス"
            else -> katakana + "ズ"
        }
    }

    private fun appendIng(katakana: String): String {
        return when {
            katakana.endsWith("ト") -> katakana.dropLast(1) + "ティング"
            katakana.endsWith("ド") -> katakana.dropLast(1) + "ディング"
            katakana.endsWith("ク") -> katakana.dropLast(1) + "キング"
            katakana.endsWith("グ") -> katakana.dropLast(1) + "ギング"
            katakana.endsWith("プ") -> katakana.dropLast(1) + "ピング"
            katakana.endsWith("ブ") -> katakana.dropLast(1) + "ビング"
            katakana.endsWith("ム") -> katakana.dropLast(1) + "ミング"
            katakana.endsWith("ン") -> katakana + "ニング"
            katakana.endsWith("ル") -> katakana.dropLast(1) + "リング"
            katakana.endsWith("ス") -> katakana.dropLast(1) + "シング"
            else -> katakana + "イング"
        }
    }

    private fun appendEd(katakana: String, stemLower: String): String {
        return when {
            katakana.endsWith("ト") -> katakana.dropLast(1) + "テッド"
            katakana.endsWith("ド") -> katakana.dropLast(1) + "デッド"
            stemLower.endsWith("k") || stemLower.endsWith("p") || stemLower.endsWith("s") -> katakana + "ト"
            else -> katakana + "ド"
        }
    }

    private fun spellAcronym(upper: String): String {
        val sb = StringBuilder(upper.length * 4)
        for (ch in upper) {
            sb.append(LETTER_READINGS[ch] ?: ch.toString())
        }
        return sb.toString()
    }

    /**
     * Lightweight rule-based English phonics -> Katakana fallback for unknown words.
     * Guarantees no raw ASCII English word leaks into Japanese LFM3 synthesis.
     */
    internal fun phonicsFallback(rawLower: String): String {
        if (rawLower.isEmpty()) return ""
        val word = rawLower.lowercase(Locale.ROOT)
        val sb = StringBuilder(word.length * 2)
        var i = 0
        val n = word.length

        while (i < n) {
            // Word-end suffixes
            val rem = word.substring(i)
            when {
                rem == "tion" || rem == "sion" -> { sb.append("ション"); break }
                rem == "ture" -> { sb.append("チャー"); break }
                rem == "ment" -> { sb.append("メント"); break }
                rem == "ness" -> { sb.append("ネス"); break }
                rem == "able" -> { sb.append("エイブル"); break }
                rem == "ible" -> { sb.append("イブル"); break }
                rem == "less" -> { sb.append("レス"); break }
                rem == "ful" -> { sb.append("フル"); break }
                rem == "ing" -> { sb.append("イング"); break }
                rem == "ght" -> { sb.append("ト"); break }
                rem == "ck" -> { sb.append("ック"); break }
                rem == "le" && i > 0 -> { sb.append("ル"); break }
                rem == "er" && i > 0 -> { sb.append("アー"); break }
                rem == "or" && i > 0 -> { sb.append("オー"); break }
                rem == "ly" && i > 0 -> { sb.append("リー"); break }
                rem == "ty" && i > 0 -> { sb.append("ティー"); break }
                rem == "ry" && i > 0 -> { sb.append("リー"); break }
                rem == "cy" && i > 0 -> { sb.append("シー"); break }
                rem == "y" && i > 1 -> { sb.append("イー"); break }
                rem == "e" && i > 1 && word[i - 1] !in "aeiou" -> { break } // silent trailing 'e'
            }

            // Multi-letter patterns
            val matchedMulti = matchPhonicsPrefix(word, i)
            if (matchedMulti != null) {
                sb.append(matchedMulti.first)
                i += matchedMulti.second
                continue
            }

            val c = word[i]
            val next = if (i + 1 < n) word[i + 1] else '\u0000'

            // Double consonant -> small tsu (except nn/mm/ll/rr)
            if (c == next && c !in "aeiou") {
                if (c in "ptkcsfgbd") {
                    sb.append('ッ')
                }
                i++
                continue
            }

            // Consonant + vowel
            if (c !in "aeiou" && next in "aeiou") {
                val cv = mapConsonantVowel(c, next)
                if (cv != null) {
                    sb.append(cv)
                    i += 2
                    continue
                }
            }

            // Single vowel or standalone consonant
            sb.append(
                when (c) {
                    'a' -> "ア"
                    'i' -> "イ"
                    'u' -> "ウ"
                    'e' -> "エ"
                    'o' -> "オ"
                    'y' -> "イ"
                    'b' -> "ブ"
                    'c' -> if (next in "eiy") "ス" else "ク"
                    'd' -> "ド"
                    'f' -> "フ"
                    'g' -> "グ"
                    'h' -> if (i + 1 < n) "" else "フ"
                    'j' -> "ジ"
                    'k' -> "ク"
                    'l' -> "ル"
                    'm' -> "ム"
                    'n' -> "ン"
                    'p' -> "プ"
                    'q' -> "ク"
                    'r' -> "ル"
                    's' -> "ス"
                    't' -> "ト"
                    'v' -> "ブ"
                    'w' -> "ウ"
                    'x' -> "クス"
                    'z' -> "ズ"
                    else -> c.toString()
                },
            )
            i++
        }
        return sb.toString().replace("ーー", "ー")
    }

    private fun matchPhonicsPrefix(word: String, idx: Int): Pair<String, Int>? {
        val rem = word.substring(idx)
        return when {
            rem.startsWith("igh") -> "アイ" to 3
            rem.startsWith("tch") -> "ッチ" to 3
            rem.startsWith("sch") -> "スク" to 3
            rem.startsWith("chr") -> "クル" to 3
            rem.startsWith("sha") -> "シャ" to 3
            rem.startsWith("shi") -> "シ" to 3
            rem.startsWith("shu") -> "シュ" to 3
            rem.startsWith("she") -> "シェ" to 3
            rem.startsWith("sho") -> "ショ" to 3
            rem.startsWith("cha") -> "チャ" to 3
            rem.startsWith("chi") -> "チ" to 3
            rem.startsWith("chu") -> "チュ" to 3
            rem.startsWith("che") -> "チェ" to 3
            rem.startsWith("cho") -> "チョ" to 3
            rem.startsWith("tha") -> "ザ" to 3
            rem.startsWith("thi") -> "シ" to 3
            rem.startsWith("thu") -> "サ" to 3
            rem.startsWith("the") -> "ゼ" to 3
            rem.startsWith("tho") -> "ソ" to 3
            rem.startsWith("pha") -> "ファ" to 3
            rem.startsWith("phi") -> "フィ" to 3
            rem.startsWith("phu") -> "フ" to 3
            rem.startsWith("phe") -> "フェ" to 3
            rem.startsWith("pho") -> "フォ" to 3
            rem.startsWith("qua") -> "クワ" to 3
            rem.startsWith("qui") -> "クイ" to 3
            rem.startsWith("que") -> "クエ" to 3
            rem.startsWith("quo") -> "クオ" to 3
            rem.startsWith("wha") -> "ホワ" to 3
            rem.startsWith("whi") -> "ウィ" to 3
            rem.startsWith("whe") -> "ウェ" to 3
            rem.startsWith("who") -> "フー" to 3
            rem.startsWith("sh") -> "シュ" to 2
            rem.startsWith("ch") -> "チ" to 2
            rem.startsWith("th") -> "ス" to 2
            rem.startsWith("ph") -> "フ" to 2
            rem.startsWith("ck") -> "ック" to 2
            rem.startsWith("ng") -> "ング" to 2
            rem.startsWith("kn") -> "ン" to 2
            rem.startsWith("wr") -> "ル" to 2
            rem.startsWith("qu") -> "ク" to 2
            rem.startsWith("wh") -> "ウ" to 2
            rem.startsWith("ee") -> "イー" to 2
            rem.startsWith("ea") -> "イー" to 2
            rem.startsWith("oo") -> "ウー" to 2
            rem.startsWith("ai") -> "エイ" to 2
            rem.startsWith("ay") -> "エイ" to 2
            rem.startsWith("au") -> "オー" to 2
            rem.startsWith("aw") -> "オー" to 2
            rem.startsWith("ou") -> "アウ" to 2
            rem.startsWith("ow") -> "オウ" to 2
            rem.startsWith("oi") -> "オイ" to 2
            rem.startsWith("oy") -> "オイ" to 2
            rem.startsWith("ie") -> "イー" to 2
            rem.startsWith("ei") -> "エイ" to 2
            rem.startsWith("oa") -> "オー" to 2
            rem.startsWith("ar") && (idx + 2 >= word.length || word[idx + 2] !in "aeiou") -> "アー" to 2
            rem.startsWith("er") && (idx + 2 >= word.length || word[idx + 2] !in "aeiou") -> "アー" to 2
            rem.startsWith("ir") && (idx + 2 >= word.length || word[idx + 2] !in "aeiou") -> "アー" to 2
            rem.startsWith("ur") && (idx + 2 >= word.length || word[idx + 2] !in "aeiou") -> "アー" to 2
            rem.startsWith("or") && (idx + 2 >= word.length || word[idx + 2] !in "aeiou") -> "オー" to 2
            else -> null
        }
    }

    private fun mapConsonantVowel(c: Char, v: Char): String? = when (c) {
        'k', 'c' -> when (v) {
            'a' -> "カ"
            'i' -> if (c == 'c') "シ" else "キ"
            'u' -> "ク"
            'e' -> if (c == 'c') "セ" else "ケ"
            'o' -> "コ"
            else -> null
        }
        'g' -> when (v) { 'a' -> "ガ"; 'i' -> "ギ"; 'u' -> "グ"; 'e' -> "ゲ"; 'o' -> "ゴ"; else -> null }
        's' -> when (v) { 'a' -> "サ"; 'i' -> "シ"; 'u' -> "ス"; 'e' -> "セ"; 'o' -> "ソ"; else -> null }
        'z' -> when (v) { 'a' -> "ザ"; 'i' -> "ジ"; 'u' -> "ズ"; 'e' -> "ゼ"; 'o' -> "ゾ"; else -> null }
        't' -> when (v) { 'a' -> "タ"; 'i' -> "ティ"; 'u' -> "トゥ"; 'e' -> "テ"; 'o' -> "ト"; else -> null }
        'd' -> when (v) { 'a' -> "ダ"; 'i' -> "ディ"; 'u' -> "ドゥ"; 'e' -> "デ"; 'o' -> "ド"; else -> null }
        'n' -> when (v) { 'a' -> "ナ"; 'i' -> "ニ"; 'u' -> "ヌ"; 'e' -> "ネ"; 'o' -> "ノ"; else -> null }
        'h' -> when (v) { 'a' -> "ハ"; 'i' -> "ヒ"; 'u' -> "フ"; 'e' -> "ヘ"; 'o' -> "ホ"; else -> null }
        'f' -> when (v) { 'a' -> "ファ"; 'i' -> "フィ"; 'u' -> "フ"; 'e' -> "フェ"; 'o' -> "フォ"; else -> null }
        'b' -> when (v) { 'a' -> "バ"; 'i' -> "ビ"; 'u' -> "ブ"; 'e' -> "ベ"; 'o' -> "ボ"; else -> null }
        'p' -> when (v) { 'a' -> "パ"; 'i' -> "ピ"; 'u' -> "プ"; 'e' -> "ペ"; 'o' -> "ポ"; else -> null }
        'm' -> when (v) { 'a' -> "マ"; 'i' -> "ミ"; 'u' -> "ム"; 'e' -> "メ"; 'o' -> "モ"; else -> null }
        'y' -> when (v) { 'a' -> "ヤ"; 'i' -> "イ"; 'u' -> "ユ"; 'e' -> "イェ"; 'o' -> "ヨ"; else -> null }
        'r', 'l' -> when (v) { 'a' -> "ラ"; 'i' -> "リ"; 'u' -> "ル"; 'e' -> "レ"; 'o' -> "ロ"; else -> null }
        'w' -> when (v) { 'a' -> "ワ"; 'i' -> "ウィ"; 'u' -> "ウ"; 'e' -> "ウェ"; 'o' -> "ウォ"; else -> null }
        'v' -> when (v) { 'a' -> "ヴァ"; 'i' -> "ヴィ"; 'u' -> "ヴ"; 'e' -> "ヴェ"; 'o' -> "ヴォ"; else -> null }
        'j' -> when (v) { 'a' -> "ジャ"; 'i' -> "ジ"; 'u' -> "ジュ"; 'e' -> "ジェ"; 'o' -> "ジョ"; else -> null }
        else -> null
    }

    private fun containsLatinLetter(s: String): Boolean {
        for (ch in s) {
            if (ch in 'A'..'Z' || ch in 'a'..'z' || ch in 'Ａ'..'Ｚ' || ch in 'ａ'..'ｚ') return true
        }
        return false
    }

    private fun normalizeFullWidthLatin(s: String): String {
        val sb = StringBuilder(s.length)
        for (ch in s) {
            val mapped = when (ch) {
                in 'Ａ'..'Ｚ' -> ('A'.code + (ch.code - 'Ａ'.code)).toChar()
                in 'ａ'..'ｚ' -> ('a'.code + (ch.code - 'ａ'.code)).toChar()
                else -> ch
            }
            sb.append(mapped)
        }
        return sb.toString()
    }

    private val LETTER_READINGS: Map<Char, String> = mapOf(
        'A' to "エー", 'B' to "ビー", 'C' to "シー", 'D' to "ディー", 'E' to "イー",
        'F' to "エフ", 'G' to "ジー", 'H' to "エイチ", 'I' to "アイ", 'J' to "ジェー",
        'K' to "ケー", 'L' to "エル", 'M' to "エム", 'N' to "エヌ", 'O' to "オー",
        'P' to "ピー", 'Q' to "キュー", 'R' to "アール", 'S' to "エス", 'T' to "ティー",
        'U' to "ユー", 'V' to "ブイ", 'W' to "ダブリュー", 'X' to "エックス",
        'Y' to "ワイ", 'Z' to "ゼット",
    )

    private val CONTRACTIONS: Map<String, String> = mapOf(
        "i'm" to "アイム",
        "you're" to "ユアー",
        "we're" to "ウィアー",
        "they're" to "ゼアー",
        "he's" to "ヒーズ",
        "she's" to "シーズ",
        "it's" to "イッツ",
        "that's" to "ザッツ",
        "what's" to "ワッツ",
        "let's" to "レッツ",
        "don't" to "ドント",
        "doesn't" to "ダズント",
        "didn't" to "ディドゥント",
        "can't" to "キャント",
        "won't" to "ウォント",
        "isn't" to "イズント",
        "aren't" to "アーント",
        "i'll" to "アイル",
        "you'll" to "ユール",
        "i've" to "アイブ",
        "you've" to "ユーブ",
    )

    private val CASE_SENSITIVE_ACRONYMS: Map<String, String> = mapOf(
        "IT" to "アイティー",
        "US" to "ユーエス",
        "UK" to "ユーケー",
        "PC" to "ピーシー",
        "TV" to "ティーブイ",
        "VR" to "ブイアール",
        "AR" to "エーアール",
        "XR" to "エックスアール",
        "PR" to "ピーアール",
        "CM" to "シーエム",
        "AM" to "エーエム",
        "PM" to "ピーエム",
    )

    private fun compileMultiWordPattern(src: String): Regex {
        val body = src.split(' ').joinToString("[ \\t　]+") { Regex.escape(it) }
        val prefix = if (src.firstOrNull()?.isLetterOrDigit() == true) "(?<![A-Za-z0-9])" else ""
        val suffix = if (src.lastOrNull()?.isLetterOrDigit() == true) "(?![A-Za-z0-9])" else ""
        return Regex("$prefix$body$suffix", RegexOption.IGNORE_CASE)
    }

    private val MULTI_WORD_PATTERNS: List<Pair<Regex, String>> = listOf(
        "Thank you" to "サンキュー",
        "Good morning" to "グッドモーニング",
        "Good night" to "グッドナイト",
        "Good job" to "グッドジョブ",
        "Good catch" to "グッドキャッチ",
        "Wi-Fi" to "ワイファイ",
        "USB-C" to "ユーエスビーシー",
        "Type-C" to "タイプシー",
        "Real-time" to "リアルタイム",
        "On-device" to "オンデバイス",
        "End-to-end" to "エンドツーエンド",
        "Text-to-Speech" to "テキストトゥースピーチ",
        "Speech-to-Speech" to "スピーチトゥースピーチ",
        "Galaxy S26 Ultra" to "ギャラクシー エス26 ウルトラ",
        "Galaxy S25 Ultra" to "ギャラクシー エス25 ウルトラ",
        "MacBook Air" to "マックブック エアー",
        "MacBook Pro" to "マックブック プロ",
        "iPad Air" to "アイパッド エアー",
        "iPad Pro" to "アイパッド プロ",
        "Apple Watch" to "アップルウォッチ",
        "AirPods Pro" to "エアポッズ プロ",
        "Visual Studio Code" to "ビジュアルスタジオコード",
        "VS Code" to "ブイエスコード",
        "GitHub Copilot" to "ギットハブ コパイロット",
        "GitHub Actions" to "ギットハブ アクションズ",
        "Unreal Engine" to "アンリアルエンジン",
        "Unity Editor" to "ユニティ エディター",
        "Open JTalk" to "オープンジェートーク",
        "NeuTTS Mini 1" to "ニューティーティーエス ミニ 1",
        "NeuTTS Mini" to "ニューティーティーエス ミニ",
        "Android Studio" to "アンドロイドスタジオ",
        "Google Pixel" to "グーグル ピクセル",
        "Google Maps" to "グーグルマップ",
        "Google Drive" to "グーグルドライブ",
        "Google Cloud" to "グーグルクラウド",
        "Google Play" to "グーグルプレイ",
        "App Store" to "アップストア",
        "Nintendo Switch" to "ニンテンドースイッチ",
        "Amazon Prime" to "アマゾンプライム",
        "YouTube Music" to "ユーチューブ ミュージック",
        "Pull Request" to "プルリクエスト",
        "ChatGPT Plus" to "チャットジーピーティー プラス",
        "Claude Code" to "クロード コード",
        "GPT-4o" to "ジーピーティー4オー",
        "Next.js" to "ネクストジェーエス",
        "Node.js" to "ノードジェーエス",
        "Vue.js" to "ビュージェーエス",
        "React.js" to "リアクトジェーエス",
        "C++" to "シープラスプラス",
        "C#" to "シーシャープ",
        "Irodori-TTS" to "イロドリティーティーエス",
        "Qwen3-TTS" to "キューウェン3ティーティーエス",
        "LFM3-Audio-2B" to "エルエフエム3 オーディオ 2ビー",
        "LFM3-Audio" to "エルエフエム3 オーディオ",
        "Seed-VC" to "シードブイシー",
        "NeuTTS" to "ニューティーティーエス",
        "OpenAI" to "オープンエーアイ",
        "ChatGPT" to "チャットジーピーティー",
        "llama.cpp" to "ラマシーピーピー",
        "ONNX Runtime" to "オニキスランタイム",
    ).sortedByDescending { it.first.length }.map { (src, dst) ->
        compileMultiWordPattern(src) to dst
    }

    /**
     * Curated supplement covering ultra-common short English words & modern AI / Android /
     * audio engineering terms that may be absent from or differently styled in `en_katakana_words.tsv`.
     */
    private val SUPPLEMENT_WORDS: Map<String, String> = mapOf(
        // High-frequency function & everyday words
        "the" to "ザ", "a" to "ア", "an" to "アン", "and" to "アンド", "or" to "オア",
        "of" to "オブ", "to" to "トゥー", "in" to "イン", "on" to "オン", "at" to "アット",
        "by" to "バイ", "for" to "フォー", "from" to "フロム", "with" to "ウィズ", "without" to "ウィズアウト",
        "is" to "イズ", "are" to "アー", "was" to "ワズ", "were" to "ワー", "be" to "ビー",
        "not" to "ノット", "no" to "ノー", "yes" to "イエス", "ok" to "オーケー", "okay" to "オーケー",
        "ng" to "エヌジー", "vs" to "ブイエス", "etc" to "エトセトラ",
        "i" to "アイ", "you" to "ユー", "your" to "ユア", "my" to "マイ", "we" to "ウィー",
        "he" to "ヒー", "she" to "シー", "it" to "イット", "they" to "ゼイ", "this" to "ディス",
        "that" to "ザット", "here" to "ヒア", "there" to "ゼア", "hi" to "ハイ", "hey" to "ヘイ",
        "bye" to "バイ", "off" to "オフ", "out" to "アウト", "up" to "アップ", "down" to "ダウン",
        "new" to "ニュー", "old" to "オールド", "good" to "グッド", "bad" to "バッド", "nice" to "ナイス",
        "big" to "ビッグ", "hot" to "ホット", "top" to "トップ", "low" to "ロー", "high" to "ハイ",
        "fast" to "ファースト", "slow" to "スロー", "full" to "フル", "auto" to "オート",
        "pro" to "プロ", "max" to "マックス", "mini" to "ミニ", "plus" to "プラス", "air" to "エアー",
        "ultra" to "ウルトラ", "lite" to "ライト", "beta" to "ベータ", "alpha" to "アルファ",
        "map" to "マップ", "web" to "ウェブ", "app" to "アプリ", "apps" to "アプリ",
        "sync" to "シンク", "mode" to "モード", "live" to "ライブ", "raw" to "ロー",
        "run" to "ラン", "set" to "セット", "get" to "ゲット", "log" to "ログ", "bug" to "バグ",
        "fix" to "フィックス", "tag" to "タグ", "key" to "キー", "tab" to "タブ", "bar" to "バー",
        "box" to "ボックス", "job" to "ジョブ", "car" to "カー", "bus" to "バス", "day" to "デイ",
        "way" to "ウェイ", "man" to "マン", "one" to "ワン", "two" to "ツー", "three" to "スリー",
        "four" to "フォー", "five" to "ファイブ", "six" to "シックス", "seven" to "セブン",
        "eight" to "エイト", "nine" to "ナイン", "ten" to "テン", "zero" to "ゼロ",

        // Modern AI, TTS, Mobile, and Dev terminology
        "claude" to "クロード",
        "gemini" to "ジェミニ",
        "gemma" to "ジェマ",
        "chatgpt" to "チャットジーピーティー",
        "openai" to "オープンエーアイ",
        "deepseek" to "ディープシーク",
        "anthropic" to "アンソロピック",
        "liquid" to "リキッド",
        "liquidcodec" to "リキッドコーデック",
        "lfm" to "エルエフエム",
        "llama" to "ラマ",
        "qwen" to "キューウェン",
        "irodori" to "イロドリ",
        "phonon" to "フォノン",
        "neutts" to "ニューティーティーエス",
        "chibi" to "チビ",
        "zonos" to "ゾノス",
        "whisper" to "ウィスパー",
        "prompt" to "プロンプト",
        "prompts" to "プロンプト",
        "agent" to "エージェント",
        "agents" to "エージェント",
        "copilot" to "コパイロット",
        "antigravity" to "アンチグラビティ",
        "smartphone" to "スマートフォン",
        "smartphones" to "スマートフォン",
        "smartwatch" to "スマートウォッチ",
        "wearable" to "ウェアラブル",
        "galaxy" to "ギャラクシー",
        "pixel" to "ピクセル",
        "iphone" to "アイフォン",
        "ipad" to "アイパッド",
        "macbook" to "マックブック",
        "macos" to "マックオーエス",
        "ios" to "アイオーエス",
        "android" to "アンドロイド",
        "windows" to "ウィンドウズ",
        "linux" to "リナックス",
        "snapdragon" to "スナップドラゴン",
        "adreno" to "アドレノ",
        "hexagon" to "ヘキサゴン",
        "qualcomm" to "クアルコム",
        "nvidia" to "エヌビディア",
        "cuda" to "クーダ",
        "opencl" to "オープンシーエル",
        "vulkan" to "バルカン",
        "onnx" to "オニキス",
        "gguf" to "ジージーユーエフ",
        "ggml" to "ジージーエムエル",
        "mnn" to "エムエヌエヌ",
        "qnn" to "キューエヌエヌ",
        "htp" to "エイチティーピー",
        "npu" to "エヌピーユー",
        "gpu" to "ジーピーユー",
        "cpu" to "シーピーユー",
        "tts" to "ティーティーエス",
        "asr" to "エーエスアール",
        "llm" to "エルエルエム",
        "mcp" to "エムシーピー",
        "rag" to "ラグ",
        "gpt" to "ジーピーティー",
        "api" to "エーピーアイ",
        "sdk" to "エスディーケー",
        "apk" to "エーピーケー",
        "ndk" to "エヌディーケー",
        "jni" to "ジェイエヌアイ",
        "adb" to "エーディービー",
        "usb" to "ユーエスビー",
        "url" to "ユーアールエル",
        "uri" to "ユーアールアイ",
        "wifi" to "ワイファイ",
        "gps" to "ジーピーエス",
        "nfc" to "エヌエフシー",
        "qr" to "キューアール",
        "pdf" to "ピーディーエフ",
        "csv" to "シーエスブイ",
        "tsv" to "ティーエスブイ",
        "json" to "ジェイソン",
        "yaml" to "ヤムル",
        "html" to "エイチティーエムエル",
        "css" to "シーエスエス",
        "sql" to "エスキューエル",
        "ssh" to "エスエスエイチ",
        "vpn" to "ブイピーエヌ",
        "dns" to "ディーエヌエス",
        "http" to "エイチティーティーピー",
        "https" to "エイチティーティーピーエス",
        "websocket" to "ウェブソケット",
        "kotlin" to "コトリン",
        "gradle" to "グレードル",
        "docker" to "ドッカー",
        "kubernetes" to "クバネティス",
        "github" to "ギットハブ",
        "git" to "ギット",
        "unity" to "ユニティ",
        "godot" to "ゴドー",
        "line" to "ライン",
        "notion" to "ノーション",
        "cursor" to "カーソル",
        "vscode" to "ブイエスコード",
        "xcode" to "エックスコード",
        "ollama" to "オラマ",
        "pytorch" to "パイトーチ",
        "tensorflow" to "テンソルフロー",
        "huggingface" to "ハギングフェイス",
        "perplexity" to "パープレキシティ",
        "grok" to "グロック",
        "sora" to "ソラ",
        "firebase" to "ファイアベース",
        "supabase" to "スーパベース",
        "vercel" to "バーセル",
        "golang" to "ゴーラング",
        "nextjs" to "ネクストジェーエス",
        "ipados" to "アイパッドオーエス",
        "watchos" to "ウォッチオーエス",
        "visionos" to "ビジョンオーエス",
        "openjtalk" to "オープンジェートーク",
        "js" to "ジェーエス",
        "ts" to "ティーエス",
        "sns" to "エスエヌエス",
        "aws" to "エーダブリューエス",
        "gcp" to "ジーシーピー",
        "cli" to "シーエルアイ",
        "gui" to "ジーユーアイ",
        "ide" to "アイディーイー",
        "stt" to "エスティーティー",
        "ssd" to "エスエスディー",
        "hdd" to "エイチディーディー",
        "hdmi" to "エイチディーエムアイ",
        "oled" to "オーエルイーディー",
        "sim" to "シム",
        "esim" to "イーシム",
        "ram" to "ラム",
        "rom" to "ロム",
        "iot" to "アイオーティー",
        "saas" to "サース",
        "ttfa" to "ティーティーエフエー",
        "rtf" to "アールティーエフ",
        "pcm" to "ピーシーエム",
        "wav" to "ワブ",
        "mp3" to "エムピースリー",
        "wasm" to "ワズム",
        "ai" to "エーアイ",
        "os" to "オーエス",
        "ui" to "ユーアイ",
        "ux" to "ユーエックス",
        "id" to "アイディー",
        "ip" to "アイピー",
        "it" to "イット",
        "int8" to "イント8",
        "int4" to "イント4",
        "fp16" to "エフピー16",
        "fp32" to "エフピー32",
        "bf16" to "ビーエフ16",
        "khz" to "キロヘルツ",
        "mhz" to "メガヘルツ",
        "ghz" to "ギガヘルツ",
        "hz" to "ヘルツ",
        "ms" to "ミリ秒",
        "gb" to "ギガバイト",
        "mb" to "メガバイト",
        "kb" to "キロバイト",
        "tb" to "テラバイト",
    )
}
