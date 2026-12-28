package com.wearai.localtts.server.engine

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import java.util.Locale

@Serializable
data class SerifuVoiceSpec(
    val index: Int,
    val name: String,
    val ja: String,
    val note: String = "",
    val default: Boolean = false,
) {
    val id: String get() = name
    val displayName: String get() = "$ja ($name)"
}

@Serializable
data class SerifuConfig(
    val format: Int = 1,
    val model: String = "v4",
    @SerialName("sample_rate") val sampleRate: Int = 24_000,
    @SerialName("samples_per_frame") val samplesPerFrame: Int = 960,
    @SerialName("frames_per_second") val framesPerSecond: Int = 25,
    @SerialName("latent_size") val latentSize: Int = 32,
    val steps: Int = 4,
    val gain: Float = 0.7f,
    val limit: Float = 0.98f,
    @SerialName("haqumei_version") val haqumeiVersion: String = "0.12.4",
    val voices: List<SerifuVoiceSpec> = SerifuFrontend.DEFAULT_VOICES,
    val symbols: List<String> = SerifuFrontend.SYMBOLS,
    val punctuation: Map<String, String> = SerifuFrontend.PUNCT,
    val kana: Map<String, String> = SerifuFrontend.DEFAULT_KANA_MAP,
)

class SerifuFrontendException(message: String) : IllegalArgumentException(message)

data class SerifuMora(
    val phonemes: List<String>,
    val wordEnd: Boolean = false,
)

data class SerifuPhrase(
    val moras: List<SerifuMora>,
    val accent: Int? = 0,
    val mark: String? = null,
)

data class SerifuModelInput(
    val symbols: LongArray,
    val position: LongArray,
    val drop: LongArray,
    val boundary: LongArray,
    val fall: LongArray,
    val mora: IntArray,
) {
    val length: Int get() = symbols.size

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SerifuModelInput) return false
        return symbols.contentEquals(other.symbols) &&
            position.contentEquals(other.position) &&
            drop.contentEquals(other.drop) &&
            boundary.contentEquals(other.boundary) &&
            fall.contentEquals(other.fall) &&
            mora.contentEquals(other.mora)
    }

    override fun hashCode(): Int {
        var result = symbols.contentHashCode()
        result = 31 * result + position.contentHashCode()
        result = 31 * result + drop.contentHashCode()
        result = 31 * result + boundary.contentHashCode()
        result = 31 * result + fall.contentHashCode()
        result = 31 * result + mora.contentHashCode()
        return result
    }
}

/**
 * Explicit word/reading/accent markup parsed from `[表記|読み|アクセント]` or
 * `[表記|読み|アクセント|助詞]` (matching `erlidev/serifu-tts` `Voice.word()`).
 */
data class SerifuExplicitWordSpec(
    val spelling: String,
    val reading: String,
    val accent: Int?,
    val particle: String? = null,
)

/**
 * Pure-Kotlin port of `erlidev/serifu-tts` `reference/frontend.py` and `Voice.kana()` / `Voice.word()`,
 * extended with Android-friendly Japanese G2P adapters (Google Mecari / `chibi-yomi` accented katakana,
 * explicit `[漢字|よみ|アクセント(|助詞)]` markup, raw `serifu:` phoneme strings, and optional
 * JMdict `models/reading.json` dictionary fallback).
 */
object SerifuFrontend {

    const val SERIFU_PHONEME_PREFIX = "serifu:"

    const val DROP_NO = 0L
    const val DROP_YES = 1L
    const val DROP_UNKNOWN = 2L

    const val B_NONE = 0L
    const val B_WORD = 1L
    const val B_PHRASE = 2L
    const val B_PAUSE = 3L
    const val B_END = 4L

    val VOWELS: Set<String> = setOf("a", "i", "u", "e", "o", "A", "I", "U", "E", "O")
    val MORAIC: Set<String> = VOWELS + setOf("N", "cl", ":")
    val MARKS: List<String> = listOf(",", ".", "?", "!")

    val CONSONANTS: List<String> = listOf(
        "b", "by", "ch", "d", "dy", "f", "fy", "g", "gw", "gy",
        "h", "hy", "j", "k", "kw", "ky", "m", "my", "n", "ny",
        "p", "py", "r", "ry", "s", "sh", "t", "ts", "ty", "v", "w", "y", "z",
    )

    // Index 0 is padding. Order matches config.json and frontend.py verbatim.
    val SYMBOLS: List<String> = buildList {
        add("<pad>")
        addAll(MARKS)
        add("N")
        add("cl")
        add(":")
        addAll(VOWELS.sorted())
        addAll(CONSONANTS)
    }

    val SYMBOL_ID: Map<String, Int> = SYMBOLS.withIndex().associate { (i, s) -> s to i }

    val PUNCT: Map<String, String> = mapOf(
        "、" to ",",
        "," to ",",
        "，" to ",",
        "…" to ",",
        "‥" to ",",
        "・" to ",",
        "—" to ",",
        "―" to ",",
        "。" to ".",
        "." to ".",
        "．" to ".",
        "?" to "?",
        "？" to "?",
        "!" to "!",
        "！" to "!",
    )

    private val SMALL_KANA: Set<Char> = setOf('ャ', 'ュ', 'ョ', 'ァ', 'ィ', 'ゥ', 'ェ', 'ォ', 'ヮ')
    private val IGNORED_DECORATIVE_CHARS: Set<Char> = setOf(
        '「', '」', '『', '』', '（', '）', '(', ')', '【', '】', '〈', '〉', '《', '》',
        '"', '“', '”', '‘', ' ', '\u3000', '\t', '\r', '\n', '〜', '～', '~', '‐', '-',
    )

    val DEFAULT_VOICES: List<SerifuVoiceSpec> = listOf(
        SerifuVoiceSpec(index = 0, name = "Shiori", ja = "栞", note = "soft woman", default = true),
        SerifuVoiceSpec(index = 1, name = "Nagi", ja = "凪", note = "young man", default = false),
        SerifuVoiceSpec(index = 2, name = "Koharu", ja = "小春", note = "young woman", default = false),
        SerifuVoiceSpec(index = 3, name = "Rin", ja = "凛", note = "strong woman", default = false),
        SerifuVoiceSpec(index = 4, name = "Toya", ja = "冬弥", note = "cool man", default = false),
        SerifuVoiceSpec(index = 5, name = "Gen", ja = "玄", note = "deep man", default = false),
    )

    /** Exact `kana` table from `erlidev/serifu-tts/config.json`. */
    val DEFAULT_KANA_MAP: Map<String, String> = linkedMapOf(
        "ア" to "a", "イ" to "i", "ウ" to "u", "ウィ" to "w i", "ウェ" to "w e", "ウォ" to "w o",
        "エ" to "e", "オ" to "o",
        "カ" to "k a", "ガ" to "g a", "キ" to "k i", "キャ" to "ky a", "キュ" to "ky u", "キョ" to "ky o",
        "ギ" to "g i", "ギャ" to "gy a", "ギュ" to "gy u", "ギョ" to "gy o",
        "ク" to "k u", "グ" to "g u", "ケ" to "k e", "ゲ" to "g e", "コ" to "k o", "ゴ" to "g o",
        "サ" to "s a", "ザ" to "z a", "シ" to "sh i", "シェ" to "sh e", "シャ" to "sh a", "シュ" to "sh u", "ショ" to "sh o",
        "ジ" to "j i", "ジェ" to "j e", "ジャ" to "j a", "ジュ" to "j u", "ジョ" to "j o",
        "ス" to "s u", "ズ" to "z u", "セ" to "s e", "ゼ" to "z e", "ソ" to "s o", "ゾ" to "z o",
        "タ" to "t a", "ダ" to "d a", "チ" to "ch i", "チェ" to "ch e", "チャ" to "ch a", "チュ" to "ch u", "チョ" to "ch o",
        "ッ" to "cl", "ツ" to "ts u", "ツァ" to "ts a", "ツェ" to "ts e", "ツォ" to "ts o", "ヅ" to "z u",
        "テ" to "t e", "ティ" to "t i", "デ" to "d e", "ディ" to "d i", "デュ" to "dy u",
        "ト" to "t o", "トゥ" to "t u", "ド" to "d o", "ドゥ" to "d u",
        "ナ" to "n a", "ニ" to "n i", "ニャ" to "ny a", "ニュ" to "ny u", "ニョ" to "ny o",
        "ヌ" to "n u", "ネ" to "n e", "ノ" to "n o",
        "ハ" to "h a", "バ" to "b a", "パ" to "p a",
        "ヒ" to "h i", "ヒャ" to "hy a", "ヒュ" to "hy u", "ヒョ" to "hy o",
        "ビ" to "b i", "ビュ" to "by u", "ビョ" to "by o",
        "ピ" to "p i", "ピュ" to "py u", "ピョ" to "py o",
        "フ" to "f u", "ファ" to "f a", "フィ" to "f i", "フェ" to "f e", "フォ" to "f o", "フュ" to "fy u",
        "ブ" to "b u", "プ" to "p u",
        "ヘ" to "h e", "ベ" to "b e", "ペ" to "p e",
        "ホ" to "h o", "ボ" to "b o", "ポ" to "p o",
        "マ" to "m a", "ミ" to "m i", "ミャ" to "my a", "ミュ" to "my u", "ミョ" to "my o",
        "ム" to "m u", "メ" to "m e", "モ" to "m o",
        "ヤ" to "y a", "ユ" to "y u", "ヨ" to "y o",
        "ラ" to "r a", "リ" to "r i", "リャ" to "ry a", "リュ" to "ry u", "リョ" to "ry o",
        "ル" to "r u", "レ" to "r e", "ロ" to "r o",
        "ワ" to "w a", "ヲ" to "o", "ン" to "N",
        "ヴァ" to "v a", "ヴィ" to "v i", "ヴェ" to "v e",
    )

    /** Extra rare katakana combinations that Mecari/chibi-yomi or user input may emit. */
    private val EXTRA_KANA_MAP: Map<String, String> = mapOf(
        "ヴ" to "v u",
        "ヴォ" to "v o",
        "ヴュ" to "by u",
        "クァ" to "kw a", "クィ" to "kw i", "クェ" to "kw e", "クォ" to "kw o",
        "グァ" to "gw a", "グィ" to "gw i", "グェ" to "gw e", "グォ" to "gw o",
        "ツィ" to "ts i",
        "テュ" to "ty u",
        "イェ" to "y e",
        "スィ" to "s i",
        "ズィ" to "z i",
        "ヂ" to "j i", "ヂャ" to "j a", "ヂュ" to "j u", "ヂョ" to "j o",
        "ビャ" to "by a", "ピャ" to "py a",
        "キェ" to "ky e", "ギェ" to "gy e", "ニェ" to "ny e", "ヒェ" to "hy e", "ビェ" to "by e", "ピェ" to "py e",
        "ミェ" to "my e", "リェ" to "ry e",
        "ヰ" to "i", "ヱ" to "e",
        "ヵ" to "k a", "ヶ" to "k e",
        "ァ" to "a", "ィ" to "i", "ゥ" to "u", "ェ" to "e", "ォ" to "o",
        "ャ" to "y a", "ュ" to "y u", "ョ" to "y o", "ヮ" to "w a",
    )

    private val json = Json { ignoreUnknownKeys = true }

    private val explicitTagRegex = Regex("""\[([^\[\]|]+\|[^\[\]]+)]""")

    fun loadConfig(configFile: File?): SerifuConfig {
        if (configFile == null || !configFile.isFile) return SerifuConfig()
        return runCatching {
            json.decodeFromString<SerifuConfig>(configFile.readText(Charsets.UTF_8))
        }.getOrDefault(SerifuConfig())
    }

    /**
     * Loads the JMdict kanji->katakana reading map from `models/reading.json` (62,424 entries)
     * for zero-dependency fallback when neither Google Mecari nor `chibi-yomi` is installed.
     */
    fun loadReadingDictionary(readingJsonFile: File?): Map<String, String> {
        if (readingJsonFile == null || !readingJsonFile.isFile) return emptyMap()
        return runCatching {
            val root = json.parseToJsonElement(readingJsonFile.readText(Charsets.UTF_8)) as? JsonObject
                ?: return@runCatching emptyMap()
            val readingsObj = root["readings"] as? JsonObject ?: return@runCatching emptyMap()
            val out = HashMap<String, String>(readingsObj.size)
            for ((word, elem) in readingsObj) {
                val arr = elem as? JsonArray ?: continue
                val first = arr.firstOrNull()?.jsonPrimitive?.content?.trim().orEmpty()
                if (word.isNotEmpty() && first.isNotEmpty()) {
                    out[word] = first
                }
            }
            out
        }.getOrDefault(emptyMap())
    }

    fun hiraganaToKatakana(input: String): String {
        val sb = StringBuilder(input.length)
        for (c in input) {
            if (c in '\u3041'..'\u3096') {
                sb.append((c.code + 0x60).toChar())
            } else {
                sb.append(c)
            }
        }
        return sb.toString()
    }

    fun kanaUnits(pron: String): List<String> {
        val units = mutableListOf<String>()
        for (c in pron) {
            if (c == '’' || c == '\'') continue
            if (c in SMALL_KANA && units.isNotEmpty()) {
                units[units.lastIndex] = units.last() + c
            } else {
                units.add(c.toString())
            }
        }
        return units
    }

    /**
     * Exact port of `Voice.kana(kata)` from `reference/serifu_voice.py`:
     * Converts katakana (or hiragana) into a list of phoneme-list moras.
     * `ウ` after `o`/`u`, `イ` after `e`, and `オ` after `o` become long vowel `[":"]`.
     * Half-width `ｳ` stays `["u"]`.
     */
    fun kanaToMoras(
        kana: String,
        kanaTable: Map<String, String> = DEFAULT_KANA_MAP,
        strict: Boolean = true,
    ): List<List<String>> {
        val kata = hiraganaToKatakana(kana)
        val out = mutableListOf<List<String>>()
        for (u in kanaUnits(kata)) {
            val prevVowel = out.lastOrNull()?.lastOrNull()?.lowercase(Locale.ROOT).orEmpty()
            val isLong = u == "ー" ||
                (u == "ウ" && (prevVowel == "o" || prevVowel == "u")) ||
                (u == "イ" && prevVowel == "e") ||
                (u == "オ" && prevVowel == "o")
            if (isLong) {
                if (out.isNotEmpty()) {
                    out.add(listOf(":"))
                }
                continue
            }
            if (u == "ｳ") {
                out.add(listOf("u"))
                continue
            }
            val mapped = kanaTable[u] ?: EXTRA_KANA_MAP[u]
            if (mapped != null) {
                out.add(mapped.split(' '))
                continue
            }
            if (!strict) {
                // Try splitting compound unit into individual characters when lenient
                if (u.length > 1) {
                    for (ch in u) {
                        val sub = kanaTable[ch.toString()] ?: EXTRA_KANA_MAP[ch.toString()]
                        if (sub != null) out.add(sub.split(' '))
                    }
                    continue
                }
                continue
            }
            throw SerifuFrontendException("no sound for '$u'")
        }
        return out
    }

    /** Exact port of `frontend.py: split_moras`. */
    fun splitMoras(phonemes: List<String>): List<List<String>> {
        val out = mutableListOf<List<String>>()
        var cur = mutableListOf<String>()
        for (p in phonemes) {
            if (p !in SYMBOL_ID) {
                throw SerifuFrontendException("unknown phoneme '$p'")
            }
            cur.add(p)
            if (p in MORAIC) {
                out.add(cur)
                cur = mutableListOf()
            }
        }
        if (cur.isNotEmpty()) {
            throw SerifuFrontendException("consonant without a vowel: $phonemes")
        }
        return out
    }

    /** Exact port of `frontend.py: to_string`. */
    fun toString(phrases: List<SerifuPhrase>): String {
        val out = mutableListOf<String>()
        for (i in phrases.indices) {
            val ph = phrases[i]
            if (i > 0 && phrases[i - 1].mark == null) {
                out.add("#")
            }
            if (ph.accent == null) {
                out.add("*")
            }
            for (n in 1..ph.moras.size) {
                val m = ph.moras[n - 1]
                out.addAll(m.phonemes)
                if (ph.accent == n) {
                    out.add("]")
                }
            }
            if (ph.mark != null) {
                out.add(ph.mark)
            }
        }
        return out.joinToString(" ")
    }

    /** Exact port of `frontend.py: from_string`. */
    fun fromString(s: String): List<SerifuPhrase> {
        val phrases = mutableListOf<SerifuPhrase>()
        val toks = mutableListOf<String>()
        var accent: Int? = 0

        fun close(mark: String? = null) {
            if (toks.isEmpty()) {
                throw SerifuFrontendException("empty phrase in '$s'")
            }
            val moras = splitMoras(toks).map { SerifuMora(it) }
            phrases.add(SerifuPhrase(moras = moras, accent = accent, mark = mark))
            toks.clear()
            accent = 0
        }

        val parts = s.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        for (t in parts) {
            when (t) {
                "#" -> close()
                in MARKS -> close(t)
                "*" -> {
                    if (toks.isNotEmpty()) {
                        throw SerifuFrontendException("* must start a phrase")
                    }
                    accent = null
                }
                "]" -> {
                    if (accent != 0) {
                        throw SerifuFrontendException("a phrase has one accent")
                    }
                    val a = splitMoras(toks).size
                    if (a == 0) {
                        throw SerifuFrontendException("] needs a mora before it")
                    }
                    accent = a
                }
                else -> toks.add(t)
            }
        }
        if (toks.isNotEmpty() || accent == null) {
            close()
        }
        return phrases
    }

    /**
     * Exact port of `Voice.word(spelling, reading, accent, particle)` from `reference/serifu_voice.py`.
     * Builds a single-phrase utterance with exact user-specified reading, accent nucleus (0 = flat,
     * n = drop after 1-based mora n, null = unknown), and optional particle (e.g. `"ガ"`).
     */
    fun buildWordPhrase(
        reading: String,
        accent: Int?,
        particle: String? = null,
        mark: String? = ".",
        kanaTable: Map<String, String> = DEFAULT_KANA_MAP,
    ): SerifuPhrase {
        val wordMoras = kanaToMoras(reading, kanaTable = kanaTable, strict = true)
            .map { SerifuMora(it, wordEnd = false) }
            .toMutableList()
        if (wordMoras.isEmpty()) {
            throw SerifuFrontendException("empty reading '$reading'")
        }
        if (!particle.isNullOrBlank()) {
            wordMoras[wordMoras.lastIndex] = wordMoras.last().copy(wordEnd = true)
            val particleMoras = kanaToMoras(particle, kanaTable = kanaTable, strict = true)
                .map { SerifuMora(it, wordEnd = false) }
            wordMoras.addAll(particleMoras)
        }
        if (accent != null && accent !in 0..wordMoras.size) {
            throw SerifuFrontendException("accent $accent in ${wordMoras.size} moras")
        }
        return SerifuPhrase(moras = wordMoras, accent = accent, mark = mark)
    }

    /**
     * Parses explicit word/accent markup:
     *  - `[橋|はし|2]` -> spelling="橋", reading="はし", accent=2
     *  - `[橋|はし|2|が]` -> spelling="橋", reading="はし", accent=2, particle="ガ"
     *  - `[はし|2]` -> spelling="はし", reading="はし", accent=2
     *  - `[はし|2|が]` -> spelling="はし", reading="はし", accent=2, particle="ガ"
     *  - Accent `"*"` or `"?"` -> `accent = null` (unknown)
     */
    fun parseExplicitWordTag(inner: String): SerifuExplicitWordSpec? {
        val parts = inner.split('|').map { it.trim() }
        if (parts.size < 2 || parts.size > 4) return null

        fun parseAccent(raw: String): Pair<Boolean, Int?> {
            if (raw == "*" || raw == "?") return true to null
            val n = raw.toIntOrNull() ?: return false to null
            if (n < 0) return false to null
            return true to n
        }

        // 3 or 4 parts: spelling | reading | accent [| particle]
        if (parts.size >= 3) {
            val (ok3, acc3) = parseAccent(parts[2])
            if (ok3 && parts[1].isNotEmpty()) {
                val particle = parts.getOrNull(3)?.takeIf { it.isNotEmpty() }?.let(::hiraganaToKatakana)
                return SerifuExplicitWordSpec(
                    spelling = parts[0],
                    reading = parts[1],
                    accent = acc3,
                    particle = particle,
                )
            }
            // Also support 3 parts: reading | accent | particle
            val (ok2, acc2) = parseAccent(parts[1])
            if (parts.size == 3 && ok2 && parts[0].isNotEmpty()) {
                val particle = parts[2].takeIf { it.isNotEmpty() }?.let(::hiraganaToKatakana)
                return SerifuExplicitWordSpec(
                    spelling = parts[0],
                    reading = parts[0],
                    accent = acc2,
                    particle = particle,
                )
            }
            return null
        }

        // 2 parts: reading | accent
        val (ok, acc) = parseAccent(parts[1])
        if (!ok || parts[0].isEmpty()) return null
        return SerifuExplicitWordSpec(
            spelling = parts[0],
            reading = parts[0],
            accent = acc,
            particle = null,
        )
    }

    /**
     * Exact port of `frontend.py: to_model(phrases)` plus trailing mark guarantee from `Voice.raw()`.
     */
    fun toModel(
        phrases: List<SerifuPhrase>,
        ensureTerminalMark: Boolean = false,
    ): SerifuModelInput {
        if (phrases.isEmpty()) {
            throw SerifuFrontendException("nothing to say")
        }
        val effective = if (ensureTerminalMark && phrases.last().mark == null) {
            phrases.dropLast(1) + phrases.last().copy(mark = ".")
        } else {
            phrases
        }
        val symbols = mutableListOf<Long>()
        val position = mutableListOf<Long>()
        val drop = mutableListOf<Long>()
        val boundary = mutableListOf<Long>()
        val fall = mutableListOf<Long>()
        val mora = mutableListOf<Int>()

        var k = 0
        for (i in effective.indices) {
            val ph = effective[i]
            val lastPhrase = i == effective.lastIndex
            val finalB = when {
                lastPhrase -> B_END
                ph.mark != null -> B_PAUSE
                else -> B_PHRASE
            }
            for (n in 1..ph.moras.size) {
                val m = ph.moras[n - 1]
                val b = when {
                    n == ph.moras.size -> finalB
                    m.wordEnd -> B_WORD
                    else -> B_NONE
                }
                val d = when {
                    ph.accent == null -> DROP_UNKNOWN
                    ph.accent == n -> DROP_YES
                    else -> DROP_NO
                }
                val f = when {
                    ph.accent == null -> 0L
                    ph.accent == 0 -> 1L
                    n <= ph.accent -> 2L
                    else -> 3L
                }
                for (p in m.phonemes) {
                    val symId = SYMBOL_ID[p]
                        ?: throw SerifuFrontendException("unknown phoneme '$p'")
                    symbols.add(symId.toLong())
                    position.add(n.toLong())
                    drop.add(d)
                    boundary.add(b)
                    fall.add(f)
                    mora.add(k)
                }
                k += 1
            }
            if (ph.mark != null) {
                val markId = SYMBOL_ID[ph.mark]
                    ?: throw SerifuFrontendException("unknown mark '${ph.mark}'")
                symbols.add(markId.toLong())
                position.add(0L)
                drop.add(DROP_NO)
                boundary.add(finalB)
                fall.add(0L)
                mora.add(-1)
            }
        }
        return SerifuModelInput(
            symbols = symbols.toLongArray(),
            position = position.toLongArray(),
            drop = drop.toLongArray(),
            boundary = boundary.toLongArray(),
            fall = fall.toLongArray(),
            mora = mora.toIntArray(),
        )
    }

    /**
     * Converts an accented katakana/hiragana reading string (e.g. from Google Mecari or `chibi-yomi`:
     * `キノウ_ウツクシ'イ/ハナ'ガ/サイタ'ノオ/ミマ'シタ。` or user-entered `はし'が`) into [SerifuPhrase]s.
     *
     * Conventions:
     *  - `'` / `’` / `]` / `↓`: pitch accent drop immediately after the preceding mora
     *  - `/`: accent phrase boundary (`mark = null`)
     *  - `_`: pause boundary (`mark = ","`)
     *  - Japanese/ASCII punctuation in [PUNCT]: closes phrase with mapped mark
     *  - `defaultAccentWhenUnmarked`: `0` when reading came from a pitch-accent predictor (Mecari/yomi
     *    or explicit accented input where absence of `'` means heiban/flat), or `null` (`DROP_UNKNOWN`)
     *    when reading came from a plain kana/dictionary fallback without accent information.
     */
    fun accentedKanaToPhrases(
        reading: String,
        kanaTable: Map<String, String> = DEFAULT_KANA_MAP,
        defaultAccentWhenUnmarked: Int? = 0,
    ): List<SerifuPhrase> {
        val phrases = mutableListOf<SerifuPhrase>()
        val curMoras = mutableListOf<SerifuMora>()
        var curAccent: Int? = defaultAccentWhenUnmarked
        val buf = StringBuilder()

        fun flushBuf() {
            if (buf.isEmpty()) return
            val moras = kanaToMoras(buf.toString(), kanaTable = kanaTable, strict = false)
            for (m in moras) {
                curMoras.add(SerifuMora(m))
            }
            buf.setLength(0)
        }

        fun closePhrase(mark: String?) {
            flushBuf()
            if (curMoras.isEmpty()) {
                if (mark != null && phrases.isNotEmpty()) {
                    val prev = phrases.last()
                    if (prev.mark == null || mark == "?") {
                        phrases[phrases.lastIndex] = prev.copy(mark = mark)
                    }
                }
                return
            }
            val safeAccent = curAccent?.coerceIn(0, curMoras.size)
            phrases.add(SerifuPhrase(moras = curMoras.toList(), accent = safeAccent, mark = mark))
            curMoras.clear()
            curAccent = defaultAccentWhenUnmarked
        }

        for (ch in reading) {
            when {
                ch == '\'' || ch == '’' || ch == ']' || ch == '↓' -> {
                    flushBuf()
                    if (curMoras.isNotEmpty() && (curAccent == null || curAccent == 0)) {
                        curAccent = curMoras.size
                    }
                }
                ch == '/' || ch == '#' -> closePhrase(null)
                ch == '_' -> closePhrase(",")
                ch.toString() in PUNCT -> closePhrase(PUNCT[ch.toString()])
                ch in IGNORED_DECORATIVE_CHARS -> Unit
                ch == 'ー' || ch == 'ｳ' ||
                    (ch in '\u3041'..'\u3096') ||
                    (ch in '\u30A1'..'\u30FA') -> buf.append(ch)
                else -> Unit
            }
        }
        closePhrase(null)
        return phrases
    }

    /**
     * Standalone pure-Kotlin fallback converting plain Japanese text (kanji + kana + punctuation)
     * into [SerifuPhrase]s using the optional JMdict `models/reading.json` dictionary (greedy
     * longest-match). Accent is set to `null` (`DROP_UNKNOWN = 2`) unless explicit accent marks
     * (`'`/`]`/`↓`) appear in the text.
     */
    fun fallbackTextToPhrases(
        text: String,
        readingDict: Map<String, String> = emptyMap(),
        kanaTable: Map<String, String> = DEFAULT_KANA_MAP,
    ): List<SerifuPhrase> {
        val hasExplicitAccentMark = text.any { it == '\'' || it == '’' || it == ']' || it == '↓' }
        val expanded = expandWithReadingDictionary(text, readingDict)
        val defaultAccent = if (hasExplicitAccentMark) 0 else null
        return accentedKanaToPhrases(
            reading = expanded,
            kanaTable = kanaTable,
            defaultAccentWhenUnmarked = defaultAccent,
        )
    }

    /**
     * Replaces kanji spans using greedy longest-match against `readingDict` (`models/reading.json`),
     * leaving kana, punctuation, and explicit accent markers untouched.
     */
    fun expandWithReadingDictionary(
        text: String,
        readingDict: Map<String, String>,
    ): String {
        if (text.isEmpty() || readingDict.isEmpty() || !JapaneseKanaReadingFormatter.containsKanji(text)) {
            return text
        }
        val sb = StringBuilder(text.length * 2)
        var i = 0
        val n = text.length
        while (i < n) {
            val ch = text[i]
            if (JapaneseKanaReadingFormatter.isKanjiChar(ch)) {
                var matchedLen = 0
                var matchedReading: String? = null
                val maxLen = minOf(12, n - i)
                for (len in maxLen downTo 1) {
                    val sub = text.substring(i, i + len)
                    val found = readingDict[sub]
                    if (found != null) {
                        matchedLen = len
                        matchedReading = found
                        break
                    }
                }
                if (matchedReading != null && matchedLen > 0) {
                    sb.append(matchedReading)
                    i += matchedLen
                    continue
                }
            }
            sb.append(ch)
            i += 1
        }
        return sb.toString()
    }

    /**
     * Splits input text into sentence-sized chunks at terminal punctuation (`。`, `！`, `？`, `\n`)
     * while never splitting inside explicit `[...|...]` accent tags or raw `serifu:` phoneme mode.
     */
    fun splitSentences(text: String): List<String> {
        val trimmed = text.trim()
        if (trimmed.isEmpty()) return emptyList()
        if (trimmed.startsWith(SERIFU_PHONEME_PREFIX, ignoreCase = true)) {
            return listOf(trimmed)
        }
        val out = mutableListOf<String>()
        val cur = StringBuilder()
        var bracketDepth = 0
        var i = 0
        while (i < trimmed.length) {
            val ch = trimmed[i]
            if (ch == '[') bracketDepth++
            else if (ch == ']' && bracketDepth > 0) bracketDepth--

            if (bracketDepth == 0 && (ch == '\n' || ch == '\r')) {
                val s = cur.toString().trim()
                if (s.isNotEmpty()) out.add(s)
                cur.setLength(0)
                i++
                continue
            }

            cur.append(ch)
            if (bracketDepth == 0 && (ch == '。' || ch == '！' || ch == '？' || ch == '!' || ch == '?')) {
                // Consume consecutive closing marks like ！？ or 。」
                while (i + 1 < trimmed.length && trimmed[i + 1] in setOf('。', '！', '？', '!', '?', '」', '』', '）', ')')) {
                    i++
                    cur.append(trimmed[i])
                }
                val s = cur.toString().trim()
                if (s.isNotEmpty()) out.add(s)
                cur.setLength(0)
            }
            i++
        }
        val rem = cur.toString().trim()
        if (rem.isNotEmpty()) out.add(rem)
        return out
    }

    /**
     * Converts a single sentence (which may contain raw `serifu:` phoneme syntax, inline explicit
     * `[表記|読み|アクセント(|助詞)]` tags, accented kana, or ordinary Japanese prose) into
     * [SerifuPhrase]s ready for [toModel].
     */
    suspend fun sentenceToPhrases(
        sentence: String,
        kanaTable: Map<String, String> = DEFAULT_KANA_MAP,
        readingDict: Map<String, String> = emptyMap(),
        g2pAccentedReading: (suspend (String) -> String?)? = null,
    ): List<SerifuPhrase> {
        val trimmed = sentence.trim()
        if (trimmed.isEmpty()) return emptyList()

        // Mode A: raw Serifu phoneme notation (`serifu: h a sh i ] g a .`)
        if (trimmed.startsWith(SERIFU_PHONEME_PREFIX, ignoreCase = true)) {
            val body = trimmed.substring(SERIFU_PHONEME_PREFIX.length).trim()
            return if (body.isEmpty()) emptyList() else fromString(body)
        }

        // Mode B: contains one or more explicit `[...|...]` word/accent tags
        val matches = explicitTagRegex.findAll(trimmed).toList()
        val validTags = matches.mapNotNull { m ->
            parseExplicitWordTag(m.groupValues[1])?.let { m to it }
        }
        if (validTags.isNotEmpty()) {
            val phrases = mutableListOf<SerifuPhrase>()
            var cursor = 0
            for ((match, spec) in validTags) {
                if (match.range.first > cursor) {
                    val before = trimmed.substring(cursor, match.range.first)
                    appendProseOrPunctuation(
                        prose = before,
                        target = phrases,
                        kanaTable = kanaTable,
                        readingDict = readingDict,
                        g2pAccentedReading = g2pAccentedReading,
                    )
                }
                phrases.add(
                    buildWordPhrase(
                        reading = spec.reading,
                        accent = spec.accent,
                        particle = spec.particle,
                        mark = null,
                        kanaTable = kanaTable,
                    ),
                )
                cursor = match.range.last + 1
            }
            if (cursor < trimmed.length) {
                val after = trimmed.substring(cursor)
                appendProseOrPunctuation(
                    prose = after,
                    target = phrases,
                    kanaTable = kanaTable,
                    readingDict = readingDict,
                    g2pAccentedReading = g2pAccentedReading,
                )
            }
            return phrases
        }

        // Mode C: ordinary Japanese prose or accented kana
        return convertProseToPhrases(
            prose = trimmed,
            kanaTable = kanaTable,
            readingDict = readingDict,
            g2pAccentedReading = g2pAccentedReading,
        )
    }

    private suspend fun appendProseOrPunctuation(
        prose: String,
        target: MutableList<SerifuPhrase>,
        kanaTable: Map<String, String>,
        readingDict: Map<String, String>,
        g2pAccentedReading: (suspend (String) -> String?)?,
    ) {
        if (prose.isBlank()) return
        // Attach any leading punctuation immediately following a previous explicit tag
        var idx = 0
        while (idx < prose.length) {
            val ch = prose[idx]
            val mapped = PUNCT[ch.toString()]
            if (mapped != null && target.isNotEmpty()) {
                val prev = target.last()
                if (prev.mark == null || mapped == "?") {
                    target[target.lastIndex] = prev.copy(mark = mapped)
                }
                idx++
            } else if (ch in IGNORED_DECORATIVE_CHARS) {
                idx++
            } else {
                break
            }
        }
        val rest = prose.substring(idx).trim()
        if (rest.isNotEmpty()) {
            target.addAll(
                convertProseToPhrases(
                    prose = rest,
                    kanaTable = kanaTable,
                    readingDict = readingDict,
                    g2pAccentedReading = g2pAccentedReading,
                ),
            )
        }
    }

    private suspend fun convertProseToPhrases(
        prose: String,
        kanaTable: Map<String, String>,
        readingDict: Map<String, String>,
        g2pAccentedReading: (suspend (String) -> String?)?,
    ): List<SerifuPhrase> {
        val hasExplicitAccent = prose.any { it == '\'' || it == '’' || it == ']' || it == '↓' }
        val hasKanji = JapaneseKanaReadingFormatter.containsKanji(prose)

        // If the user explicitly placed pitch-accent marks on pure kana (e.g. `はし'が`), honor them directly
        if (hasExplicitAccent && !hasKanji) {
            val direct = accentedKanaToPhrases(prose, kanaTable = kanaTable, defaultAccentWhenUnmarked = 0)
            if (direct.isNotEmpty()) return direct
        }

        // Tier 2: Google Mecari / chibi-yomi accented reading converter
        if (g2pAccentedReading != null) {
            val accented = g2pAccentedReading(prose)
            if (!accented.isNullOrBlank()) {
                val parsed = accentedKanaToPhrases(
                    reading = accented,
                    kanaTable = kanaTable,
                    defaultAccentWhenUnmarked = 0,
                )
                if (parsed.isNotEmpty()) return parsed
            }
        }

        // Tier 3: Standalone JMdict reading.json + pure-Kotlin kana fallback
        return fallbackTextToPhrases(
            text = prose,
            readingDict = readingDict,
            kanaTable = kanaTable,
        )
    }
}
