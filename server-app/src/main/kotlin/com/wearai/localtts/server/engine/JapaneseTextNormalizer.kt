package com.wearai.localtts.server.engine

/**
 * Lightweight Japanese text normalizer for Irodori-TTS on Terminal B.
 *
 * Mirrors `eval-tools/scripts/jp_text_normalizer.py`: converts ASCII numbers + units,
 * currency/time expressions, and common English/technical terms into natural Katakana
 * while preserving Irodori-TTS v5 inline delivery tags such as `[calm, natural]`.
 */
object JapaneseTextNormalizer {

    private val tagSplitRegex = Regex("""(\[[^\[\]]+])""")
    private val timeRegex = Regex("""\b(\d{1,2}):(\d{2})\b""")
    private val percentRegex = Regex("""(\d+(?:\.\d+)?)\s?%""")
    private val tempRegex = Regex("""(-?\d+(?:\.\d+)?)\s?(?:℃|°C)""")
    private val yenRegex = Regex("""[¥￥]\s?(\d[\d,]*)""")
    private val usdRegex = Regex("""\$\s?(\d[\d,]*(?:\.\d+)?)""")
    private val unitRegex = Regex(
        """(\d+(?:\.\d+)?)\s?(kHz|MHz|GHz|Hz|ms|GB|MB|KB|TB|km|cm|mm|kg|mg|mL|L)\b""",
        RegexOption.IGNORE_CASE,
    )
    private val multiSpaceRegex = Regex("""[ \t]{2,}""")

    private val unitMap = mapOf(
        "khz" to "キロヘルツ",
        "mhz" to "メガヘルツ",
        "ghz" to "ギガヘルツ",
        "hz" to "ヘルツ",
        "ms" to "ミリ秒",
        "gb" to "ギガバイト",
        "mb" to "メガバイト",
        "kb" to "キロバイト",
        "tb" to "テラバイト",
        "km" to "キロメートル",
        "cm" to "センチメートル",
        "mm" to "ミリメートル",
        "kg" to "キログラム",
        "mg" to "ミリグラム",
        "ml" to "ミリリットル",
        "l" to "リットル",
    )

    val defaultGlossary: Map<String, String> = linkedMapOf(
        "Galaxy S26 Ultra" to "ギャラクシー エス26 ウルトラ",
        "Galaxy S25 Ultra" to "ギャラクシー エス25 ウルトラ",
        "Bluetooth headset" to "ブルートゥース ヘッドセット",
        "sync meeting" to "シンク ミーティング",
        "Slide deck" to "スライド デック",
        "Good catch" to "グッド キャッチ",
        "Irodori-TTS" to "イロドリ ティーティーエス",
        "Qwen3-TTS" to "キューウェン3 ティーティーエス",
        "Raw PCM" to "ロー ピーシーエム",
        "WebSocket" to "ウェブソケット",
        "Bluetooth" to "ブルートゥース",
        "Snapdragon" to "スナップドラゴン",
        "Hexagon" to "ヘキサゴン",
        "Android" to "アンドロイド",
        "fallback" to "フォールバック",
        "streaming" to "ストリーミング",
        "headset" to "ヘッドセット",
        "Gemma" to "ジェマ",
        "Gemini" to "ジェミニ",
        "Galaxy" to "ギャラクシー",
        "Ultra" to "ウルトラ",
        "Pixel" to "ピクセル",
        "USB-C" to "ユーエスビー シー",
        "Wi-Fi" to "ワイファイ",
        "RNDIS" to "アールエヌディーアイエス",
        "ONNX" to "オニキス",
        "INT8" to "イント8",
        "INT4" to "イント4",
        "FP16" to "エフピー16",
        "FP32" to "エフピー32",
        "W8A16" to "ダブリュー8 エー16",
        "QNN" to "キューエヌエヌ",
        "HTP" to "エイチティーピー",
        "NPU" to "エヌピーユー",
        "GPU" to "ジーピーユー",
        "CPU" to "シーピーユー",
        "MNN" to "エムエヌエヌ",
        "PCM" to "ピーシーエム",
        "TTS" to "ティーティーエス",
        "LLM" to "エルエルエム",
        "API" to "エーピーアイ",
        "SDK" to "エスディーケー",
        "USB" to "ユーエスビー",
        "URL" to "ユーアールエル",
        "AI" to "エーアイ",
        "OS" to "オーエス",
    )

    private val defaultGlossaryPatterns: List<Pair<Regex, String>> = compileGlossary(defaultGlossary)

    private fun compileGlossary(glossary: Map<String, String>): List<Pair<Regex, String>> {
        return glossary.entries
            .sortedByDescending { it.key.length }
            .map { (src, dst) ->
                val escaped = Regex.escape(src)
                val prefix = if (src.firstOrNull()?.isLetterOrDigit() == true) "(?<![A-Za-z0-9])" else ""
                val suffix = if (src.lastOrNull()?.isLetterOrDigit() == true) "(?![A-Za-z0-9])" else ""
                Regex("$prefix$escaped$suffix", RegexOption.IGNORE_CASE) to dst
            }
    }

    private fun toHalfWidthAscii(input: String): String {
        val sb = StringBuilder(input.length)
        for (ch in input) {
            val mapped = when (ch) {
                in '０'..'９' -> ('0'.code + (ch.code - '０'.code)).toChar()
                in 'Ａ'..'Ｚ' -> ('A'.code + (ch.code - 'Ａ'.code)).toChar()
                in 'ａ'..'ｚ' -> ('a'.code + (ch.code - 'ａ'.code)).toChar()
                '％' -> '%'
                '：' -> ':'
                '．' -> '.'
                else -> ch
            }
            sb.append(mapped)
        }
        return sb.toString()
    }

    private fun normalizeProse(segment: String, patterns: List<Pair<Regex, String>>): String {
        var text = toHalfWidthAscii(segment)

        text = yenRegex.replace(text) { m -> "${m.groupValues[1].replace(",", "")}円" }
        text = usdRegex.replace(text) { m -> "${m.groupValues[1].replace(",", "")}ドル" }
        text = timeRegex.replace(text) { m -> "${m.groupValues[1].toInt()}時${m.groupValues[2].toInt()}分" }
        text = tempRegex.replace(text) { m -> "${m.groupValues[1]}度" }
        text = percentRegex.replace(text) { m -> "${m.groupValues[1]}パーセント" }
        text = unitRegex.replace(text) { m ->
            val unit = unitMap[m.groupValues[2].lowercase()] ?: m.groupValues[2]
            "${m.groupValues[1]}$unit"
        }

        for ((regex, replacement) in patterns) {
            text = regex.replace(text, replacement)
        }

        return multiSpaceRegex.replace(text, " ").trim()
    }

    fun normalize(text: String, customGlossary: Map<String, String>? = null): String {
        if (text.isEmpty()) return text

        val patterns = if (customGlossary.isNullOrEmpty()) {
            defaultGlossaryPatterns
        } else {
            compileGlossary(defaultGlossary + customGlossary)
        }

        val sb = StringBuilder(text.length + 16)
        var lastIndex = 0
        for (match in tagSplitRegex.findAll(text)) {
            if (match.range.first > lastIndex) {
                sb.append(normalizeProse(text.substring(lastIndex, match.range.first), patterns))
            }
            sb.append(match.value)
            lastIndex = match.range.last + 1
        }
        if (lastIndex < text.length) {
            sb.append(normalizeProse(text.substring(lastIndex), patterns))
        }
        return sb.toString()
    }
}
