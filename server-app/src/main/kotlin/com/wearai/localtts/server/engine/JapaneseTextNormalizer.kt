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
    private val intlJpPhoneRegex = Regex(
        """(?<![A-Za-z0-9０-９\-－‐‑‒–−_+＋])([+＋][8８][1１])\s*[\-－‐‑‒–−]\s*([0０]?[1-9１-９][0-9０-９]{0,3})\s*[\-－‐‑‒–−]\s*([0-9０-９]{1,4})\s*[\-－‐‑‒–−]\s*([0-9０-９]{3,4})(?![A-Za-z0-9０-９\-－‐‑‒–−_])""",
    )
    private val parenJpPhoneRegex = Regex(
        """(?<![A-Za-z0-9０-９\-－‐‑‒–−_+＋])[（(]\s*([0０][1-9１-９][0-9０-９]{0,3})\s*[)）]\s*([0-9０-９]{1,4})\s*[\-－‐‑‒–−]\s*([0-9０-９]{3,4})(?![A-Za-z0-9０-９\-－‐‑‒–−_])""",
    )
    private val domesticJpPhoneRegex = Regex(
        """(?<![A-Za-z0-9０-９\-－‐‑‒–−_+＋])([0０][1-9１-９][0-9０-９]{0,3})[\-－‐‑‒–−]([0-9０-９]{1,4})[\-－‐‑‒–−]([0-9０-９]{3,4})(?![A-Za-z0-9０-９\-－‐‑‒–−_])""",
    )
    private val jpMobilePrefixes = setOf("090", "080", "070", "050", "020")
    private val jpTenDigitTollPrefixes = setOf("0120", "0570", "0990")
    private val ymdDateRegex = Regex(
        """(?<![A-Za-z0-9./／:_+-])(19\d{2}|20\d{2})\s*[/／]\s*(0?[1-9]|1[0-2])\s*[/／]\s*(0?[1-9]|[12]\d|3[01])(?![A-Za-z0-9./／])""",
    )
    private val mdDateRegex = Regex(
        """(?<![A-Za-z0-9./／:_+-])(0?[1-9]|1[0-2])\s*[/／]\s*(0?[1-9]|[12]\d|3[01])(?![A-Za-z0-9./／])""",
    )
    private val explicitDateAfterRegex = Regex(
        """^\s*(?:[（(]\s*[月火水木金土日](?:曜(?:日)?)?\s*[）)]|[〜～~]|から|まで|以降|以前|時点|現在|予定|開催|発売|締切|締め切り|公開|開始|終了|付け?|号|朝|昼|夜|午前|午後|の(?:予定|会議|予約|打ち合わせ|イベント|日程))""",
    )
    private val explicitDateBeforeRegex = Regex(
        """(?:来年|今年|昨年|去年|次回|前回|日付|日程|期限|締切|締め切り|予定|予約|[月日][〜～~-]\s*|[〜～~]\s*)$""",
    )
    private val fractionBeforeRegex = Regex(
        """(?:確率|割合|比率|倍率|縮尺|スケール|分数|拍子|サイズ|重さ|面積|体積|濃度|打率|勝率|正解率|成功率|進捗|ステップ|全体の|元の|従来の|通常の|約|およそ)[はがをので、:\s]*$""",
    )
    private val fractionAfterRegex = Regex(
        """^\s*(?:の(?:確率|割合|比率|倍率|縮尺|サイズ|スケール)|サイズ|スケール|拍子|ページ|枚目|件目|問目|個目|に減|に削減|に縮小|に圧縮|に抑|程度|くらい|ぐらい|ほど|ずつ|だけ|しか|以下|未満|超)""",
    )
    private val commonFractions: Set<Pair<Int, Int>> = setOf(
        1 to 2,
        1 to 3, 2 to 3,
        1 to 4, 3 to 4,
        1 to 5, 2 to 5, 3 to 5, 4 to 5,
        1 to 6, 5 to 6,
        1 to 8, 3 to 8, 5 to 8, 7 to 8,
        1 to 10, 3 to 10, 7 to 10, 9 to 10,
    )
    // Avoid \b because JDK 17 and Android ICU treat CJK/kana as word chars (so "14:30から" / "24kHzで" fail \b).
    private val timeRegex = Regex("""(?<![0-9:])(\d{1,2}):(\d{2})(?![0-9:])""")
    private val percentRegex = Regex("""(\d+(?:\.\d+)?)\s?%""")
    private val tempRegex = Regex("""(-?\d+(?:\.\d+)?)\s?(?:℃|°C)""")
    private val yenRegex = Regex("""[¥￥]\s?(\d[\d,]*)""")
    private val usdRegex = Regex("""\$\s?(\d[\d,]*(?:\.\d+)?)""")
    private val unitRegex = Regex(
        """(?<![A-Za-z0-9])(\d+(?:\.\d+)?)\s?(kHz|MHz|GHz|Hz|ms|GB|MB|KB|TB|km|cm|mm|kg|mg|mL|L)(?![A-Za-z])""",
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
        "VAD" to "ブイエーディー",
        "BPE" to "ビーピーイー",
        "G2P" to "ジーツーピー",
        "DAC" to "ディーエーシー",
        "PSS" to "ピーエスエス",
        "AMX" to "エーエムエックス",
        "SYCL" to "シクル",
        "MoE" to "エムオーイー",
        "VRAM" to "ブイラム",
        "DSP" to "ディーエスピー",
        "FLAC" to "フラック",
        "BitNet" to "ビットネット",
        "KleidiAI" to "クライディエーアイ",
        "VoxCPM" to "ボックスシーピーエム",
        "Serifu" to "セリフ",
        "DirectML" to "ダイレクトエムエル",
        "CUDA" to "クーダ",
        "XNNPACK" to "エックスエヌエヌパック",
        "NNAPI" to "エヌエヌエーピーアイ",
        "SIMD" to "シムド",
        "BF16" to "ビーエフ16",
        "IPA" to "アイピーエー",
        "iOS" to "アイオーエス",
        "AMD" to "エーエムディー",
        "RTF" to "アールティーエフ",
        "TTFA" to "ティーティーエフエー",
        "CER" to "シーイーアール",
        "GGUF" to "ジージーユーエフ",
        "GGML" to "ジージーエムエル",
        "WebGPU" to "ウェブジーピーユー",
        "Adreno" to "アドレノ",
        "OpenCL" to "オープンシーエル",
        "Vulkan" to "ヴァルカン",
        "Wasm" to "ワズム",
        "SSML" to "エスエスエムエル",
        "Pokka" to "ポッカ",
        "Phonon" to "フォノン",
        "NeuTTS" to "ニューティーティーエス",
        "Kokoro" to "ココロ",
        "Supertonic" to "スーパートニック",
        "MeanFlow" to "ミーンフロー",
        "DACVAE" to "ダックブイエーイー",
        "MioTTS" to "ミオティーティーエス",
        "VibeVoice" to "バイブボイス",
        "OmniVoice" to "オムニボイス",
        "KittenTTS" to "キトゥンティーティーエス",
        "Seed-VC" to "シード ブイシー",
        "FastConformer" to "ファストコンフォーマー",
        "OpenJTalk" to "オープンジェイトーク",
        "Sherpa-ONNX" to "シェルパ オニキス",
        "OpenVINO" to "オープンヴィノ",
        "ROCm" to "ロッカム",
        "QAIRT" to "キューエーアイアールティー",
        "ASR" to "エーエスアール",
        "STT" to "エスティーティー",
        "TDT" to "ティーディーティー",
        "VITS" to "ビッツ",
        "ZONOS3" to "ゾノススリー",
        "DeltaNet" to "デルタネット",
        "SuperBPE" to "スーパービーピーイー",
        "iSTFT" to "アイエスティーエフティー",
        "STFT" to "エスティーエフティー",
        "mili-tts" to "ミリティーティーエス",
        "MobileNetV5" to "モバイルネットブイファイブ",
        "OpenMOSS" to "オープンモス",
        "Supertone" to "スーパートーン",
        "Neuphonic" to "ニューフォニック",
        "Gradium" to "グラディウム",
        "CrispASR" to "クリスプエーエスアール",
        "DotProd" to "ドットプロッド",
        "SVE2" to "エスブイイーツー",
        "UTMOS" to "ユーティーモス",
        "WER" to "ダブリューイーアール",
        "Chatterbox" to "チャッターボックス",
        "OmniRice" to "オムニライス",
        "GTUF" to "ジーティーユーエフ",
        "LiteRT" to "ライトアールティー",
        "TFLite" to "ティーエフライト",
        "Emscripten" to "エムスクリプテン",
        "Optimum" to "オプティマム",
        "cuBLAS" to "キューブラス",
        "NMSE" to "エヌエムエスイー",
        "Silero" to "シレロ",
        "StyleTTS2" to "スタイルティーティーエスツー",
        "FastSpeech2" to "ファストスピーチツー",
        "S3Gen" to "エススリージェン",
        "Whisper" to "ウィスパー",
        "IndexedDB" to "インデックスドディービー",
        "WebAssembly" to "ウェブアセンブリ",
        "MOSS-TTS" to "モス ティーティーエス",
        "CosyVoice" to "コージーボイス",
        "AudioDiT" to "オーディオディット",
        "ggtts" to "ジージーティーティーエス",
        "Kitten-TTS" to "キトゥン ティーティーエス",
        "KittenML" to "キトゥンエムエル",
        "MNNChat" to "エムエヌエヌチャット",
        "mnncli" to "エムエヌエヌシーエルアイ",
        "PyMNN" to "パイエムエヌエヌ",
        "oneDNN" to "ワンディーエヌエヌ",
        "CoreML" to "コアエムエル",
        "AscendC" to "アセンドシー",
        "HarmonyOS" to "ハーモニーオーエス",
        "VTCM" to "ブイティーシーエム",
        "HVX" to "エイチブイエックス",
        "QAT" to "キューエーティー",
        "QSU2" to "キューエスユーツー",
        "W4A8" to "ダブリュー4 エー8",
        "FP8" to "エフピー8",
        "SME2" to "エスエムイーツー",
        "DFlash" to "ディーフラッシュ",
        "EPUB" to "イーパブ",
        "AAR" to "エーエーアール",
        "ECAPA-TDNN" to "エカパ ティーディーエヌエヌ",
        "mpack" to "エムパック",
        "ExecuTorch" to "エグゼキュートーチ",
        "Reverb-TTS" to "リバーブ ティーティーエス",
        "Breeze-TTS" to "ブリーズ ティーティーエス",
        "Kale-TTS" to "ケール ティーティーエス",
        "atlas-tts" to "アトラス ティーティーエス",
        "BigVGAN" to "ビッグブイガン",
        "HiggsDAC" to "ヒッグスダック",
        "CodecStream" to "コーデックストリーム",
        "CMUdict" to "シーエムユーディクト",
        "KG2P" to "ケージーツーピー",
        "BiGRU" to "バイジーアールユー",
        "ISTFTNet" to "アイエスティーエフティーネット",
        "Verbalis" to "ヴァーバリス",
        "DPAS" to "ディーパス",
        "AVX2" to "エーブイエックスツー",
        "glibc" to "ジーリブシー",
        "Dual-CFG" to "デュアル シーエフジー",
        "ESTOI" to "イーエスティーオーアイ",
        "STOI" to "エスティーオーアイ",
        "HummingSpeech" to "ハミングスピーチ",
        "VocosLite" to "ボコスライト",
        "Vocos" to "ボコス",
        "CustomVoice" to "カスタムボイス",
        "VoiceDesign" to "ボイスデザイン",
        "VoxNexus" to "ボックスネクサス",
        "AivisSpeech" to "アイビススピーチ",
        "Style-BERT-VITS2" to "スタイル バート ビッツツー",
        "LLM-jp-Live" to "エルエルエムジェイピーライブ",
        "LLM-jp-Moshi" to "エルエルエムジェイピーモシ",
        "Moshi" to "モシ",
        "LibriTTS-R" to "リブリティーティーエスアール",
        "OT-CFM" to "オーティーシーエフエム",
        "UTMOS22" to "ユーティーモス22",
        "GQA" to "ジーキューエー",
        "RKNN" to "アールケーエヌエヌ",
        "sherpa-onnx" to "シェルパ オニキス",
        "Darija" to "ダリジャ",
        "Tontaube" to "トンタウベ",
        "DualCodec" to "デュアルコーデック",
        "BailingMoeV3" to "バイリンエムオーイーブイスリー",
        "LingV3TTS" to "リングブイスリーティーティーエス",
        "ModernBERT" to "モダンバート",
        "FSQ" to "エフエスキュー",
        "MMQ" to "エムエムキュー",
        "F16C" to "エフ16シー",
        "FMA" to "エフエムエー",
        "GPTQ" to "ジーピーティーキュー",
        "KDA" to "ケーディーエー",
        "MLA" to "エムエルエー",
        "RoPE" to "ロープ",
        "OpenBMB" to "オープンビーエムビー",
        "Amphion" to "アンフィオン",
        "NekoSpeak" to "ネコスピーク",
        "VoxSherpa" to "ボックスシェルパ",
        "Kokoroku" to "ココロク",
        "Vekta" to "ヴェクタ",
        "Vekta-TTS" to "ヴェクタ ティーティーエス",
        "MOSS-TTS-Nano" to "モス ティーティーエス ナノ",
        "Xylolabs" to "ザイロラブズ",
        "Drama-3" to "ドラマ 3",
        "FLEURS" to "フルール",
        "AISHELL-3" to "エーアイシェル 3",
        "ZEROTH-Korean" to "ゼロス コリアン",
        "VietSpeech" to "ヴィエトスピーチ",
        "LSVSC" to "エルエスブイエスシー",
        "MXFP4" to "エムエックスエフピー4",
        "MMVQ" to "エムエムブイキュー",
        "Jinja" to "ジンジャ",
        "libllama" to "リブラマ",
        "libmtmd" to "リブエムティーエムディー",
        "ailia" to "アイリア",
        "WebNN" to "ウェブエヌエヌ",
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

    private fun toAsciiDigits(input: String): String {
        val sb = StringBuilder(input.length)
        for (ch in input) {
            if (ch in '０'..'９') {
                sb.append(('0'.code + (ch.code - '０'.code)).toChar())
            } else {
                sb.append(ch)
            }
        }
        return sb.toString()
    }

    private fun isValidJapanesePhoneGroups(rawG1: String, rawG2: String, rawG3: String): Boolean {
        val g1 = toAsciiDigits(rawG1)
        val g2 = toAsciiDigits(rawG2)
        val g3 = toAsciiDigits(rawG3)
        if (g1.length !in 2..5 || g1[0] != '0' || g1[1] == '0') return false
        val total = g1.length + g2.length + g3.length
        return when (total) {
            10 -> when {
                g1 in jpTenDigitTollPrefixes && g2.length == 3 && g3.length == 3 -> true
                g3.length == 4 && g1.length + g2.length == 6 && g2.length in 1..4 -> true
                else -> false
            }
            11 -> when {
                g1 in jpMobilePrefixes && g2.length == 4 && g3.length == 4 -> true
                g1 == "0800" && g2.length == 3 && g3.length == 4 -> true
                else -> false
            }
            else -> false
        }
    }

    private fun normalizePhoneNumbersInProse(input: String): String {
        if (!input.any { it == '-' || it == '－' || it == '‐' || it == '‑' || it == '‒' || it == '–' || it == '−' }) {
            return input
        }
        var text = intlJpPhoneRegex.replace(input) { m ->
            val g2 = toAsciiDigits(m.groupValues[2])
            val g3 = toAsciiDigits(m.groupValues[3])
            val g4 = toAsciiDigits(m.groupValues[4])
            val domesticG1 = if (g2.startsWith('0')) g2 else "0$g2"
            if (isValidJapanesePhoneGroups(domesticG1, g3, g4)) {
                "+81 $g2 $g3 $g4"
            } else {
                m.value
            }
        }
        text = parenJpPhoneRegex.replace(text) { m ->
            val g1 = toAsciiDigits(m.groupValues[1])
            val g2 = toAsciiDigits(m.groupValues[2])
            val g3 = toAsciiDigits(m.groupValues[3])
            if (isValidJapanesePhoneGroups(g1, g2, g3)) {
                "$g1 $g2 $g3"
            } else {
                m.value
            }
        }
        text = domesticJpPhoneRegex.replace(text) { m ->
            val g1 = toAsciiDigits(m.groupValues[1])
            val g2 = toAsciiDigits(m.groupValues[2])
            val g3 = toAsciiDigits(m.groupValues[3])
            if (isValidJapanesePhoneGroups(g1, g2, g3)) {
                "$g1 $g2 $g3"
            } else {
                m.value
            }
        }
        return text
    }

    /**
     * Converts hyphenated Japanese phone numbers (e.g. `03-1234-5678`, `090-1234-5678`,
     * `0120-123-456`, `(03)1234-5678`, `+81-3-1234-5678`, and full-width variants) into
     * space-separated digit groups so Japanese TTS frontends (notably NeuTTS Mini 1 / Open JTalk)
     * do not misparse hyphens.
     *
     * Safely preserves ISO dates (`2026-12-27`), negative numbers (`-5`, `-10℃`), numeric ranges
     * (`10-20`), postal codes (`123-4567`), longer hyphenated IDs/cards, and inline `[tag]` blocks.
     */
    fun normalizePhoneNumbers(input: String): String {
        if (input.isEmpty()) return input
        if (!input.contains('[')) return normalizePhoneNumbersInProse(input)
        val sb = StringBuilder(input.length)
        var lastIndex = 0
        for (match in tagSplitRegex.findAll(input)) {
            if (match.range.first > lastIndex) {
                sb.append(normalizePhoneNumbersInProse(input.substring(lastIndex, match.range.first)))
            }
            sb.append(match.value)
            lastIndex = match.range.last + 1
        }
        if (lastIndex < input.length) {
            sb.append(normalizePhoneNumbersInProse(input.substring(lastIndex)))
        }
        return sb.toString()
    }

    private fun isValidCalendarMonthDay(month: Int, day: Int): Boolean {
        val maxDay = when (month) {
            2 -> 29
            4, 6, 9, 11 -> 30
            1, 3, 5, 7, 8, 10, 12 -> 31
            else -> return false
        }
        return day in 1..maxDay
    }

    /**
     * Converts slash-formatted dates (`YYYY/M/D`, `M/D`) into natural Japanese kanji readings
     * (`YYYY年M月D日`, `M月D日`) with a date-first policy tailored for a wearable assistant:
     *  - Bare `1/27` -> `1月27日` (prevents Google Mecari / chibi-yomi from reading it as "27分の1").
     *  - Explicit fraction/ratio/progress context (`確率`, `割合`, `ページ`, `程度`, etc.) preserves fractions.
     *  - Everyday small fractions (`1/2`, `1/3`, `2/3`, `1/4`, `3/4`, etc.) stay fractions unless
     *    zero-padded (`01/02`) or accompanied by explicit date cues (`1/2(金)`, `1/2から`, `1/2〜1/5`).
     */
    fun normalizeSlashDates(input: String): String {
        if (!input.contains('/') && !input.contains('／')) return input

        // 1. Always convert full YYYY/M/D dates first
        var text = ymdDateRegex.replace(input) { m ->
            val year = m.groupValues[1].toInt()
            val month = m.groupValues[2].toInt()
            val day = m.groupValues[3].toInt()
            if (isValidCalendarMonthDay(month, day)) {
                "${year}年${month}月${day}日"
            } else {
                m.value
            }
        }

        // 2. Convert M/D dates with date-first disambiguation
        val sb = StringBuilder(text.length + 16)
        var cursor = 0
        for (m in mdDateRegex.findAll(text)) {
            val start = m.range.first
            val end = m.range.last + 1
            sb.append(text, cursor, start)

            val rawMonth = m.groupValues[1]
            val rawDay = m.groupValues[2]
            val month = rawMonth.toInt()
            val day = rawDay.toInt()
            if (!isValidCalendarMonthDay(month, day)) {
                sb.append(m.value)
                cursor = end
                continue
            }

            // Inspect narrow clause-local context around the match (using already-normalized prefix)
            val prefixFull = sb.toString()
            val clauseBefore = prefixFull
                .substring((prefixFull.length - 16).coerceAtLeast(0))
                .substringAfterLast('。')
                .substringAfterLast('！')
                .substringAfterLast('？')
                .substringAfterLast('\n')
            val clauseAfter = text
                .substring(end, (end + 16).coerceAtMost(text.length))
                .substringBefore('。')
                .substringBefore('！')
                .substringBefore('？')
                .substringBefore('\n')

            val isZeroPadded = rawMonth.startsWith('0') || rawDay.startsWith('0')
            val hasExplicitDateCue = isZeroPadded ||
                explicitDateAfterRegex.containsMatchIn(clauseAfter) ||
                explicitDateBeforeRegex.containsMatchIn(clauseBefore)
            val hasFractionCue = fractionBeforeRegex.containsMatchIn(clauseBefore) ||
                fractionAfterRegex.containsMatchIn(clauseAfter)
            val isCommonFraction = (month to day) in commonFractions

            val shouldReadAsDate = when {
                hasExplicitDateCue -> true
                hasFractionCue -> false
                isCommonFraction -> false
                else -> true
            }

            if (shouldReadAsDate) {
                sb.append("${month}月${day}日")
            } else {
                sb.append(m.value)
            }
            cursor = end
        }
        if (cursor < text.length) {
            sb.append(text, cursor, text.length)
        }
        return sb.toString()
    }

    private fun normalizeProse(segment: String, patterns: List<Pair<Regex, String>>): String {
        var text = toHalfWidthAscii(segment)

        text = normalizePhoneNumbersInProse(text)
        text = normalizeSlashDates(text)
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

    fun normalize(
        text: String,
        customGlossary: Map<String, String>? = null,
        katakanaEnglish: Boolean = false,
    ): String {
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
                var chunk = normalizeProse(text.substring(lastIndex, match.range.first), patterns)
                if (katakanaEnglish) {
                    chunk = EnglishToKatakanaConverter.convert(chunk)
                }
                sb.append(chunk)
            }
            sb.append(match.value)
            lastIndex = match.range.last + 1
        }
        if (lastIndex < text.length) {
            var chunk = normalizeProse(text.substring(lastIndex), patterns)
            if (katakanaEnglish) {
                chunk = EnglishToKatakanaConverter.convert(chunk)
            }
            sb.append(chunk)
        }
        return sb.toString()
    }
}
