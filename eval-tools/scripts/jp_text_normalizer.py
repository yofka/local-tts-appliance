#!/usr/bin/env python3
"""
Lightweight Japanese text normalizer for Irodori-TTS.

Normalizes ASCII numbers + units, symbols, and common English / technical terms
into natural Katakana readings while preserving Irodori-TTS v5 inline delivery
tags such as `[calm, warm, conversational]`.
"""

from __future__ import annotations

import argparse
import re
import sys
from typing import Dict, Mapping, Optional, Tuple


# Longest-match-first glossary of frequent English / wearable / AI / tech terms.
DEFAULT_EN_TO_KANA_GLOSSARY: Dict[str, str] = {
    "Galaxy S26 Ultra": "ギャラクシー エス26 ウルトラ",
    "Galaxy S25 Ultra": "ギャラクシー エス25 ウルトラ",
    "Bluetooth headset": "ブルートゥース ヘッドセット",
    "sync meeting": "シンク ミーティング",
    "Slide deck": "スライド デック",
    "Good catch": "グッド キャッチ",
    "Irodori-TTS": "イロドリ ティーティーエス",
    "Qwen3-TTS": "キューウェン3 ティーティーエス",
    "Raw PCM": "ロー ピーシーエム",
    "WebSocket": "ウェブソケット",
    "Bluetooth": "ブルートゥース",
    "Snapdragon": "スナップドラゴン",
    "Hexagon": "ヘキサゴン",
    "Android": "アンドロイド",
    "fallback": "フォールバック",
    "streaming": "ストリーミング",
    "headset": "ヘッドセット",
    "Gemma": "ジェマ",
    "Gemini": "ジェミニ",
    "Galaxy": "ギャラクシー",
    "Ultra": "ウルトラ",
    "Pixel": "ピクセル",
    "USB-C": "ユーエスビー シー",
    "Wi-Fi": "ワイファイ",
    "RNDIS": "アールエヌディーアイエス",
    "ONNX": "オニキス",
    "INT8": "イント8",
    "INT4": "イント4",
    "FP16": "エフピー16",
    "FP32": "エフピー32",
    "W8A16": "ダブリュー8 エー16",
    "QNN": "キューエヌエヌ",
    "HTP": "エイチティーピー",
    "NPU": "エヌピーユー",
    "GPU": "ジーピーユー",
    "CPU": "シーピーユー",
    "MNN": "エムエヌエヌ",
    "PCM": "ピーシーエム",
    "TTS": "ティーティーエス",
    "LLM": "エルエルエム",
    "API": "エーピーアイ",
    "SDK": "エスディーケー",
    "USB": "ユーエスビー",
    "URL": "ユーアールエル",
    "AI": "エーアイ",
    "OS": "オーエス",
    "VAD": "ブイエーディー",
    "BPE": "ビーピーイー",
    "G2P": "ジーツーピー",
    "DAC": "ディーエーシー",
    "PSS": "ピーエスエス",
    "AMX": "エーエムエックス",
    "SYCL": "シクル",
    "MoE": "エムオーイー",
    "VRAM": "ブイラム",
    "DSP": "ディーエスピー",
    "FLAC": "フラック",
    "BitNet": "ビットネット",
    "KleidiAI": "クライディエーアイ",
    "VoxCPM": "ボックスシーピーエム",
    "Serifu": "セリフ",
    "DirectML": "ダイレクトエムエル",
    "CUDA": "クーダ",
    "XNNPACK": "エックスエヌエヌパック",
    "NNAPI": "エヌエヌエーピーアイ",
    "SIMD": "シムド",
    "BF16": "ビーエフ16",
    "IPA": "アイピーエー",
    "iOS": "アイオーエス",
    "AMD": "エーエムディー",
    "RTF": "アールティーエフ",
    "TTFA": "ティーティーエフエー",
    "CER": "シーイーアール",
    "GGUF": "ジージーユーエフ",
    "GGML": "ジージーエムエル",
    "WebGPU": "ウェブジーピーユー",
    "Adreno": "アドレノ",
    "OpenCL": "オープンシーエル",
    "Vulkan": "ヴァルカン",
    "Wasm": "ワズム",
    "SSML": "エスエスエムエル",
    "Pokka": "ポッカ",
    "Phonon": "フォノン",
    "NeuTTS": "ニューティーティーエス",
    "Kokoro": "ココロ",
    "Supertonic": "スーパートニック",
    "MeanFlow": "ミーンフロー",
    "DACVAE": "ダックブイエーイー",
    "MioTTS": "ミオティーティーエス",
    "VibeVoice": "バイブボイス",
    "OmniVoice": "オムニボイス",
    "KittenTTS": "キトゥンティーティーエス",
    "Seed-VC": "シード ブイシー",
    "FastConformer": "ファストコンフォーマー",
    "OpenJTalk": "オープンジェイトーク",
    "Sherpa-ONNX": "シェルパ オニキス",
    "OpenVINO": "オープンヴィノ",
    "ROCm": "ロッカム",
    "QAIRT": "キューエーアイアールティー",
    "ASR": "エーエスアール",
    "STT": "エスティーティー",
    "TDT": "ティーディーティー",
    "VITS": "ビッツ",
    "ZONOS3": "ゾノススリー",
    "DeltaNet": "デルタネット",
    "SuperBPE": "スーパービーピーイー",
    "iSTFT": "アイエスティーエフティー",
    "STFT": "エスティーエフティー",
    "mili-tts": "ミリティーティーエス",
    "MobileNetV5": "モバイルネットブイファイブ",
    "OpenMOSS": "オープンモス",
    "Supertone": "スーパートーン",
    "Neuphonic": "ニューフォニック",
    "Gradium": "グラディウム",
    "CrispASR": "クリスプエーエスアール",
    "DotProd": "ドットプロッド",
    "SVE2": "エスブイイーツー",
    "UTMOS": "ユーティーモス",
    "WER": "ダブリューイーアール",
    "Chatterbox": "チャッターボックス",
    "OmniRice": "オムニライス",
    "GTUF": "ジーティーユーエフ",
    "LiteRT": "ライトアールティー",
    "TFLite": "ティーエフライト",
    "Emscripten": "エムスクリプテン",
    "Optimum": "オプティマム",
    "cuBLAS": "キューブラス",
    "NMSE": "エヌエムエスイー",
    "Silero": "シレロ",
    "StyleTTS2": "スタイルティーティーエスツー",
    "FastSpeech2": "ファストスピーチツー",
    "S3Gen": "エススリージェン",
    "Whisper": "ウィスパー",
    "IndexedDB": "インデックスドディービー",
    "WebAssembly": "ウェブアセンブリ",
    "MOSS-TTS": "モス ティーティーエス",
    "CosyVoice": "コージーボイス",
    "AudioDiT": "オーディオディット",
    "ggtts": "ジージーティーティーエス",
    "Kitten-TTS": "キトゥン ティーティーエス",
    "KittenML": "キトゥンエムエル",
    "MNNChat": "エムエヌエヌチャット",
    "mnncli": "エムエヌエヌシーエルアイ",
    "PyMNN": "パイエムエヌエヌ",
    "oneDNN": "ワンディーエヌエヌ",
    "CoreML": "コアエムエル",
    "AscendC": "アセンドシー",
    "HarmonyOS": "ハーモニーオーエス",
    "VTCM": "ブイティーシーエム",
    "HVX": "エイチブイエックス",
    "QAT": "キューエーティー",
    "QSU2": "キューエスユーツー",
    "W4A8": "ダブリュー4 エー8",
    "FP8": "エフピー8",
    "SME2": "エスエムイーツー",
    "DFlash": "ディーフラッシュ",
    "EPUB": "イーパブ",
    "AAR": "エーエーアール",
    "ECAPA-TDNN": "エカパ ティーディーエヌエヌ",
    "mpack": "エムパック",
    "ExecuTorch": "エグゼキュートーチ",
    "Reverb-TTS": "リバーブ ティーティーエス",
    "Breeze-TTS": "ブリーズ ティーティーエス",
    "Kale-TTS": "ケール ティーティーエス",
    "atlas-tts": "アトラス ティーティーエス",
    "BigVGAN": "ビッグブイガン",
    "HiggsDAC": "ヒッグスダック",
    "CodecStream": "コーデックストリーム",
    "CMUdict": "シーエムユーディクト",
    "KG2P": "ケージーツーピー",
    "BiGRU": "バイジーアールユー",
    "ISTFTNet": "アイエスティーエフティーネット",
    "Verbalis": "ヴァーバリス",
    "DPAS": "ディーパス",
    "AVX2": "エーブイエックスツー",
    "glibc": "ジーリブシー",
    "Dual-CFG": "デュアル シーエフジー",
    "ESTOI": "イーエスティーオーアイ",
    "STOI": "エスティーオーアイ",
    "HummingSpeech": "ハミングスピーチ",
    "VocosLite": "ボコスライト",
    "Vocos": "ボコス",
    "CustomVoice": "カスタムボイス",
    "VoiceDesign": "ボイスデザイン",
    "VoxNexus": "ボックスネクサス",
    "AivisSpeech": "アイビススピーチ",
    "Style-BERT-VITS2": "スタイル バート ビッツツー",
    "LLM-jp-Live": "エルエルエムジェイピーライブ",
    "LLM-jp-Moshi": "エルエルエムジェイピーモシ",
    "Moshi": "モシ",
    "LibriTTS-R": "リブリティーティーエスアール",
    "OT-CFM": "オーティーシーエフエム",
    "UTMOS22": "ユーティーモス22",
    "GQA": "ジーキューエー",
    "RKNN": "アールケーエヌエヌ",
    "sherpa-onnx": "シェルパ オニキス",
    "Darija": "ダリジャ",
    "Tontaube": "トンタウベ",
    "DualCodec": "デュアルコーデック",
    "BailingMoeV3": "バイリンエムオーイーブイスリー",
    "LingV3TTS": "リングブイスリーティーティーエス",
    "ModernBERT": "モダンバート",
    "FSQ": "エフエスキュー",
    "MMQ": "エムエムキュー",
    "F16C": "エフ16シー",
    "FMA": "エフエムエー",
    "GPTQ": "ジーピーティーキュー",
    "KDA": "ケーディーエー",
    "MLA": "エムエルエー",
    "RoPE": "ロープ",
    "OpenBMB": "オープンビーエムビー",
    "Amphion": "アンフィオン",
    "NekoSpeak": "ネコスピーク",
    "VoxSherpa": "ボックスシェルパ",
    "Kokoroku": "ココロク",
    "Vekta": "ヴェクタ",
    "Vekta-TTS": "ヴェクタ ティーティーエス",
    "MOSS-TTS-Nano": "モス ティーティーエス ナノ",
    "Xylolabs": "ザイロラブズ",
    "Drama-3": "ドラマ 3",
    "FLEURS": "フルール",
    "AISHELL-3": "エーアイシェル 3",
    "ZEROTH-Korean": "ゼロス コリアン",
    "VietSpeech": "ヴィエトスピーチ",
    "LSVSC": "エルエスブイエスシー",
    "MXFP4": "エムエックスエフピー4",
    "MMVQ": "エムエムブイキュー",
    "Jinja": "ジンジャ",
    "libllama": "リブラマ",
    "libmtmd": "リブエムティーエムディー",
    "ailia": "アイリア",
    "WebNN": "ウェブエヌエヌ",
}

_TAG_SPLIT_RE = re.compile(r"(\[[^\[\]]+\])")
_TIME_RE = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s?%")
_TEMP_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s?(?:℃|°C)")
_YEN_PREFIX_RE = re.compile(r"[¥￥]\s?(\d[\d,]*)")
_USD_PREFIX_RE = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)")
_UNIT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s?(kHz|MHz|GHz|Hz|ms|GB|MB|KB|TB|km|cm|mm|kg|mg|mL|L)\b",
    re.IGNORECASE,
)
_UNIT_MAP: Dict[str, str] = {
    "khz": "キロヘルツ",
    "mhz": "メガヘルツ",
    "ghz": "ギガヘルツ",
    "hz": "ヘルツ",
    "ms": "ミリ秒",
    "gb": "ギガバイト",
    "mb": "メガバイト",
    "kb": "キロバイト",
    "tb": "テラバイト",
    "km": "キロメートル",
    "cm": "センチメートル",
    "mm": "ミリメートル",
    "kg": "キログラム",
    "mg": "ミリグラム",
    "ml": "ミリリットル",
    "l": "リットル",
}

_FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９"
    "ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
    "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ"
    "％：．",
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    "%:.",
)


def _compile_glossary_patterns(
    glossary: Mapping[str, str],
) -> Tuple[Tuple[re.Pattern[str], str], ...]:
    items = sorted(glossary.items(), key=lambda kv: len(kv[0]), reverse=True)
    compiled = []
    for src, dst in items:
        escaped = re.escape(src)
        # Apply ASCII word boundaries when the source starts/ends with an alphanumeric char.
        prefix = r"(?<![A-Za-z0-9])" if src and src[0].isalnum() else ""
        suffix = r"(?![A-Za-z0-9])" if src and src[-1].isalnum() else ""
        compiled.append((re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE), dst))
    return tuple(compiled)


_DEFAULT_GLOSSARY_PATTERNS = _compile_glossary_patterns(DEFAULT_EN_TO_KANA_GLOSSARY)


def _normalize_prose_segment(
    segment: str,
    glossary_patterns: Tuple[Tuple[re.Pattern[str], str], ...],
) -> str:
    text = segment.translate(_FULLWIDTH_TRANS)

    # 1. Currency & structured numeric patterns before glossary substitution
    text = _YEN_PREFIX_RE.sub(lambda m: f"{m.group(1).replace(',', '')}円", text)
    text = _USD_PREFIX_RE.sub(lambda m: f"{m.group(1).replace(',', '')}ドル", text)
    text = _TIME_RE.sub(lambda m: f"{int(m.group(1))}時{int(m.group(2))}分", text)
    text = _TEMP_RE.sub(lambda m: f"{m.group(1)}度", text)
    text = _PERCENT_RE.sub(lambda m: f"{m.group(1)}パーセント", text)
    text = _UNIT_RE.sub(
        lambda m: f"{m.group(1)}{_UNIT_MAP.get(m.group(2).lower(), m.group(2))}",
        text,
    )

    # 2. English / technical terms -> Katakana
    for pattern, replacement in glossary_patterns:
        text = pattern.sub(replacement, text)

    # 3. Collapse excessive whitespace introduced around substituted tokens
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def normalize_for_irodori(
    text: str,
    custom_glossary: Optional[Mapping[str, str]] = None,
) -> str:
    """
    Normalize Japanese text for Irodori-TTS while keeping inline `[tag]` blocks intact.
    """
    if not text:
        return text

    if custom_glossary:
        merged = dict(DEFAULT_EN_TO_KANA_GLOSSARY)
        merged.update(custom_glossary)
        patterns = _compile_glossary_patterns(merged)
    else:
        patterns = _DEFAULT_GLOSSARY_PATTERNS

    parts = _TAG_SPLIT_RE.split(text)
    out = []
    for part in parts:
        if not part:
            continue
        if part.startswith("[") and part.endswith("]"):
            out.append(part)
        else:
            normalized = _normalize_prose_segment(part, patterns)
            if normalized:
                out.append(normalized)
    return "".join(out)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Normalize Japanese text for Irodori-TTS")
    parser.add_argument("text", nargs="?", help="Input text (reads stdin if omitted)")
    args = parser.parse_args(argv)

    raw = args.text if args.text is not None else sys.stdin.read()
    print(normalize_for_irodori(raw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
