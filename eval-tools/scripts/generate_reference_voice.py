#!/usr/bin/env python3
"""
Compliance-safe original reference voice generator using Qwen3-TTS-12Hz-1.7B-VoiceDesign.

Generates original warm low-pitched multilingual male speaker reference WAV files
(24 kHz mono PCM16LE, 6-8 seconds) inspired by conversational assistant qualities
without recording or cloning any proprietary third-party voice audio.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class VoiceDesignPreset:
    id: str
    display_name: str
    language: str
    instruct: str
    sample_text: str


DEFAULT_PRESETS: List[VoiceDesignPreset] = [
    VoiceDesignPreset(
        id="baritone_warm_jp_v1",
        display_name="Warm Baritone Conversational (JP)",
        language="Japanese",
        instruct=(
            "A warm, calm, friendly adult male voice with a resonant low-baritone pitch, "
            "natural conversational rhythm, gentle breathiness, clear articulation, and "
            "approachable helpful tone suitable for a wearable AI companion."
        ),
        sample_text=(
            "こんにちは。準備はいつでも大丈夫ですよ。周りの様子を見ながら、"
            "必要なことを落ち着いてお伝えしますので、気軽に話しかけてくださいね。"
        ),
    ),
    VoiceDesignPreset(
        id="baritone_warm_en_v1",
        display_name="Warm Baritone Conversational (EN)",
        language="English",
        instruct=(
            "A warm, grounded adult male voice with a smooth baritone register, "
            "relaxed conversational pacing, subtle natural inflection, and reassuring clarity "
            "for real-time voice assistance."
        ),
        sample_text=(
            "Hey there, everything is set up and ready to go. Whenever you want to check "
            "something around you, just ask and I'll walk you through it naturally."
        ),
    ),
    VoiceDesignPreset(
        id="baritone_crisp_bilingual_v1",
        display_name="Crisp Low-Pitch Companion (JP/EN)",
        language="Japanese",
        instruct=(
            "A composed, intelligent adult male voice in a lower baritone range, "
            "crisp consonants, expressive yet understated intonation, smooth transitions "
            "between Japanese and English technical terms."
        ),
        sample_text=(
            "了解しました。今のカメラ映像から確認すると、ローカルの音声合成も "
            "Bluetooth ヘッドセットへの転送も、どちらも安定して動作していますよ。"
        ),
    ),
]


def write_pcm16_wav(path: Path, samples_float: List[float], sample_rate: int = 24000, target_peak: float = 0.92) -> None:
    """Peak-normalize float samples in [-1, 1] and save as 24 kHz mono PCM16LE WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    peak = max((abs(x) for x in samples_float), default=0.0)
    scale = (target_peak / peak) if peak > 1e-6 else 1.0
    pcm = bytearray()
    for s in samples_float:
        clamped = max(-1.0, min(1.0, s * scale))
        pcm.extend(struct.pack("<h", int(round(clamped * 32767.0))))

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(pcm))


def generate_dry_run_wav(path: Path, sample_rate: int = 24000, duration_sec: float = 6.0) -> None:
    """Generate a deterministic placeholder tone WAV for pipeline dry-run tests."""
    n = int(sample_rate * duration_sec)
    samples = [0.25 * math.sin(2.0 * math.pi * 165.0 * i / sample_rate) for i in range(n)]
    write_pcm16_wav(path, samples, sample_rate=sample_rate)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate original reference voices with Qwen3-TTS VoiceDesign.")
    parser.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", help="HuggingFace model ID or local path")
    parser.add_argument("--out-dir", type=Path, default=Path("eval-tools/output/ref_voices"), help="Output directory")
    parser.add_argument("--device", default="cuda:0", help="Torch device (e.g. cuda:0, mps, cpu)")
    parser.add_argument("--dry-run", action="store_true", help="Write placeholder WAVs and manifest without loading model")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"model": args.model, "dry_run": args.dry_run, "voices": []}

    if args.dry_run:
        for preset in DEFAULT_PRESETS:
            out_wav = args.out_dir / f"{preset.id}.wav"
            generate_dry_run_wav(out_wav)
            entry = asdict(preset)
            entry["wav_path"] = str(out_wav)
            manifest["voices"].append(entry)
    else:
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except ImportError as exc:
            raise SystemExit(
                "Missing dependencies. Install with: pip install torch qwen-tts soundfile\n"
                f"Import error: {exc}"
            ) from exc

        dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
        model = Qwen3TTSModel.from_pretrained(args.model, device_map=args.device, dtype=dtype)
        for preset in DEFAULT_PRESETS:
            wavs, sr = model.generate_voice_design(
                text=preset.sample_text,
                language=preset.language,
                instruct=preset.instruct,
            )
            out_wav = args.out_dir / f"{preset.id}.wav"
            samples = wavs[0].tolist() if hasattr(wavs[0], "tolist") else list(wavs[0])
            write_pcm16_wav(out_wav, samples, sample_rate=int(sr))
            entry = asdict(preset)
            entry["wav_path"] = str(out_wav)
            entry["sample_rate"] = int(sr)
            manifest["voices"].append(entry)
            print(f"[OK] Generated {out_wav} ({sr} Hz)")

    manifest_path = args.out_dir / "voice_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Wrote manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
