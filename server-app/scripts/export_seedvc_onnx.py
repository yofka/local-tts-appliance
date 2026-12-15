#!/usr/bin/env python3
"""
Package and quantize a Seed-VC ONNX model pack for Galaxy S26 Ultra (Terminal B).

Prepares `models/google-tts-vc/` for `GoogleTtsSeedVcEngine`:
  - `content_encoder_int8.onnx` (dynamic QInt8 MatMul/Gemm)
  - `seedvc_dit_int8.onnx` (dynamic QInt8 MatMul/Gemm for CPU-only mode & fallback)
  - optional `seedvc_dit_qdq.onnx` (static QDQ layout for Hexagon QNN HTP NPU mode)
  - FP32 `speaker_encoder.onnx`, optional `f0_extractor.onnx`, and `vocoder.onnx`
    (vocoder stays FP32 to avoid waveform SNR loss)
  - `vc_manifest.json` + `model_manifest.json`
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Optional


QUANTIZED_TARGETS = (
    ("content_encoder.onnx", "content_encoder_int8.onnx"),
    ("seedvc_dit.onnx", "seedvc_dit_int8.onnx"),
)

PASSTHROUGH_FILES = (
    "vocoder.onnx",
    "speaker_encoder.onnx",
    "f0_extractor.onnx",
    "seedvc_dit_qdq.onnx",
)


def quantize_matmul_int8(src: Path, dst: Path) -> None:
    """Apply ONNX Runtime dynamic INT8 weight quantization to MatMul/Gemm ops."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )


def write_manifests(
    out_dir: Path,
    model_version: str,
    sample_rate: int = 22050,
    default_steps: int = 10,
    has_qdq_dit: bool = False,
    has_f0_extractor: bool = False,
) -> None:
    vc_manifest: Dict[str, object] = {
        "modelVersion": model_version,
        "sampleRate": sample_rate,
        "contentSampleRate": 16000,
        "melBins": 80,
        "defaultSteps": default_steps,
        "contentEncoderFile": "content_encoder_int8.onnx",
        "speakerEncoderFile": "speaker_encoder.onnx",
        "vcDitFile": "seedvc_dit_int8.onnx",
        "vcDitQdqFile": "seedvc_dit_qdq.onnx" if has_qdq_dit else None,
        "f0ExtractorFile": "f0_extractor.onnx" if has_f0_extractor else None,
        "vocoderFile": "vocoder.onnx",
    }
    (out_dir / "vc_manifest.json").write_text(
        json.dumps(vc_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    model_manifest: Dict[str, object] = {
        "engineId": "google-tts-vc",
        "modelName": f"GoogleTTS+{model_version}",
        "quantization": "QDQ+INT8" if has_qdq_dit else "INT8-MatMul",
        "nativeSampleRate": sample_rate,
        "defaultBackend": "qnn_htp",
    }
    (out_dir / "model_manifest.json").write_text(
        json.dumps(model_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def package_seedvc_pack(
    src_dir: Path,
    out_dir: Path,
    model_version: str,
    sample_rate: int = 22050,
    default_steps: int = 10,
    skip_quantize: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    vocoder_src = src_dir / "vocoder.onnx"
    if not vocoder_src.is_file():
        raise FileNotFoundError(f"Required 'vocoder.onnx' not found in {src_dir}")

    for name in PASSTHROUGH_FILES:
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)

    for fp32_name, int8_name in QUANTIZED_TARGETS:
        existing_int8 = src_dir / int8_name
        fp32_src = src_dir / fp32_name
        dst_int8 = out_dir / int8_name
        if existing_int8.is_file() and (skip_quantize or not fp32_src.is_file()):
            shutil.copy2(existing_int8, dst_int8)
        elif fp32_src.is_file() and not skip_quantize:
            quantize_matmul_int8(fp32_src, dst_int8)
        elif fp32_src.is_file():
            shutil.copy2(fp32_src, out_dir / fp32_name)
        else:
            raise FileNotFoundError(f"Neither '{int8_name}' nor '{fp32_name}' found in {src_dir}")

    write_manifests(
        out_dir=out_dir,
        model_version=model_version,
        sample_rate=sample_rate,
        default_steps=default_steps,
        has_qdq_dit=(out_dir / "seedvc_dit_qdq.onnx").is_file(),
        has_f0_extractor=(out_dir / "f0_extractor.onnx").is_file(),
    )
    return out_dir


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package & quantize Seed-VC ONNX files for Galaxy S26 Ultra (google-tts-vc engine)"
    )
    parser.add_argument("--src-dir", type=Path, required=True, help="Directory with exported Seed-VC ONNX files")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("server-app/output/google-tts-vc"),
        help="Output model pack directory ready for adb push",
    )
    parser.add_argument("--model-version", default="seed-vc-tiny", help="Model tag (e.g. seed-vc-tiny, seed-vc-v2)")
    parser.add_argument("--sample-rate", type=int, default=22050, help="Vocoder output sample rate (default: 22050)")
    parser.add_argument("--steps", type=int, default=10, help="Default Flow Matching steps (default: 10)")
    parser.add_argument("--skip-quantize", action="store_true", help="Copy existing *_int8.onnx without re-quantizing")
    args = parser.parse_args()

    out_dir = package_seedvc_pack(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        model_version=args.model_version,
        sample_rate=args.sample_rate,
        default_steps=args.steps,
        skip_quantize=args.skip_quantize,
    )
    print(f"[OK] Packaged Seed-VC ONNX model pack at: {out_dir}")
    print("Deploy to Terminal B (Galaxy S26 Ultra) with:")
    print(f"  adb push {out_dir}/. /sdcard/Android/data/com.wearai.localtts.server/files/models/google-tts-vc/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
