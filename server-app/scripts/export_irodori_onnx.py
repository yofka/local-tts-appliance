#!/usr/bin/env python3
"""
Prepare and quantize an Irodori-TTS MeanFlow ONNX model pack for Galaxy S26 Ultra (Terminal B).

Supports two workflows:
  1. Quantize & package raw FP32 ONNX exports (v5-Small-MF or v4.1-Small-MF) into:
     - `text_encoder_int8.onnx` (dynamic QInt8 MatMul/Gemm)
     - `dit_step_int8.onnx` (dynamic QInt8 MatMul/Gemm for CPU-only mode & fallback)
     - optional `dit_step_qdq.onnx` (static QDQ layout for Hexagon QNN HTP NPU mode)
     - FP32 `duration.onnx`, `context_kv.onnx`, `speaker_encoder.onnx`, `dacvae_decode.onnx`
       (DACVAE decoder is intentionally kept in FP32 to avoid CPU slowdown and SNR loss)
  2. Package an already-quantized ONNX directory (e.g. `Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8`)
     with `irodori_manifest.json` and `model_manifest.json` ready for `adb push`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Optional


REQUIRED_FP32_MODELS = (
    "duration.onnx",
    "context_kv.onnx",
    "dacvae_decode.onnx",
)

QUANTIZED_TARGETS = (
    ("text_encoder.onnx", "text_encoder_int8.onnx"),
    ("dit_step.onnx", "dit_step_int8.onnx"),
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
    sampler_type: str = "meanflow",
    default_steps: int = 4,
    has_qdq_dit: bool = False,
    has_distilled_decoder: bool = False,
    distilled_sample_rate: int = 24000,
    has_light_decoder: bool = False,
) -> None:
    irodori_manifest: Dict[str, object] = {
        "modelVersion": model_version,
        "samplerType": sampler_type,
        "sampleRate": 48000,
        "latentDim": 32,
        "latentFrameRateHz": 25.0,
        "defaultSteps": default_steps,
        "textEncoderFile": "text_encoder_int8.onnx",
        "durationFile": "duration.onnx",
        "contextKvFile": "context_kv.onnx",
        "ditStepFile": "dit_step_int8.onnx",
        "ditQdqFile": "dit_step_qdq.onnx" if has_qdq_dit else None,
        "speakerEncoderFile": "speaker_encoder.onnx",
        "decoderFile": "dacvae_decode.onnx",
        "distilledDecoderFile": "distilled_decoder.onnx" if has_distilled_decoder else None,
        "distilledDecoderSampleRate": distilled_sample_rate,
        "lightDecoderFile": "vocos_decode.onnx" if has_light_decoder else None,
        "tokenizerFile": "tokenizer/tokenizer.json",
    }
    (out_dir / "irodori_manifest.json").write_text(
        json.dumps(irodori_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    model_manifest: Dict[str, object] = {
        "engineId": "irodori-tts-onnx",
        "modelName": f"Irodori-TTS-{model_version}",
        "quantization": "QDQ+INT8" if has_qdq_dit else "INT8-MatMul",
        "nativeSampleRate": distilled_sample_rate if has_distilled_decoder else 48000,
        "defaultBackend": "qnn_htp",
    }
    (out_dir / "model_manifest.json").write_text(
        json.dumps(model_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def package_onnx_pack(
    src_dir: Path,
    out_dir: Path,
    model_version: str,
    sampler_type: str = "meanflow",
    default_steps: int = 4,
    distilled_sample_rate: int = 24000,
    skip_quantize: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy FP32 components unchanged (DACVAE / DeNA distilled decoder stay FP32 intentionally)
    for name in REQUIRED_FP32_MODELS + (
        "speaker_encoder.onnx",
        "distilled_decoder.onnx",
        "vocos_decode.onnx",
        "dit_step_qdq.onnx",
    ):
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)

    # Copy tokenizer directory if present
    tok_src = src_dir / "tokenizer"
    if tok_src.is_dir():
        tok_dst = out_dir / "tokenizer"
        if tok_dst.exists():
            shutil.rmtree(tok_dst)
        shutil.copytree(tok_src, tok_dst)

    # Quantize or copy INT8 text_encoder and dit_step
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
            raise FileNotFoundError(
                f"Neither '{int8_name}' nor '{fp32_name}' found in {src_dir}"
            )

    write_manifests(
        out_dir=out_dir,
        model_version=model_version,
        sampler_type=sampler_type,
        default_steps=default_steps,
        has_qdq_dit=(out_dir / "dit_step_qdq.onnx").is_file(),
        has_distilled_decoder=(out_dir / "distilled_decoder.onnx").is_file(),
        distilled_sample_rate=distilled_sample_rate,
        has_light_decoder=(out_dir / "vocos_decode.onnx").is_file(),
    )
    return out_dir


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Package & quantize Irodori-TTS ONNX files (Official MF or DeNA PDD 2/4-step + Distilled Decoder)"
    )
    parser.add_argument("--src-dir", type=Path, required=True, help="Directory with exported or pre-quantized ONNX files")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("server-app/output/irodori-tts-onnx/v5-pdd-2step"),
        help="Output model pack directory ready for adb push",
    )
    parser.add_argument(
        "--model-version",
        default="v5-pdd-2step",
        help="Variant folder/tag (e.g. v5-pdd-2step, v5-pdd-4step, v5-mf, v4.1-mf)",
    )
    parser.add_argument(
        "--sampler-type",
        choices=["meanflow", "pdd"],
        default="pdd",
        help="Sampler schedule: 'pdd' for DeNA PDD 2/4-step, 'meanflow' for official MF",
    )
    parser.add_argument("--steps", type=int, default=2, help="Sampling steps (2 or 4 for PDD, 4 for MeanFlow)")
    parser.add_argument(
        "--distilled-sample-rate",
        type=int,
        default=24000,
        help="Output sample rate of DeNA distilled_decoder.onnx (default: 24000)",
    )
    parser.add_argument(
        "--skip-quantize",
        action="store_true",
        help="Skip ONNX dynamic quantization (use when src-dir already has *_int8.onnx files)",
    )
    args = parser.parse_args()

    out_dir = package_onnx_pack(
        src_dir=args.src_dir,
        out_dir=args.out_dir,
        model_version=args.model_version,
        sampler_type=args.sampler_type,
        default_steps=args.steps,
        distilled_sample_rate=args.distilled_sample_rate,
        skip_quantize=args.skip_quantize,
    )
    print(f"[OK] Packaged Irodori ONNX model pack at: {out_dir}")
    print("Deploy to Terminal B (Galaxy S26 Ultra) with:")
    print(
        f"  adb push {out_dir}/. /sdcard/Android/data/com.wearai.localtts.server/files/models/irodori-tts-onnx/{args.model_version}/"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
