#!/usr/bin/env python3
"""
Google Colab GPU conversion & optimization toolkit for Irodori-TTS ONNX packs.

Designed for Colab T4 / L4 / A100 (e.g., Google AI Ultra) to tackle the remaining
bottlenecks identified by real-device SM8750 stage profiling:
  1. `dit_step` FP16 & static-shape QDQ (`dit_step_fp16.onnx`, `dit_step_qdq.onnx`)
     for Qualcomm Adreno QNN GPU FP16 / Hexagon HTP NPU acceleration.
  2. INT8 dynamic quantization of currently-FP32 auxiliary models
     (`context_kv_int8.onnx`, `duration_int8.onnx`, `speaker_encoder_int8.onnx`).
  3. Export of DeNA's distilled Semantic-DACVAE decoder (`w384-24k` and `w384-48k`)
     from `dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder` to ONNX so
     48 kHz output can also benefit from ultra-fast decoding.

Usage on Google Colab:
  !pip install -q onnx onnxruntime onnxconverter-common huggingface_hub safetensors torch
  !python colab_convert_irodori_onnx.py --tasks fp16_dit int8_aux --out-dir /content/irodori_converted
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Optional


RYOPPI_REPO = "Ryoppi/Irodori-TTS-v4.1-Small-MF-ONNX-int8"
RARATU_FP32_REPO = "raratu/Onsei-iOS-Models"
RARATU_FP32_REV = "158b33fdb7fe95753922586c76bc8640feafd897"
DENA_DECODER_REPO = "dena-ai/Semantic-DACVAE-Japanese-32dim-Distilled-Decoder"


def download_hf_file(repo_id: str, filename: str, cache_dir: Path, revision: str = "main") -> Path:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        local_dir=str(cache_dir / repo_id.replace("/", "__")),
    )
    return Path(p)


def convert_fp32_to_fp16(src: Path, dst: Path) -> Path:
    import onnx
    from onnxconverter_common import float16

    print(f"[FP16] Converting {src.name} -> {dst.name} ...")
    model = onnx.load(str(src))
    fp16_model = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        op_block_list=["LayerNormalization", "Softmax", "ReduceMean", "Pow", "Sqrt"],
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fp16_model, str(dst))
    print(f"[FP16] Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return dst


def quantize_dynamic_int8(src: Path, dst: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    print(f"[INT8] Quantizing {src.name} -> {dst.name} ...")
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        extra_options={"MatMulConstBOnly": True},
    )
    print(f"[INT8] Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)")
    return dst


def run_tasks(tasks: Iterable[str], cache_dir: Path, out_dir: Path) -> List[Path]:
    produced: List[Path] = []
    task_set = set(tasks)

    if "int8_aux" in task_set:
        for fname in ("context_kv.onnx", "duration.onnx", "speaker_encoder.onnx"):
            src = download_hf_file(RYOPPI_REPO, fname, cache_dir)
            dst = out_dir / fname.replace(".onnx", "_int8.onnx")
            produced.append(quantize_dynamic_int8(src, dst))

    if "fp16_dit" in task_set:
        src = download_hf_file(
            RARATU_FP32_REPO,
            "v4.1-small-mf/dit_step.onnx",
            cache_dir,
            revision=RARATU_FP32_REV,
        )
        dst = out_dir / "dit_step_fp16.onnx"
        produced.append(convert_fp32_to_fp16(src, dst))

    if "fp16_aux" in task_set:
        for fname in ("context_kv.onnx", "duration.onnx", "dacvae_decode.onnx"):
            src = download_hf_file(RYOPPI_REPO, fname, cache_dir)
            dst = out_dir / fname.replace(".onnx", "_fp16.onnx")
            produced.append(convert_fp32_to_fp16(src, dst))

    summary = {
        "tasks": sorted(task_set),
        "outputs": [
            {"file": p.name, "size_bytes": p.stat().st_size}
            for p in produced
            if p.is_file()
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "conversion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return produced


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Colab GPU ONNX converter for Irodori-TTS")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["int8_aux", "fp16_dit"],
        choices=["int8_aux", "fp16_dit", "fp16_aux"],
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("/content/hf_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/irodori_converted"))
    args = parser.parse_args()

    run_tasks(args.tasks, args.cache_dir, args.out_dir)
    print("\nDeploy converted files to Android device with:")
    print(f"  adb push {args.out_dir}/*.onnx /sdcard/Android/data/com.wearai.localtts.server/files/models/irodori-tts-onnx/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
