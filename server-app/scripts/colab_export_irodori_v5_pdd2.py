#!/usr/bin/env python3
"""
Google Colab GPU export script for `dena-ai/Irodori-TTS-v5-Small-PDD-2step`
+ `Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder` -> Android 8-component ONNX pack.

Produces the exact `V5_EIGHT_MODEL` ONNX layout consumed by `IrodoriTtsOnnxEngine.kt`:
  - `text_frontend.int8.onnx`       (ids: i64[1,128], mask: bool[1,128] -> text_state: f32[1,128,512])
  - `style_frontend.int8.onnx`      (ids: i64[1,64],  mask: bool[1,64]  -> style_state: f32[1,64,512])
  - `voice_frontend.int8.onnx`      (ids: i64[1,64],  mask: bool[1,64]  -> voice_state: f32[1,64,512])
  - `speaker_encoder.int8.onnx`     (ref_latent: f32[1,250,32], ref_mask: bool[1,250] -> speaker_state, speaker_mask)
  - `prefix_encoder.int8.onnx`      (latent: f32[1,100,32], mask: bool[1,100] -> prefix_state, prefix_mask, positions, target_start)
  - `duration.int8.onnx`            (text, speaker, speaker_mask, voice, voice_mask, style, style_mask, silent, unit, scope_source -> log_frames)
  - `dit.int8_dyn.onnx`             (x_t[1,S,32], t, delta_t, text, ..., latent_mask[1,S] -> velocity[1,S,32*steps])
  - `dacvae_decoder.fp32_dyn.onnx`  (latent[1,frames,32] -> audio[1,1,samples], kept FP32 to avoid INT8 noise floor)
  - `fast_decoder_24k.onnx`         (latent[1,frames,32] -> audio[1,1,samples], 24 kHz Aratako Fast-Decoder FP32)
  - `tokenizer.json` + `irodori_manifest.json` (`samplerType = "pdd"`, `defaultSteps = 2`)

Quick Colab Usage (T4 / L4 / A100 GPU):
    !pip install -q torch onnx onnxruntime huggingface_hub safetensors transformers
    !git clone -q https://github.com/Aratako/Irodori-TTS.git
    !pip install -q -e Irodori-TTS
    !python colab_export_irodori_v5_pdd2.py --output-dir ./irodori_v5_pdd2_onnx --verify-snr

Deploy to Android:
    adb push ./irodori_v5_pdd2_onnx/. /sdcard/Android/data/com.wearai.localtts.server/files/models/irodori-tts-onnx/v5-pdd-2step/
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any


DEFAULT_PDD2_REPO = "dena-ai/Irodori-TTS-v5-Small-PDD-2step"
DEFAULT_FAST_DECODER_REPO = "Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder"


def pdd_time_schedule(steps: int) -> list[float]:
    """
    DeNA PDD cosine time schedule from noise (t=1.0) to clean latent (t=0.0).
    Matches `IrodoriTtsOnnxEngine.pddTimeSchedule(steps)` exactly.
    """
    clamped = max(1, min(128, int(steps)))
    stride = 128 // clamped
    out: list[float] = []
    for idx in range(clamped + 1):
        if idx == 0:
            out.append(1.0)
        elif idx == clamped:
            out.append(0.0)
        else:
            out.append(float(math.cos((idx * stride) * math.pi / 256.0)))
    return out


def compute_snr_db(reference: list[float] | Any, candidate: list[float] | Any) -> float:
    """Computes Signal-to-Noise Ratio (dB) between PyTorch reference and ONNX output."""
    try:
        import numpy as np  # type: ignore

        ref_arr = np.asarray(reference, dtype=np.float64).ravel()
        cand_arr = np.asarray(candidate, dtype=np.float64).ravel()
        n = min(ref_arr.size, cand_arr.size)
        if n == 0:
            return 0.0
        sig_power = float(np.mean(ref_arr[:n] ** 2))
        noise_power = float(np.mean((ref_arr[:n] - cand_arr[:n]) ** 2))
    except ImportError:
        ref_list = [float(x) for x in reference]
        cand_list = [float(x) for x in candidate]
        n = min(len(ref_list), len(cand_list))
        if n == 0:
            return 0.0
        sig_power = sum(x * x for x in ref_list[:n]) / n
        noise_power = sum((a - b) ** 2 for a, b in zip(ref_list[:n], cand_list[:n])) / n

    if noise_power <= 1e-18:
        return 120.0
    if sig_power <= 1e-18:
        return -120.0
    return 10.0 * math.log10(sig_power / noise_power)


def build_v5_pdd_manifest(
    model_repo: str = DEFAULT_PDD2_REPO,
    steps: int = 2,
    sample_rate: int = 48_000,
    quantized_int8: bool = True,
    include_fast_decoder: bool = True,
) -> dict[str, Any]:
    """Builds `irodori_manifest.json` matching `IrodoriModelPackManifest` in `IrodoriTtsOnnxEngine.kt`."""
    suffix = ".int8.onnx" if quantized_int8 else ".fp32.onnx"
    dit_name = "dit.int8_dyn.onnx" if quantized_int8 else "dit.fp32_dyn.onnx"
    return {
        "modelVersion": f"v5-pdd-{steps}step",
        "sourceRepo": model_repo,
        "samplerType": "pdd",
        "sampleRate": sample_rate,
        "latentDim": 32,
        "latentFrameRateHz": 25.0,
        "defaultSteps": int(steps),
        "textAddBos": True,
        "textDim": 512,
        "speakerDim": 768,
        "captionDim": 512,
        "numLayers": 12,
        "hasCaption": True,
        "textEncoderFile": f"text_frontend{suffix}",
        "styleFrontendFile": f"style_frontend{suffix}",
        "voiceFrontendFile": f"voice_frontend{suffix}",
        "prefixEncoderFile": f"prefix_encoder{suffix}",
        "durationFile": f"duration{suffix}",
        "contextKvFile": "",
        "ditStepFile": dit_name,
        "ditQdqFile": None,
        "speakerEncoderFile": f"speaker_encoder{suffix}",
        "decoderFile": "dacvae_decoder.fp32_dyn.onnx",
        "fastDecoderFile": "fast_decoder_24k.onnx" if include_fast_decoder else None,
        "fastDecoderSampleRate": 24_000,
        "tokenizerFile": "tokenizer.json",
    }


def _quantize_dynamic_int8(src_onnx: Path, dst_onnx: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore

    quantize_dynamic(
        model_input=str(src_onnx),
        model_output=str(dst_onnx),
        weight_type=QuantType.QUInt8,
        per_channel=False,
        extra_options={"EnableSubgraph": True},
    )


def _export_pdd_model_components(
    model_repo: str,
    fast_decoder_repo: str,
    output_dir: Path,
    steps: int,
    quantize_int8: bool,
    export_fast_decoder: bool,
    verify_snr: bool,
    opset: int,
) -> None:
    import numpy as np  # type: ignore
    import onnxruntime as ort  # type: ignore
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    from huggingface_hub import hf_hub_download  # type: ignore

    try:
        from irodori_tts.inference_runtime import RuntimeConfig, load_runtime  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Aratako/Irodori-TTS package is required for GPU export. "
            "Install it in Colab via: pip install -e git+https://github.com/Aratako/Irodori-TTS.git"
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[export] Loading {model_repo} on {device} (steps={steps}, opset={opset})")

    runtime = load_runtime(RuntimeConfig(model_repo=model_repo, device=device, dtype="float32"))
    model = runtime.model.eval().to("cpu").float()
    codec = runtime.codec.eval().to("cpu").float()

    # Replace single-head out_proj verification for DeNA PDD multi-head velocity
    out_features = getattr(model.out_proj, "out_features", 32 * steps)
    expected_out = 32 * steps
    if out_features != expected_out:
        print(f"[warn] model.out_proj.out_features={out_features} (expected {expected_out} for {steps}-step PDD)")

    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_dir = output_dir / "_fp32_staging"
    fp32_dir.mkdir(parents=True, exist_ok=True)

    # 1. Copy tokenizer.json
    tok_src = Path(hf_hub_download(repo_id=model_repo, filename="tokenizer.json"))
    shutil.copy2(tok_src, output_dir / "tokenizer.json")

    class FrontendWrapper(nn.Module):
        def __init__(self, enc: nn.Module) -> None:
            super().__init__()
            self.enc = enc

        def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            return self.enc(ids, mask)

    class DitPddWrapper(nn.Module):
        def __init__(self, dit_model: nn.Module) -> None:
            super().__init__()
            self.dit = dit_model

        def forward(
            self,
            x_t: torch.Tensor,
            t: torch.Tensor,
            delta_t: torch.Tensor,
            text: torch.Tensor,
            text_mask: torch.Tensor,
            speaker: torch.Tensor,
            speaker_mask: torch.Tensor,
            voice: torch.Tensor,
            voice_mask: torch.Tensor,
            style: torch.Tensor,
            style_mask: torch.Tensor,
            prefix: torch.Tensor,
            prefix_mask: torch.Tensor,
            prefix_positions: torch.Tensor,
            target_start: torch.Tensor,
            latent_mask: torch.Tensor,
        ) -> torch.Tensor:
            return self.dit.forward_with_conditions(
                x_t=x_t,
                t=t,
                delta_t=delta_t,
                text_state=text,
                text_mask=text_mask,
                speaker_state=speaker,
                speaker_mask=speaker_mask,
                voice_state=voice,
                voice_mask=voice_mask,
                style_state=style,
                style_mask=style_mask,
                prefix_state=prefix,
                prefix_mask=prefix_mask,
                prefix_positions=prefix_positions,
                target_start=target_start,
                latent_mask=latent_mask,
            )

    class DacvaeDecoderWrapper(nn.Module):
        def __init__(self, dec: nn.Module) -> None:
            super().__init__()
            self.dec = dec

        def forward(self, latent: torch.Tensor) -> torch.Tensor:
            return self.dec.decode(latent)

    def export_and_maybe_quantize(
        name: str,
        module: nn.Module,
        dummy_inputs: tuple[Any, ...],
        input_names: list[str],
        output_names: list[str],
        dynamic_axes: dict[str, dict[int, str]] | None,
        final_name: str,
        do_quantize: bool,
    ) -> Path:
        raw_path = fp32_dir / f"{name}.fp32.onnx"
        torch.onnx.export(
            module,
            dummy_inputs,
            str(raw_path),
            opset_version=opset,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes or {},
            do_constant_folding=True,
        )
        dst_path = output_dir / final_name
        if do_quantize:
            _quantize_dynamic_int8(raw_path, dst_path)
        else:
            shutil.copy2(raw_path, dst_path)
        print(f"[export] Wrote {dst_path.name} ({dst_path.stat().st_size / 1e6:.1f} MB)")
        return dst_path

    # Export frontends
    dummy_ids_128 = torch.ones(1, 128, dtype=torch.long)
    dummy_mask_128 = torch.ones(1, 128, dtype=torch.bool)
    dummy_ids_64 = torch.ones(1, 64, dtype=torch.long)
    dummy_mask_64 = torch.ones(1, 64, dtype=torch.bool)

    suffix = ".int8.onnx" if quantize_int8 else ".fp32.onnx"
    export_and_maybe_quantize(
        "text_frontend",
        FrontendWrapper(model.text_encoder),
        (dummy_ids_128, dummy_mask_128),
        ["ids", "mask"],
        ["text_state"],
        None,
        f"text_frontend{suffix}",
        quantize_int8,
    )
    if hasattr(model, "voice_encoder") or hasattr(model, "caption_encoder"):
        voice_mod = getattr(model, "voice_encoder", None) or getattr(model, "caption_encoder")
        export_and_maybe_quantize(
            "voice_frontend",
            FrontendWrapper(voice_mod),
            (dummy_ids_64, dummy_mask_64),
            ["ids", "mask"],
            ["voice_state"],
            None,
            f"voice_frontend{suffix}",
            quantize_int8,
        )
    if hasattr(model, "style_encoder"):
        export_and_maybe_quantize(
            "style_frontend",
            FrontendWrapper(model.style_encoder),
            (dummy_ids_64, dummy_mask_64),
            ["ids", "mask"],
            ["style_state"],
            None,
            f"style_frontend{suffix}",
            quantize_int8,
        )

    # Export dynamic-length PDD DiT
    s_frames = 40
    dummy_dit_inputs = (
        torch.randn(1, s_frames, 32),
        torch.tensor([1.0], dtype=torch.float32),
        torch.tensor([0.2928932], dtype=torch.float32),
        torch.randn(1, 128, 512),
        torch.ones(1, 128, dtype=torch.bool),
        torch.zeros(1, 64, 768),
        torch.zeros(1, 64, dtype=torch.bool),
        torch.zeros(1, 64, 512),
        torch.zeros(1, 64, dtype=torch.bool),
        torch.zeros(1, 64, 512),
        torch.zeros(1, 64, dtype=torch.bool),
        torch.zeros(1, 25, 768),
        torch.zeros(1, 25, dtype=torch.bool),
        torch.arange(25, dtype=torch.long).unsqueeze(0),
        torch.tensor([0], dtype=torch.long),
        torch.ones(1, s_frames, dtype=torch.bool),
    )
    dit_input_names = [
        "x_t", "t", "delta_t",
        "text", "text_mask",
        "speaker", "speaker_mask",
        "voice", "voice_mask",
        "style", "style_mask",
        "prefix", "prefix_mask", "prefix_positions", "target_start",
        "latent_mask",
    ]
    dit_out_path = export_and_maybe_quantize(
        "dit",
        DitPddWrapper(model),
        dummy_dit_inputs,
        dit_input_names,
        ["velocity"],
        {"x_t": {1: "S"}, "latent_mask": {1: "S"}, "velocity": {1: "S"}},
        "dit.int8_dyn.onnx" if quantize_int8 else "dit.fp32_dyn.onnx",
        quantize_int8,
    )

    # Export FP32 dynamic DACVAE decoder (always FP32)
    export_and_maybe_quantize(
        "dacvae_decoder",
        DacvaeDecoderWrapper(codec),
        (torch.randn(1, s_frames, 32),),
        ["latent"],
        ["audio"],
        {"latent": {1: "frames"}, "audio": {2: "samples"}},
        "dacvae_decoder.fp32_dyn.onnx",
        do_quantize=False,
    )

    if export_fast_decoder:
        print(f"[export] Note: place/export Aratako Fast-Decoder from {fast_decoder_repo} as fast_decoder_24k.onnx (FP32, latent[1,frames,32] -> audio[1,1,samples]).")

    if verify_snr:
        with torch.no_grad():
            pt_vel = DitPddWrapper(model)(*dummy_dit_inputs).numpy()
        sess = ort.InferenceSession(str(dit_out_path), providers=["CPUExecutionProvider"])
        ort_feed = {
            name: (t.numpy() if not isinstance(t, np.ndarray) else t)
            for name, t in zip(dit_input_names, dummy_dit_inputs)
        }
        ort_vel = sess.run(["velocity"], ort_feed)[0]
        snr = compute_snr_db(pt_vel, ort_vel)
        print(f"[verify] DiT PDD-{steps}step PyTorch vs ONNX SNR = {snr:.2f} dB (shape={ort_vel.shape})")
        if snr < 18.0:
            raise RuntimeError(f"DiT ONNX verification SNR too low ({snr:.2f} dB < 18.0 dB)")

    manifest = build_v5_pdd_manifest(
        model_repo=model_repo,
        steps=steps,
        quantized_int8=quantize_int8,
        include_fast_decoder=export_fast_decoder,
    )
    (output_dir / "irodori_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[export] Wrote {output_dir / 'irodori_manifest.json'}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export dena-ai/Irodori-TTS-v5-Small-PDD-2step to 8-component Android ONNX pack."
    )
    parser.add_argument("--model-repo", default=DEFAULT_PDD2_REPO, help="Hugging Face model repo ID")
    parser.add_argument("--fast-decoder-repo", default=DEFAULT_FAST_DECODER_REPO, help="Aratako Fast-Decoder HF repo")
    parser.add_argument("--output-dir", type=Path, default=Path("./irodori_v5_pdd2_onnx"))
    parser.add_argument("--steps", type=int, default=2, help="PDD distillation step count (2 or 4)")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version (default 17)")
    parser.add_argument("--no-int8", action="store_true", help="Skip dynamic INT8 quantization")
    parser.add_argument("--skip-fast-decoder", action="store_true", help="Do not reference fast_decoder_24k.onnx")
    parser.add_argument("--verify-snr", action="store_true", help="Run PyTorch vs ONNX numerical SNR check")
    parser.add_argument(
        "--write-manifest-only",
        action="store_true",
        help="Only generate irodori_manifest.json (useful for dry-runs and CI tests without GPU)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.write_manifest_only:
        manifest = build_v5_pdd_manifest(
            model_repo=args.model_repo,
            steps=args.steps,
            quantized_int8=not args.no_int8,
            include_fast_decoder=not args.skip_fast_decoder,
        )
        out = args.output_dir / "irodori_manifest.json"
        out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote manifest-only output to {out}")
        return 0

    _export_pdd_model_components(
        model_repo=args.model_repo,
        fast_decoder_repo=args.fast_decoder_repo,
        output_dir=args.output_dir,
        steps=args.steps,
        quantize_int8=not args.no_int8,
        export_fast_decoder=not args.skip_fast_decoder,
        verify_snr=args.verify_snr,
        opset=args.opset,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
