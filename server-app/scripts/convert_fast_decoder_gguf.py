#!/usr/bin/env python3
"""
Converts Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder weights.pth
into nyosegawa/irodori-cpu compatible `fast-24k.gguf` and verifies exact SHA-256.

Matches `irodori::fast_weights()` and `irodori::GgufWriter` byte-for-byte.
"""

from __future__ import annotations

import argparse
import hashlib
import struct
from pathlib import Path

SLICE_START = 109460032
SLICE_END_INCLUSIVE = 146439495
SLICE_LEN = SLICE_END_INCLUSIVE - SLICE_START + 1  # 36,979,464 bytes
EXPECTED_SLICE_SHA256 = "33e334342605e2ae3374aea0a0da0b47a51da34c9f883fe07278762a8584db35"
EXPECTED_GGUF_SHA256 = "028131a0b7e32c63454a33122a89f585383e84fc6d8dac38aaa89472448ee257"

DIM = 256
HIDDEN = 1152
HEAD = 32
FFT = 1280
ALIGNMENT = 32


def fast_weights() -> list[tuple[str, int, int]]:
    weights: list[tuple[str, int, int]] = [
        ("in_proj.weight", 32, DIM),
        ("in_proj.bias", DIM, 0),
    ]
    for i in range(8):
        p = f"layers.{i}."
        if i in (2, 4, 6):
            for name in ("q", "k", "v", "o", "g"):
                out_dim = 8 if name == "g" else (64 if name in ("k", "v") else DIM)
                weights.append((f"{p}self_attn.{name}_proj.weight", DIM, out_dim))
            for name in ("q", "k"):
                weights.append((f"{p}self_attn.{name}_norm.weight", HEAD, 0))
        else:
            weights.append((f"{p}conv.in_proj.weight", DIM, 3 * DIM))
            weights.append((f"{p}conv.conv.weight", DIM * 7, 0))
            weights.append((f"{p}conv.out_proj.weight", DIM, DIM))
        weights.append((f"{p}feed_forward.w1.weight", DIM, HIDDEN))
        weights.append((f"{p}feed_forward.w3.weight", DIM, HIDDEN))
        weights.append((f"{p}feed_forward.w2.weight", HIDDEN, DIM))
        for name in ("operator", "post_operator", "ffn", "post_ffn"):
            weights.append((f"{p}{name}_norm.weight", DIM, 0))
    weights.append(("norm.weight", DIM, 0))
    weights.append(("head.weight", DIM, FFT + 2))
    weights.append(("head.bias", FFT + 2, 0))
    return weights


def _pad(buf: bytearray) -> None:
    rem = len(buf) % ALIGNMENT
    if rem:
        buf.extend(b"\x00" * (ALIGNMENT - rem))


def convert_fast_decoder(pth_path: Path, out_gguf: Path, verify_sha256: bool = True) -> str:
    raw_size = pth_path.stat().st_size
    with pth_path.open("rb") as f:
        if raw_size == SLICE_LEN:
            blob = f.read()
        else:
            f.seek(SLICE_START)
            blob = f.read(SLICE_LEN)

    if len(blob) != SLICE_LEN:
        raise RuntimeError(f"Expected {SLICE_LEN} bytes for fast decoder slice, got {len(blob)}")

    slice_sha = hashlib.sha256(blob).hexdigest()
    if verify_sha256 and slice_sha != EXPECTED_SLICE_SHA256:
        raise RuntimeError(f"Slice SHA-256 mismatch: got {slice_sha}, expected {EXPECTED_SLICE_SHA256}")

    kvs = bytearray()
    kv_count = 0

    def put_str(s: str) -> None:
        b = s.encode("utf-8")
        kvs.extend(struct.pack("<Q", len(b)))
        kvs.extend(b)

    # general.architecture = "irodori-lfm" (kString = 8)
    put_str("general.architecture")
    kvs.extend(struct.pack("<I", 8))
    put_str("irodori-lfm")
    kv_count += 1

    # speech.sample_rate = 24000 (kU32 = 4)
    put_str("speech.sample_rate")
    kvs.extend(struct.pack("<I", 4))
    kvs.extend(struct.pack("<I", 24000))
    kv_count += 1

    tensors = bytearray()
    data = bytearray()
    tensor_count = 0
    pos = 0

    for name, ne0, ne1 in fast_weights():
        n_bytes = ne0 * (ne1 if ne1 else 1) * 4
        chunk = blob[pos : pos + n_bytes]
        if len(chunk) != n_bytes:
            raise RuntimeError(f"Truncated tensor {name}: needed {n_bytes}, got {len(chunk)}")
        pos += n_bytes + 128  # 128-byte ZIP local header/padding between records

        name_b = name.encode("utf-8")
        tensors.extend(struct.pack("<Q", len(name_b)))
        tensors.extend(name_b)
        if ne1:
            tensors.extend(struct.pack("<I", 2))
            tensors.extend(struct.pack("<q", ne0))
            tensors.extend(struct.pack("<q", ne1))
        else:
            tensors.extend(struct.pack("<I", 1))
            tensors.extend(struct.pack("<q", ne0))
        tensors.extend(struct.pack("<I", 0))  # DType::F32
        tensors.extend(struct.pack("<Q", len(data)))

        data.extend(chunk)
        _pad(data)
        tensor_count += 1

    header = bytearray(b"GGUF")
    header.extend(struct.pack("<I", 3))
    header.extend(struct.pack("<q", tensor_count))
    header.extend(struct.pack("<q", kv_count))
    header.extend(kvs)
    header.extend(tensors)
    _pad(header)

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    with out_gguf.open("wb") as out_f:
        out_f.write(header)
        out_f.write(data)

    gguf_sha = hashlib.sha256(out_gguf.read_bytes()).hexdigest()
    if verify_sha256 and gguf_sha != EXPECTED_GGUF_SHA256:
        raise RuntimeError(f"GGUF SHA-256 mismatch: got {gguf_sha}, expected {EXPECTED_GGUF_SHA256}")
    return gguf_sha


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Aratako fast decoder weights.pth to fast-24k.gguf")
    parser.add_argument("--input", required=True, type=Path, help="Path to weights.pth (or raw 36,979,464-byte slice)")
    parser.add_argument("--output", required=True, type=Path, help="Output path for fast-24k.gguf")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification")
    args = parser.parse_args()

    sha = convert_fast_decoder(args.input, args.output, verify_sha256=not args.no_verify)
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} bytes) sha256={sha}")


if __name__ == "__main__":
    main()
