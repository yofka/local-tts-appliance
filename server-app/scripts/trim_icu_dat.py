#!/usr/bin/env python3
"""
Trim an ICU common data package (icudt78l.dat, little-endian CmnD format) to only
the items listed in a data.lst file, without requiring a host-built `icupkg` binary.

This enables pure cross-compilation of NeuTTS Mini 1 for Android on Windows using
only Android NDK + CMake + Ninja + Python 3.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path


def align16(n: int) -> int:
    return (n + 15) & ~15


def parse_icu_common_dat(blob: bytes) -> tuple[bytes, str, dict[str, bytes]]:
    if len(blob) < 32:
        raise ValueError(f"ICU .dat too small: {len(blob)} bytes")
    header_size, magic1, magic2 = struct.unpack_from("<HBB", blob, 0)
    if magic1 != 0xDA or magic2 != 0x27:
        raise ValueError(f"Invalid ICU .dat magic: {magic1:#x} {magic2:#x}")

    info_size, _reserved, is_big_endian, charset_family, sizeof_uchar, _res_b = struct.unpack_from(
        "<HHBBBB", blob, 4
    )
    data_format = blob[12:16]
    if is_big_endian != 0 or charset_family != 0 or sizeof_uchar != 2:
        raise ValueError(
            f"Unsupported ICU .dat platform header: big_endian={is_big_endian}, charset={charset_family}"
        )
    if data_format != b"CmnD":
        raise ValueError(f"Expected CmnD common data package, got {data_format!r}")

    header = blob[:header_size]
    toc_base = header_size
    (entry_count,) = struct.unpack_from("<I", blob, toc_base)

    entries: list[tuple[str, int]] = []
    pos = toc_base + 4
    for _ in range(entry_count):
        name_off, data_off = struct.unpack_from("<II", blob, pos)
        pos += 8
        name_start = toc_base + name_off
        name_end = blob.index(b"\x00", name_start)
        name = blob[name_start:name_end].decode("ascii")
        entries.append((name, data_off))

    # Determine each entry's byte length using the next data offset (entries are sorted by data_off in ICU .dat)
    by_offset = sorted(
        [(data_off, idx) for idx, (_, data_off) in enumerate(entries)],
        key=lambda x: x[0],
    )
    lengths: dict[int, int] = {}
    data_total = len(blob) - toc_base
    for rank, (off, idx) in enumerate(by_offset):
        next_off = by_offset[rank + 1][0] if rank + 1 < len(by_offset) else data_total
        lengths[idx] = next_off - off

    prefix = ""
    items: dict[str, bytes] = {}
    for idx, (full_name, data_off) in enumerate(entries):
        if "/" in full_name and not prefix:
            prefix = full_name.split("/", 1)[0] + "/"
        rel_name = full_name[len(prefix) :] if prefix and full_name.startswith(prefix) else full_name
        start = toc_base + data_off
        end = start + lengths[idx]
        items[rel_name] = blob[start:end]

    return header, prefix, items


def build_icu_common_dat(header: bytes, prefix: str, selected: list[tuple[str, bytes]]) -> bytes:
    # ICU binary search requires TOC entries sorted lexicographically by full ASCII name.
    ordered = sorted(
        [(prefix + name, payload) for name, payload in selected],
        key=lambda kv: kv[0].encode("ascii"),
    )
    entry_count = len(ordered)
    toc_header_size = 4 + entry_count * 8

    name_table = bytearray()
    name_offsets: list[int] = []
    for full_name, _ in ordered:
        name_offsets.append(toc_header_size + len(name_table))
        name_table.extend(full_name.encode("ascii") + b"\x00")

    data_cursor = align16(toc_header_size + len(name_table))
    name_pad = data_cursor - (toc_header_size + len(name_table))

    data_offsets: list[int] = []
    payload_buf = bytearray()
    for _, payload in ordered:
        data_offsets.append(data_cursor)
        payload_buf.extend(payload)
        padded = align16(len(payload))
        if padded > len(payload):
            payload_buf.extend(b"\x00" * (padded - len(payload)))
        data_cursor += padded

    out = bytearray(header)
    out.extend(struct.pack("<I", entry_count))
    for n_off, d_off in zip(name_offsets, data_offsets):
        out.extend(struct.pack("<II", n_off, d_off))
    out.extend(name_table)
    out.extend(b"\x00" * name_pad)
    out.extend(payload_buf)
    return bytes(out)


def main() -> int:
    parser = argparse.ArgumentParser(description="Trim ICU common .dat using data.lst")
    parser.add_argument("--in-dat", required=True, type=Path, help="Input icudt78l.dat")
    parser.add_argument("--list", required=True, type=Path, help="Path to data.lst")
    parser.add_argument("--out-dat", required=True, type=Path, help="Output trimmed icudt78l.dat")
    args = parser.parse_args()

    wanted = [
        line.strip().replace("\\", "/")
        for line in args.list.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    if not wanted:
        raise ValueError(f"No items found in {args.list}")

    blob = args.in_dat.read_bytes()
    header, prefix, items = parse_icu_common_dat(blob)

    missing = [name for name in wanted if name not in items]
    if missing:
        raise KeyError(f"Items missing from {args.in_dat}: {missing}")

    selected = [(name, items[name]) for name in wanted]
    trimmed = build_icu_common_dat(header, prefix, selected)

    # Round-trip verify
    _, verify_prefix, verify_items = parse_icu_common_dat(trimmed)
    if verify_prefix != prefix or sorted(verify_items.keys()) != sorted(wanted):
        raise AssertionError("Round-trip verification of trimmed ICU .dat failed")
    for name, orig in selected:
        if verify_items[name][: len(orig)] != orig:
            raise AssertionError(f"Payload mismatch for {name}")

    args.out_dat.parent.mkdir(parents=True, exist_ok=True)
    args.out_dat.write_bytes(trimmed)
    print(
        f"[trim_icu_dat] {args.in_dat.name}: {len(items)} -> {len(selected)} items "
        f"({len(blob) / 1024 / 1024:.2f} MB -> {len(trimmed) / 1024:.1f} KB) -> {args.out_dat}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
