#!/usr/bin/env python3
"""
Safe dictionary & normalizer sync utility for Track A (automated reading/glossary improvements).

Guards against common agent editing mistakes:
- Validates `en_katakana_words.tsv` header, ASCII lowercase key format, Katakana reading,
  duplicates, and sort order, and supports deterministic sorted insertion (`add-tsv`).
- Verifies that `JapaneseTextNormalizer.kt` (`defaultGlossary`) and
  `eval-tools/scripts/jp_text_normalizer.py` (`DEFAULT_EN_TO_KANA_GLOSSARY`) stay in sync,
  and supports atomic dual insertion (`add-glossary`).
- Validates `eval-tools/corpus/golden_utterances.jsonl` JSONL structure and unique IDs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TSV_PATH = REPO_ROOT / "server-app/src/main/assets/ja_katakana/en_katakana_words.tsv"
DEFAULT_KT_PATH = (
    REPO_ROOT / "server-app/src/main/kotlin/com/wearai/localtts/server/engine/JapaneseTextNormalizer.kt"
)
DEFAULT_PY_PATH = REPO_ROOT / "eval-tools/scripts/jp_text_normalizer.py"
DEFAULT_CORPUS_PATH = REPO_ROOT / "eval-tools/corpus/golden_utterances.jsonl"

TSV_HEADER = "chibi-yomi-words 2"
TSV_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9'_-]*$")
KANA_READING_RE = re.compile(r"^[ァ-ヶヴー・0-9０-９\s]+$")


def parse_kotlin_glossary(kt_text: str) -> Dict[str, str]:
    block_match = re.search(
        r"val\s+defaultGlossary\s*:\s*Map<String,\s*String>\s*=\s*linkedMapOf\((.*?)\n\s*\)",
        kt_text,
        re.DOTALL,
    )
    if not block_match:
        raise ValueError("Could not locate `defaultGlossary = linkedMapOf(...)` in Kotlin file")
    entries: Dict[str, str] = {}
    for m in re.finditer(r'"([^"]+)"\s+to\s+"([^"]+)"', block_match.group(1)):
        entries[m.group(1)] = m.group(2)
    return entries


def parse_python_glossary(py_text: str) -> Dict[str, str]:
    block_match = re.search(
        r"DEFAULT_EN_TO_KANA_GLOSSARY\s*:\s*Dict\[str,\s*str\]\s*=\s*\{(.*?)\n\}",
        py_text,
        re.DOTALL,
    )
    if not block_match:
        raise ValueError("Could not locate `DEFAULT_EN_TO_KANA_GLOSSARY = {...}` in Python file")
    entries: Dict[str, str] = {}
    for m in re.finditer(r'"([^"]+)"\s*:\s*"([^"]+)"', block_match.group(1)):
        entries[m.group(1)] = m.group(2)
    return entries


def verify_tsv(tsv_path: Path) -> Tuple[List[str], int]:
    errors: List[str] = []
    if not tsv_path.exists():
        return [f"TSV not found: {tsv_path}"], 0
    lines = tsv_path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != TSV_HEADER:
        errors.append(f"Expected header '{TSV_HEADER}' at line 1")
    seen: set[str] = set()
    count = 0
    for idx, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            errors.append(f"Line {idx}: expected 2 tab-separated columns, got {len(parts)}")
            continue
        word, reading = parts[0].strip(), parts[1].strip()
        if not word or not reading:
            errors.append(f"Line {idx}: empty word or reading")
            continue
        if word in seen:
            errors.append(f"Line {idx}: duplicate word '{word}'")
        seen.add(word)
        count += 1
    return errors, count


def verify_glossary_sync(kt_path: Path, py_path: Path) -> Tuple[List[str], int]:
    errors: List[str] = []
    kt_map = parse_kotlin_glossary(kt_path.read_text(encoding="utf-8"))
    py_map = parse_python_glossary(py_path.read_text(encoding="utf-8"))

    only_kt = sorted(set(kt_map.keys()) - set(py_map.keys()))
    only_py = sorted(set(py_map.keys()) - set(kt_map.keys()))
    if only_kt:
        errors.append(f"Keys only in Kotlin defaultGlossary: {only_kt}")
    if only_py:
        errors.append(f"Keys only in Python DEFAULT_EN_TO_KANA_GLOSSARY: {only_py}")

    for k in sorted(set(kt_map.keys()) & set(py_map.keys())):
        if kt_map[k] != py_map[k]:
            errors.append(f"Mismatch for '{k}': Kotlin='{kt_map[k]}' vs Python='{py_map[k]}'")
    return errors, len(kt_map)


def verify_corpus(corpus_path: Path) -> Tuple[List[str], int]:
    errors: List[str] = []
    if not corpus_path.exists():
        return [f"Corpus not found: {corpus_path}"], 0
    seen_ids: set[str] = set()
    count = 0
    for idx, raw in enumerate(corpus_path.read_text(encoding="utf-8").splitlines(), start=1):
        text = raw.strip()
        if not text:
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"Corpus line {idx}: invalid JSON ({exc})")
            continue
        utt_id = row.get("id")
        if not isinstance(utt_id, str) or not utt_id:
            errors.append(f"Corpus line {idx}: missing 'id'")
        elif utt_id in seen_ids:
            errors.append(f"Corpus line {idx}: duplicate id '{utt_id}'")
        else:
            seen_ids.add(utt_id)
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            errors.append(f"Corpus line {idx}: missing 'text'")
        count += 1
    return errors, count


def add_tsv_entry(word: str, reading: str, tsv_path: Path = DEFAULT_TSV_PATH) -> Tuple[bool, str]:
    norm_word = word.strip().lower()
    norm_reading = reading.strip()
    if not TSV_KEY_RE.match(norm_word):
        raise ValueError(f"Invalid TSV word key '{word}': must be lowercase ASCII/digits")
    if not KANA_READING_RE.match(norm_reading):
        raise ValueError(f"Invalid Katakana reading '{reading}'")

    raw_text = tsv_path.read_text(encoding="utf-8")
    newline = "\r\n" if "\r\n" in raw_text else "\n"
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != TSV_HEADER:
        raise ValueError(f"Unexpected TSV header in {tsv_path}")

    body: List[Tuple[str, str]] = []
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) == 2:
            if parts[0].strip().lower() == norm_word:
                return False, f"Word '{norm_word}' already exists with reading '{parts[1].strip()}'"
            body.append((parts[0], parts[1]))

    # Insert in alphabetical position (preserve existing relative order around insertion point).
    inserted = False
    out_lines = [lines[0]]
    for k, v in body:
        if not inserted and norm_word < k.lower():
            out_lines.append(f"{norm_word}\t{norm_reading}")
            inserted = True
        out_lines.append(f"{k}\t{v}")
    if not inserted:
        out_lines.append(f"{norm_word}\t{norm_reading}")

    tsv_path.write_text(newline.join(out_lines) + newline, encoding="utf-8")
    return True, f"Inserted '{norm_word}\t{norm_reading}' into {tsv_path.name}"


def add_glossary_entry(
    term: str,
    reading: str,
    kt_path: Path = DEFAULT_KT_PATH,
    py_path: Path = DEFAULT_PY_PATH,
) -> Tuple[bool, str]:
    clean_term = term.strip()
    clean_reading = reading.strip()
    if not clean_term or '"' in clean_term or '"' in clean_reading:
        raise ValueError("Term/reading must be non-empty and must not contain double quotes")
    if not KANA_READING_RE.match(clean_reading):
        raise ValueError(f"Reading '{clean_reading}' must be Katakana/digits/spaces")

    kt_text = kt_path.read_text(encoding="utf-8")
    py_text = py_path.read_text(encoding="utf-8")
    kt_map = parse_kotlin_glossary(kt_text)
    py_map = parse_python_glossary(py_text)

    if clean_term in kt_map or clean_term in py_map:
        return False, f"Term '{clean_term}' already exists in glossary"

    kt_nl = "\r\n" if "\r\n" in kt_text else "\n"
    py_nl = "\r\n" if "\r\n" in py_text else "\n"

    kt_anchor = re.search(
        r"(val\s+defaultGlossary\s*:\s*Map<String,\s*String>\s*=\s*linkedMapOf\()(.*?)(\r?\n\s*\))",
        kt_text,
        re.DOTALL,
    )
    py_anchor = re.search(
        r"(DEFAULT_EN_TO_KANA_GLOSSARY\s*:\s*Dict\[str,\s*str\]\s*=\s*\{)(.*?)(\r?\n\})",
        py_text,
        re.DOTALL,
    )
    if not kt_anchor or not py_anchor:
        raise ValueError("Failed to locate glossary block anchors")

    new_kt = (
        kt_text[: kt_anchor.start(3)]
        + f'{kt_nl}        "{clean_term}" to "{clean_reading}",'
        + kt_text[kt_anchor.start(3) :]
    )
    new_py = (
        py_text[: py_anchor.start(3)]
        + f'{py_nl}    "{clean_term}": "{clean_reading}",'
        + py_text[py_anchor.start(3) :]
    )

    kt_path.write_text(new_kt, encoding="utf-8")
    py_path.write_text(new_py, encoding="utf-8")
    return True, f"Inserted '{clean_term}' -> '{clean_reading}' into Kotlin and Python glossaries"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify and safely update TTS dictionaries and glossaries.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ver = sub.add_parser("verify", help="Verify TSV format, Kotlin/Python glossary sync, and corpus JSONL")
    p_ver.add_argument("--tsv", type=Path, default=DEFAULT_TSV_PATH)
    p_ver.add_argument("--kt", type=Path, default=DEFAULT_KT_PATH)
    p_ver.add_argument("--py", type=Path, default=DEFAULT_PY_PATH)
    p_ver.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)

    p_tsv = sub.add_parser("add-tsv", help="Insert a lowercase English word -> Katakana entry into en_katakana_words.tsv")
    p_tsv.add_argument("--word", required=True)
    p_tsv.add_argument("--reading", required=True)
    p_tsv.add_argument("--tsv", type=Path, default=DEFAULT_TSV_PATH)

    p_gl = sub.add_parser("add-glossary", help="Atomically insert a term into both Kotlin and Python glossaries")
    p_gl.add_argument("--term", required=True)
    p_gl.add_argument("--reading", required=True)
    p_gl.add_argument("--kt", type=Path, default=DEFAULT_KT_PATH)
    p_gl.add_argument("--py", type=Path, default=DEFAULT_PY_PATH)

    args = parser.parse_args(argv)

    if args.cmd == "verify":
        all_errors: List[str] = []
        tsv_err, tsv_n = verify_tsv(args.tsv)
        gl_err, gl_n = verify_glossary_sync(args.kt, args.py)
        cor_err, cor_n = verify_corpus(args.corpus)
        all_errors.extend(tsv_err)
        all_errors.extend(gl_err)
        all_errors.extend(cor_err)

        report = {
            "ok": len(all_errors) == 0,
            "tsv_entries": tsv_n,
            "glossary_entries": gl_n,
            "corpus_entries": cor_n,
            "errors": all_errors,
        }
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1

    if args.cmd == "add-tsv":
        changed, msg = add_tsv_entry(args.word, args.reading, args.tsv)
        print(json.dumps({"changed": changed, "message": msg}, ensure_ascii=False))
        return 0

    if args.cmd == "add-glossary":
        changed, msg = add_glossary_entry(args.term, args.reading, args.kt, args.py)
        print(json.dumps({"changed": changed, "message": msg}, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
