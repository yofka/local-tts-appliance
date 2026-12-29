#!/usr/bin/env python3
"""
Official-compatible SpeechFreq-Yomi scoring and deterministic stratified subset builder.

Implements the exact kana normalization, long-vowel unification, Levenshtein
backtracking alignment, exact-match target reading scoring, subgroup aggregation,
and Spearman rank correlation used by SakanaAI/longtail-tts (`longtail_tts/scoring.py`),
while remaining pure Python standard library (Python 3.10+ compatible).

License notice:
  The SpeechFreq-Yomi dataset (`SakanaAI/speechfreq-yomi-bench`) is licensed under
  SpeechFreq-Yomi Evaluation License v1.0 (`speechfreq-yomi-eval-1.0`) for
  academic and commercial evaluation/benchmarking only. Do NOT feed benchmark
  items, misread words, or derived transcripts/audio into model training,
  fine-tuning, distillation, or pronunciation dictionaries/lexicons.
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
import unicodedata
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

DATASET_REPO_ID = "SakanaAI/speechfreq-yomi-bench"
DEFAULT_DATASET_REVISION = "f21029db61e706988a1dfa13ed29bc8795670eee"
DEFAULT_SUBSET_SIZE = 300
DEFAULT_SUBSET_SEED = 20261227

BY_FREQUENCY_FIELDS = ("bin", "zipf_median", "sentences", "correct", "missing", "accuracy")
BY_DECILE_FIELDS = ("band", "bins", "sentences", "correct", "missing", "accuracy")

# Each group maps a preceding kana to possible lengthenings. The first is canonical.
_LENGTHENINGS: Dict[str, str] = {
    kana: endings
    for row, endings in (
        ("あかがさざただなはばぱまやらわぁゃゎ", "あー"),
        ("いきぎしじちぢにひびぴみりゐぃ", "いー"),
        ("うくぐすずつづぬふぶぷむゆるぅゅゔ", "うー"),
        ("えけげせぜてでねへべぺめれゑぇ", "いえー"),
        ("おこごそぞとどのほぼぽもよろをぉょ", "うおー"),
    )
    for kana in row
}
_HIRAGANA = {i: i - 0x60 for i in range(ord("ァ"), ord("ヶ") + 1)}

SUBGROUPS = {
    "targeted": lambda row: bool(row.get("targeted")),
    "non_targeted": lambda row: not bool(row.get("targeted")),
    "absent": lambda row: int(row["bin"]) == 100,
    "rarest": lambda row: 0 <= int(row["bin"]) < 10,
    "proper": lambda row: row.get("stratum") == "proper",
    "minority_reading": lambda row: row.get("stratum") == "minority_reading",
    "regular": lambda row: row.get("stratum") == "regular",
}


def parse_speechfreq_rows(data: bytes) -> List[Dict[str, Any]]:
    """Parse `benchmark.jsonl` bytes into row dicts."""
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def parse_speechfreq_items(data: bytes) -> Dict[str, Dict[str, Any]]:
    """Parse `items.csv` bytes into item metadata keyed by `item_id`."""
    items: Dict[str, Dict[str, Any]] = {}
    for item in csv.DictReader(data.decode("utf-8").splitlines()):
        freq = (item.get("zipf_podcast_half_a") or "").strip()
        items[item["item_id"]] = {
            "targeted": bool(int(item["targeted"])),
            "stratum": item["stratum"],
            "zipf_podcast_half_a": float(freq) if freq else None,
        }
    return items


def join_benchmark_and_items(
    rows: Sequence[Mapping[str, Any]],
    items: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Join `benchmark.jsonl` rows with `items.csv` annotations by `item_id`."""
    joined: List[Dict[str, Any]] = []
    seen_ids = set()
    for raw in rows:
        row_id = str(raw["id"])
        if row_id in seen_ids:
            raise ValueError(f"Duplicate benchmark ID: {row_id}")
        seen_ids.add(row_id)
        item_id = row_id.rsplit("-", 1)[0]
        if item_id not in items:
            raise KeyError(f"Missing item_id '{item_id}' in items.csv for sentence '{row_id}'")
        merged = dict(raw)
        merged["item_id"] = item_id
        merged.update(items[item_id])
        joined.append(merged)
    return joined


def load_jsonl_rows(path: Path) -> List[Dict[str, Any]]:
    """Load pre-joined subset or benchmark JSONL from disk."""
    rows: List[Dict[str, Any]] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict) or "id" not in obj:
            raise ValueError(f"{path}:{line_no} is not a valid SpeechFreq-Yomi record")
        rows.append(obj)
    return rows


def write_jsonl_rows(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def bin_to_band(bin_num: int) -> str:
    if bin_num == 100:
        return "bin_100_absent"
    decile = (bin_num // 10) * 10
    suffix = "_rarest" if decile == 0 else ""
    return f"bin_{decile:02d}_{decile + 9:02d}{suffix}"


def _allocate_spread(total_slots: int, num_buckets: int) -> List[int]:
    """Deterministically spread `total_slots` as evenly as possible across `num_buckets`."""
    if num_buckets <= 0:
        return []
    base, rem = divmod(total_slots, num_buckets)
    counts = [base] * num_buckets
    if rem > 0:
        prev = 0
        for i in range(num_buckets):
            curr = ((i + 1) * rem) // num_buckets
            if curr > prev:
                counts[i] += 1
            prev = curr
    return counts


def build_stratified_subset(
    rows: Sequence[Mapping[str, Any]],
    size: int = DEFAULT_SUBSET_SIZE,
    seed: int = DEFAULT_SUBSET_SEED,
    prioritize_rare_strata: bool = True,
) -> List[Dict[str, Any]]:
    """
    Build a deterministic, frequency-stratified subset of SpeechFreq-Yomi sentences.

    For the default `size=300` over the full 101-bin dataset:
      - Selects 300 distinct items (1 sentence per item) covering ALL 101 bins (0..100).
      - `bin 100` (absent): 30 sentences (10% of subset).
      - `bin 0..9` (rarest): 30 sentences (exact 3 per bin).
      - `bin 10..99` (90 bins): 240 sentences (2-3 per bin, 26-27 per decile).
      - Within each bin, optionally reserves up to 1 slot for `minority_reading` / `proper`
        items when present so every subgroup has sufficient sample size without distorting
        frequency bin composition.

    When `size <= 0` or `size >= len(rows)`, returns all rows sorted by `(bin, id)`.
    """
    all_rows = [dict(r) for r in rows]
    if size <= 0 or size >= len(all_rows):
        return sorted(all_rows, key=lambda r: (int(r["bin"]), str(r["id"])))

    by_bin_items: Dict[int, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in all_rows:
        b = int(row["bin"])
        item_id = str(row.get("item_id") or str(row["id"]).rsplit("-", 1)[0])
        row["item_id"] = item_id
        by_bin_items[b][item_id].append(row)

    for b in by_bin_items:
        for item_id in by_bin_items[b]:
            by_bin_items[b][item_id].sort(key=lambda r: str(r["id"]))

    present_bins = sorted(by_bin_items.keys())
    observed_bins = [b for b in present_bins if 0 <= b <= 99]
    has_absent = 100 in by_bin_items

    # Step 1: Compute per-bin sentence quotas summing to `size`.
    quotas: Dict[int, int] = {b: 0 for b in present_bins}
    remaining = size

    if has_absent:
        absent_cap = sum(len(sents) for sents in by_bin_items[100].values())
        absent_target = max(1, round(size * 0.10)) if size >= 10 else 1
        quotas[100] = min(absent_cap, absent_target, remaining)
        remaining -= quotas[100]

    rarest_bins = [b for b in observed_bins if 0 <= b < 10]
    other_bins = [b for b in observed_bins if b >= 10]

    if remaining > 0 and observed_bins:
        if len(observed_bins) <= remaining and rarest_bins and other_bins:
            # Give rarest (bin 0-9) ~10% of total size (30 for size=300 -> 3/bin)
            rarest_target = max(len(rarest_bins), round(size * 0.10))
            rarest_target = min(rarest_target, remaining - len(other_bins))
            rarest_alloc = _allocate_spread(rarest_target, len(rarest_bins))
            for b, q in zip(rarest_bins, rarest_alloc):
                cap = sum(len(s) for s in by_bin_items[b].values())
                take = min(cap, q)
                quotas[b] = take
                remaining -= take

            other_alloc = _allocate_spread(remaining, len(other_bins))
            for b, q in zip(other_bins, other_alloc):
                cap = sum(len(s) for s in by_bin_items[b].values())
                take = min(cap, q)
                quotas[b] = take
                remaining -= take
        elif len(observed_bins) <= remaining:
            alloc = _allocate_spread(remaining, len(observed_bins))
            for b, q in zip(observed_bins, alloc):
                cap = sum(len(s) for s in by_bin_items[b].values())
                take = min(cap, q)
                quotas[b] = take
                remaining -= take
        else:
            # Fewer remaining slots than observed bins: pick evenly spaced bins.
            chosen_indices = [
                int(round(i * (len(observed_bins) - 1) / max(remaining - 1, 1)))
                for i in range(remaining)
            ]
            # Deduplicate while preserving spread
            used = set()
            for idx in chosen_indices:
                b = observed_bins[idx]
                if b not in used:
                    used.add(b)
                    quotas[b] += 1
                    remaining -= 1

    # Spillover refill if any bin hit capacity or deduplication left slots.
    if remaining > 0:
        for b in present_bins:
            if remaining <= 0:
                break
            cap = sum(len(s) for s in by_bin_items[b].values())
            room = cap - quotas[b]
            if room > 0:
                add = min(room, remaining)
                quotas[b] += add
                remaining -= add

    # Step 2: Sample `quotas[b]` sentences from each bin deterministically.
    selected: List[Dict[str, Any]] = []
    # Alternate whether minority_reading or proper gets first priority across bins.
    non_regular_toggle = 0

    for b in present_bins:
        q = quotas[b]
        if q <= 0:
            continue
        rng = random.Random(seed ^ (b * 1000003) ^ 0x5A3C9E1B)
        item_map = by_bin_items[b]
        all_item_ids = sorted(item_map.keys())

        minority_ids = [iid for iid in all_item_ids if item_map[iid][0].get("stratum") == "minority_reading"]
        proper_ids = [iid for iid in all_item_ids if item_map[iid][0].get("stratum") == "proper"]
        regular_ids = [
            iid
            for iid in all_item_ids
            if item_map[iid][0].get("stratum") not in ("minority_reading", "proper")
        ]
        rng.shuffle(minority_ids)
        rng.shuffle(proper_ids)
        rng.shuffle(regular_ids)

        chosen_items: List[str] = []
        chosen_set = set()

        if prioritize_rare_strata and q >= 2 and (minority_ids or proper_ids):
            # Reserve 1 slot in this bin for a rare stratum item (alternating minority/proper).
            first_pool, second_pool = (
                (minority_ids, proper_ids) if (non_regular_toggle % 2 == 0) else (proper_ids, minority_ids)
            )
            non_regular_toggle += 1
            pick_pool = first_pool if first_pool else second_pool
            if pick_pool:
                iid = pick_pool.pop(0)
                chosen_items.append(iid)
                chosen_set.add(iid)

        # Fill remaining distinct-item slots from remaining items in the bin.
        rest_pool = [iid for iid in (regular_ids + minority_ids + proper_ids) if iid not in chosen_set]
        rng.shuffle(rest_pool)
        need_distinct = min(q - len(chosen_items), len(rest_pool))
        chosen_items.extend(rest_pool[:need_distinct])

        # First pass: 1 randomly chosen sentence per distinct item.
        bin_selected: List[Dict[str, Any]] = []
        leftover_sentences: List[Dict[str, Any]] = []
        for iid in chosen_items:
            sents = list(item_map[iid])
            rng.shuffle(sents)
            bin_selected.append(sents[0])
            leftover_sentences.extend(sents[1:])

        # Second pass (only if quota > number of items in bin): take additional sentences.
        if len(bin_selected) < q and leftover_sentences:
            rng.shuffle(leftover_sentences)
            bin_selected.extend(leftover_sentences[: q - len(bin_selected)])

        selected.extend(bin_selected)

    selected.sort(key=lambda r: (int(r["bin"]), str(r["id"])))
    return selected


def summarize_subset(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return descriptive composition statistics for a dataset or subset."""
    by_band = Counter(bin_to_band(int(r["bin"])) for r in rows)
    by_stratum = Counter(str(r.get("stratum", "unknown")) for r in rows)
    by_source = Counter(str(r.get("source", "unknown")) for r in rows)
    unique_items = {str(r.get("item_id") or str(r["id"]).rsplit("-", 1)[0]) for r in rows}
    unique_bins = sorted({int(r["bin"]) for r in rows})
    return {
        "sentences": len(rows),
        "unique_items": len(unique_items),
        "unique_bins": len(unique_bins),
        "min_bin": unique_bins[0] if unique_bins else None,
        "max_bin": unique_bins[-1] if unique_bins else None,
        "targeted": sum(1 for r in rows if bool(r.get("targeted"))),
        "non_targeted": sum(1 for r in rows if not bool(r.get("targeted"))),
        "by_stratum": dict(sorted(by_stratum.items())),
        "by_band": dict(sorted(by_band.items())),
        "by_source": dict(sorted(by_source.items())),
    }


def _distance_rows(ref: str, hyp: str) -> Iterator[List[int]]:
    """Yield one Levenshtein DP row per reference prefix, starting with empty prefix."""
    previous = list(range(len(hyp) + 1))
    yield previous
    for i, source in enumerate(ref, 1):
        row = [i]
        for j, target in enumerate(hyp, 1):
            row.append(min(previous[j - 1] + (source != target), previous[j] + 1, row[-1] + 1))
        previous = row
        yield row


def levenshtein_matrix(ref: str, hyp: str) -> List[List[int]]:
    """Return Levenshtein distances between all prefixes, for backtracking alignments."""
    return list(_distance_rows(ref, hyp))


def edit_distance(ref: str, hyp: str) -> int:
    """Return the Levenshtein distance using space linear in the shorter string."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    (last_row,) = deque(_distance_rows(ref, hyp), maxlen=1)
    return last_row[-1]


def to_kana(text: str) -> str:
    """Apply NFKC, convert katakana to hiragana, and keep only `[ぁ-ゖー]`."""
    normalized = unicodedata.normalize("NFKC", text).translate(_HIRAGANA)
    return re.sub("[^ぁ-ゖー]", "", normalized)


def normalize_kana(kana: str) -> str:
    """Unify long-vowel and yotsugana spelling while preserving string offsets."""
    result: List[str] = []
    endings = ""
    for char in kana.replace("ぢ", "じ").replace("づ", "ず"):
        if char in endings:
            result.append(endings[0])
            endings = ""
        else:
            result.append(char)
            endings = _LENGTHENINGS.get(char, "")
    return "".join(result)


def align_target_span(ref: str, hyp: str, start: int, end: int) -> Tuple[str, float]:
    """Extract the target hypothesis span and sentence CER. Prefer diagonal, then deletion, on ties."""
    costs = levenshtein_matrix(ref, hyp)
    i, j = len(ref), len(hyp)
    span: List[str] = []
    while i > start and j:
        if costs[i][j] == costs[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            if i < end:
                span.append(hyp[j])
        elif costs[i][j] == costs[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
            if i < end:  # Only insertions strictly inside the target count.
                span.append(hyp[j])
    return "".join(reversed(span)), costs[-1][-1] / len(ref)


def score_one(row: Mapping[str, Any], transcript: Optional[str]) -> Dict[str, Any]:
    """Score a single sentence against its kana transcript (or None if missing)."""
    result: Dict[str, Any] = {
        "id": row["id"],
        "bin": int(row["bin"]),
        "band": bin_to_band(int(row["bin"])),
        "surface": row.get("surface", ""),
        "reading": row.get("reading", ""),
        "stratum": row.get("stratum", ""),
        "targeted": bool(row.get("targeted", False)),
        "missing": transcript is None,
        "correct": False,
        "matched": None,
        "target_hyp": None,
        "span_cer": None,
        "sent_cer": None,
    }
    if transcript is None:
        return result

    text = str(row["text"])
    left = int(row["target_start"])
    right = int(row["target_end"])
    if not 0 <= left < right <= len(text) or text[left:right] != row["surface"]:
        raise ValueError(f"{row['id']} has an invalid target span")
    if not all(isinstance(row.get(key), str) for key in ("prefix_kana", "suffix_kana")):
        raise ValueError(f"{row['id']} needs prefix_kana and suffix_kana from SpeechFreq-Yomi")

    target = to_kana(str(row["reading"]))
    if not target:
        raise ValueError(f"{row['id']} has an empty target reading")

    prefix_kana = str(row["prefix_kana"])
    suffix_kana = str(row["suffix_kana"])
    start = len(prefix_kana)
    end = start + len(target)
    ref = normalize_kana(prefix_kana + target + suffix_kana)
    hyp_norm = normalize_kana(to_kana(transcript))
    heard, sent_cer = align_target_span(ref, hyp_norm, start, end)
    expected = ref[start:end]
    correct = heard == expected
    result.update(
        correct=correct,
        matched=target if correct else None,
        target_hyp=heard,
        span_cer=0.0 if correct else edit_distance(expected, heard) / len(target),
        sent_cer=sent_cer,
    )
    return result


def _counts(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    correct = sum(1 for r in results if r["correct"])
    missing = sum(1 for r in results if r["missing"])
    scored = [r for r in results if not r["missing"]]
    mean_span_cer = (
        sum(float(r["span_cer"]) for r in scored if r["span_cer"] is not None) / len(scored)
        if scored
        else None
    )
    mean_sent_cer = (
        sum(float(r["sent_cer"]) for r in scored if r["sent_cer"] is not None) / len(scored)
        if scored
        else None
    )
    return {
        "sentences": len(results),
        "correct": correct,
        "missing": missing,
        "accuracy": (correct / len(results)) if results else None,
        "mean_span_cer": mean_span_cer,
        "mean_sent_cer": mean_sent_cer,
    }


def _summarize_by_frequency(
    rows: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    bins: Dict[int, List[Mapping[str, Any]]] = defaultdict(list)
    frequencies: Dict[int, Dict[str, float]] = defaultdict(dict)
    for row, res in zip(rows, results):
        number = int(row["bin"])
        bins[number].append(res)
        zipf = row.get("zipf_podcast_half_a")
        if zipf is not None:
            item_id = str(row.get("item_id") or str(row["id"]).rsplit("-", 1)[0])
            frequencies[number][item_id] = float(zipf)
    out: List[Dict[str, Any]] = []
    for number, group in sorted(bins.items()):
        vals = list(frequencies[number].values())
        c = _counts(group)
        out.append(
            {
                "bin": number,
                "zipf_median": median(vals) if vals else None,
                "sentences": c["sentences"],
                "correct": c["correct"],
                "missing": c["missing"],
                "accuracy": c["accuracy"],
            }
        )
    return out


def _summarize_by_decile(
    rows: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    bands: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    band_bins: Dict[str, set[int]] = defaultdict(set)
    for row, res in zip(rows, results):
        b = int(row["bin"])
        band = bin_to_band(b)
        bands[band].append(res)
        band_bins[band].add(b)
    out: List[Dict[str, Any]] = []
    for band in sorted(bands.keys()):
        c = _counts(bands[band])
        out.append(
            {
                "band": band,
                "bins": f"{min(band_bins[band])}-{max(band_bins[band])}",
                "sentences": c["sentences"],
                "correct": c["correct"],
                "missing": c["missing"],
                "accuracy": c["accuracy"],
            }
        )
    return out


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Compute 1-based average ranks for ties (matches scipy/statistics.correlation ranked)."""
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    """Compute Spearman's rank correlation (Python 3.10+ stdlib, exact match with 3.12 ranked)."""
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    dx = [a - mx for a in rx]
    dy = [b - my for b in ry]
    vx = sum(a * a for a in dx)
    vy = sum(b * b for b in dy)
    if vx <= 0.0 or vy <= 0.0:
        return None
    return sum(a * b for a, b in zip(dx, dy)) / math.sqrt(vx * vy)


def score_dataset(
    rows: Sequence[Mapping[str, Any]],
    transcripts: Mapping[str, str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Score every requested row, counting missing predictions as errors in the denominator.

    Returns `(per_sentence_results, summary_dict, by_frequency_rows, by_decile_rows)`.
    """
    results = [score_one(row, transcripts.get(str(row["id"]))) for row in rows]
    summary = _counts(results)
    summary["subgroups"] = {
        name: _counts([res for row, res in zip(rows, results) if include(row)])
        for name, include in SUBGROUPS.items()
    }
    by_frequency = _summarize_by_frequency(rows, results)
    by_decile = _summarize_by_decile(rows, results)
    observed = [b for b in by_frequency if b["zipf_median"] is not None and b["accuracy"] is not None]
    summary["spearman"] = spearman_correlation(
        [float(b["zipf_median"]) for b in observed],
        [float(b["accuracy"]) for b in observed],
    )
    summary["by_decile"] = by_decile
    return results, summary, by_frequency, by_decile
