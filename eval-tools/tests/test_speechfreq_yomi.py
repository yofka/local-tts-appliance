import asyncio
import hashlib
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_speechfreq_yomi as bsy  # noqa: E402
import speechfreq_yomi_scoring as sfy  # noqa: E402


def _make_synthetic_dataset(items_per_bin: int = 50, sents_per_item: int = 3) -> List[Dict[str, Any]]:
    """Build a synthetic dataset matching SpeechFreq-Yomi's 101-bin, 5050-item layout."""
    rows: List[Dict[str, Any]] = []
    for b in range(101):
        for i in range(1, items_per_bin + 1):
            item_id = f"b{b:03d}-i{i:02d}"
            if b == 100:
                stratum = "regular"
                zipf = None
            elif i == 1 and b >= 10:
                stratum = "minority_reading"
                zipf = 1.0 + b * 0.05
            elif i == 2:
                stratum = "proper"
                zipf = 1.0 + b * 0.05
            else:
                stratum = "regular"
                zipf = 1.0 + b * 0.05
            targeted = (i % 7 == 0)
            for s in range(1, sents_per_item + 1):
                rows.append(
                    {
                        "id": f"{item_id}-s{s}",
                        "item_id": item_id,
                        "text": f"これは綴織の例文です{s}。",
                        "target_start": 3,
                        "target_end": 5,
                        "surface": "綴織",
                        "reading": "つづれおり",
                        "bin": b,
                        "source": "ja_wiki",
                        "text_license": "cc-by-sa-4.0",
                        "prefix_kana": "これわ",
                        "suffix_kana": "のれいぶんです",
                        "targeted": targeted,
                        "stratum": stratum,
                        "zipf_podcast_half_a": zipf,
                    }
                )
    return rows


def _encode_ltts_frame(pcm: bytes, sr: int = 24000, seg: int = 0, seq: int = 0, flags: int = 3) -> bytes:
    header = struct.pack("<IHHiiii", bsy.LTTS_MAGIC, 1, flags, 0x12345678, seg, seq, sr)
    return header + pcm


class SpeechFreqYomiScoringTests(unittest.TestCase):
    def test_readme_example_exact_and_long_vowel_normalization(self) -> None:
        row = {
            "id": "b000-i14-s3",
            "item_id": "b000-i14",
            "text": "牡丹と菊の模様が綴織され、金具には二羽の蝶がデザインされている。",
            "target_start": 8,
            "target_end": 10,
            "surface": "綴織",
            "reading": "つづれおり",
            "bin": 0,
            "prefix_kana": "ぼたんときくのもようが",
            "suffix_kana": "されかなぐにわふたわのちょうがでざいんされている",
            "targeted": True,
            "stratum": "regular",
            "zipf_podcast_half_a": 1.12,
        }
        # Katakana ASR output with `づ` -> `ず` and long-vowel `チョー` vs `ちょう`
        asr_kana = "ボタン ト キク ノ モヨー ガ ツズレオリ サレ、カナグ ニ ワ フタワ ノ チョー ガ デザイン サレテ イル。"
        res = sfy.score_one(row, asr_kana)
        self.assertFalse(res["missing"])
        self.assertTrue(res["correct"])
        self.assertEqual(res["matched"], "つづれおり")
        self.assertEqual(res["span_cer"], 0.0)
        self.assertEqual(res["sent_cer"], 0.0)

    def test_wrong_reading_and_missing_output(self) -> None:
        row = {
            "id": "b100-i01-s1",
            "item_id": "b100-i01",
            "text": "庭に山茶花が咲いた。",
            "target_start": 2,
            "target_end": 5,
            "surface": "山茶花",
            "reading": "さざんか",
            "bin": 100,
            "prefix_kana": "にわに",
            "suffix_kana": "がさいた",
            "targeted": False,
            "stratum": "regular",
            "zipf_podcast_half_a": None,
        }
        wrong = sfy.score_one(row, "ニワニヤマチャバナガサイタ")
        self.assertFalse(wrong["correct"])
        self.assertIsNone(wrong["matched"])
        self.assertGreater(wrong["span_cer"], 0.5)

        missing = sfy.score_one(row, None)
        self.assertTrue(missing["missing"])
        self.assertFalse(missing["correct"])
        self.assertIsNone(missing["span_cer"])

    def test_spearman_correlation_matches_known_values(self) -> None:
        self.assertAlmostEqual(sfy.spearman_correlation([1, 2, 3, 4], [10, 20, 30, 40]) or 0.0, 1.0, places=6)
        self.assertAlmostEqual(sfy.spearman_correlation([1, 2, 3, 4], [40, 30, 20, 10]) or 0.0, -1.0, places=6)
        # Tied values should yield valid correlation without raising
        r = sfy.spearman_correlation([1, 2, 3, 4, 5], [0.5, 0.5, 0.7, 0.9, 0.9])
        self.assertIsNotNone(r)
        self.assertGreater(r or 0.0, 0.9)
        # Constant vector -> None
        self.assertIsNone(sfy.spearman_correlation([1, 2, 3], [1.0, 1.0, 1.0]))

    def test_stratified_subset_300_covers_all_101_bins_deterministically(self) -> None:
        full_rows = _make_synthetic_dataset(items_per_bin=50, sents_per_item=3)
        self.assertEqual(len(full_rows), 15150)

        sub1 = sfy.build_stratified_subset(full_rows, size=300, seed=20261227)
        sub2 = sfy.build_stratified_subset(full_rows, size=300, seed=20261227)
        self.assertEqual([r["id"] for r in sub1], [r["id"] for r in sub2])
        self.assertEqual(len(sub1), 300)

        summary = sfy.summarize_subset(sub1)
        self.assertEqual(summary["sentences"], 300)
        self.assertEqual(summary["unique_items"], 300)
        self.assertEqual(summary["unique_bins"], 101)
        self.assertEqual(summary["min_bin"], 0)
        self.assertEqual(summary["max_bin"], 100)
        self.assertEqual(summary["by_band"]["bin_100_absent"], 30)
        self.assertEqual(summary["by_band"]["bin_00_09_rarest"], 30)
        # Rare strata prioritization ensures meaningful representation of both proper & minority_reading
        self.assertGreaterEqual(summary["by_stratum"]["proper"], 25)
        self.assertGreaterEqual(summary["by_stratum"]["minority_reading"], 25)


class SpeechFreqYomiEndToEndTests(unittest.TestCase):
    def test_mock_ws_synthesize_resume_score_and_compare(self) -> None:
        import websockets

        mini_rows = [
            {
                "id": "b000-i01-s1",
                "item_id": "b000-i01",
                "text": "庭に綴織を飾る。",
                "target_start": 2,
                "target_end": 4,
                "surface": "綴織",
                "reading": "つづれおり",
                "bin": 0,
                "prefix_kana": "にわに",
                "suffix_kana": "おかざる",
                "targeted": True,
                "stratum": "regular",
                "zipf_podcast_half_a": 1.0,
            },
            {
                "id": "b050-i01-s1",
                "item_id": "b050-i01",
                "text": "東京の天気は晴れ。",
                "target_start": 0,
                "target_end": 2,
                "surface": "東京",
                "reading": "とうきょう",
                "bin": 50,
                "prefix_kana": "",
                "suffix_kana": "のてんきわはれ",
                "targeted": False,
                "stratum": "proper",
                "zipf_podcast_half_a": 4.2,
            },
            {
                "id": "b100-i01-s1",
                "item_id": "b100-i01",
                "text": "山茶花が咲く。",
                "target_start": 0,
                "target_end": 3,
                "surface": "山茶花",
                "reading": "さざんか",
                "bin": 100,
                "prefix_kana": "",
                "suffix_kana": "がさく",
                "targeted": True,
                "stratum": "regular",
                "zipf_podcast_half_a": None,
            },
        ]

        sr = 24000
        tone_pcm = b"".join(
            struct.pack("<h", int(0.25 * 32767 * math.sin(2 * math.pi * 220 * i / sr)))
            for i in range(sr // 4)
        )
        synth_calls = 0

        async def _run_all() -> None:
            nonlocal synth_calls

            async def handler(ws: Any) -> None:
                nonlocal synth_calls
                await ws.send(
                    json.dumps(
                        {
                            "type": "hello",
                            "activeEngine": "mock-pcm",
                            "availableVoices": [],
                            "sampleRate": sr,
                            "thermalState": "NONE",
                        }
                    )
                )
                async for raw in ws:
                    req = json.loads(raw)
                    if req.get("type") == "synthesize":
                        synth_calls += 1
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "segment_start",
                                    "uttId": req["uttId"],
                                    "segIndex": req["segIndex"],
                                    "sampleRate": sr,
                                }
                            )
                        )
                        await ws.send(_encode_ltts_frame(tone_pcm, sr=sr, seg=req["segIndex"], seq=0))
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "segment_end",
                                    "uttId": req["uttId"],
                                    "segIndex": req["segIndex"],
                                }
                            )
                        )

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                run_a = root / "engine_a"
                run_b = root / "engine_b"
                async with websockets.serve(handler, "127.0.0.1", 0) as server:
                    port = server.sockets[0].getsockname()[1]
                    ws_url = f"ws://127.0.0.1:{port}/v1/tts/stream"

                    stats1 = await bsy.run_synthesis_loop(mini_rows, run_a, ws_url=ws_url)
                    self.assertEqual(stats1["synthesized"], 3)
                    self.assertEqual(stats1["skipped"], 0)
                    self.assertEqual(stats1["errors"], 0)
                    self.assertEqual(synth_calls, 3)

                    # Second run must resume cleanly and skip all 3 completed WAVs.
                    stats2 = await bsy.run_synthesis_loop(mini_rows, run_a, ws_url=ws_url)
                    self.assertEqual(stats2["synthesized"], 0)
                    self.assertEqual(stats2["skipped"], 3)
                    self.assertEqual(synth_calls, 3)

                # Write verified transcripts for engine_a (3/3 correct) and G2P-style transcripts for engine_b (1/3)
                t_a = []
                kana_a = {
                    "b000-i01-s1": "ニワニツズレオリオカザル",
                    "b050-i01-s1": "トーキョーノテンキワハレ",
                    "b100-i01-s1": "サザンカガサク",
                }
                for row in mini_rows:
                    rid = row["id"]
                    digest = hashlib.sha256((run_a / "wav" / f"{rid}.wav").read_bytes()).hexdigest()
                    t_a.append({"id": rid, "kana": kana_a[rid], "wav_sha256": digest})
                sfy.write_jsonl_rows(run_a / "transcripts.jsonl", t_a)

                sum_a = bsy.score_run(mini_rows, run_a, run_name="engine_a")
                self.assertEqual(sum_a["correct"], 3)
                self.assertEqual(sum_a["missing"], 0)
                self.assertAlmostEqual(sum_a["accuracy"], 1.0)
                self.assertIn("synthesis", sum_a)
                self.assertEqual(sum_a["synthesis"]["digital_silence_count"], 0)
                self.assertTrue((run_a / "report.html").is_file())
                self.assertTrue((run_a / "by_frequency.csv").is_file())
                self.assertTrue((run_a / "by_decile.csv").is_file())

                run_b.mkdir(parents=True, exist_ok=True)
                sfy.write_jsonl_rows(
                    run_b / "transcripts.jsonl",
                    [
                        {"id": "b000-i01-s1", "kana": "ニワニテツオリオカザル"},
                        {"id": "b050-i01-s1", "kana": "トウキョウノテンキワハレ"},
                        # b100-i01-s1 intentionally missing -> counts as error
                    ],
                )
                sum_b = bsy.score_run(mini_rows, run_b, verify_wav_sha256=False, run_name="engine_b")
                self.assertEqual(sum_b["correct"], 1)
                self.assertEqual(sum_b["missing"], 1)
                self.assertAlmostEqual(sum_b["accuracy"], 1.0 / 3.0)

                cmp_dir = root / "comparison"
                comp = bsy.compare_runs([("engine_a", run_a), ("engine_b", run_b)], cmp_dir)
                self.assertEqual(len(comp["runs"]), 2)
                self.assertEqual(comp["runs"][0]["name"], "engine_a")
                self.assertTrue((cmp_dir / "comparison_report.html").is_file())
                html_text = (cmp_dir / "comparison_report.html").read_text(encoding="utf-8")
                self.assertIn("engine_a", html_text)
                self.assertIn("engine_b", html_text)

        asyncio.run(_run_all())


if __name__ == "__main__":
    unittest.main()
