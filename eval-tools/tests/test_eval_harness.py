import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_models as bm  # noqa: E402
import generate_reference_voice as grv  # noqa: E402


class EvalHarnessTests(unittest.TestCase):
    def test_golden_corpus_loads_20_utterances(self) -> None:
        corpus_path = Path(__file__).resolve().parents[1] / "corpus" / "golden_utterances.jsonl"
        utterances = bm.load_corpus(corpus_path)
        self.assertEqual(len(utterances), 20)
        langs = {u.lang for u in utterances}
        self.assertIn("ja", langs)
        self.assertIn("en", langs)
        categories = {u.category for u in utterances}
        self.assertIn("code_switching", categories)

    def test_detects_digital_silence_bug(self) -> None:
        # 1 second of near-zero digital silence (MNN Issue #5062 regression guard)
        silent_pcm = bytes(24000 * 2)
        metrics = bm.analyze_pcm16(silent_pcm, sample_rate=24000)
        self.assertTrue(metrics.is_digital_silence)
        self.assertAlmostEqual(metrics.duration_ms, 1000.0, places=1)
        self.assertEqual(metrics.silence_ratio, 1.0)

    def test_analyzes_valid_speech_like_signal(self) -> None:
        sr = 24000
        samples = [int(0.3 * 32767 * math.sin(2 * math.pi * 220 * i / sr)) for i in range(sr)]
        pcm = struct.pack(f"<{len(samples)}h", *samples)
        metrics = bm.analyze_pcm16(pcm, sample_rate=sr)
        self.assertFalse(metrics.is_digital_silence)
        self.assertGreater(metrics.rms, 0.15)
        self.assertAlmostEqual(metrics.duration_ms, 1000.0, places=1)
        self.assertEqual(metrics.silence_ratio, 0.0)

    def test_benchmark_mock_generates_json_and_html_report(self) -> None:
        corpus_path = Path(__file__).resolve().parents[1] / "corpus" / "golden_utterances.jsonl"
        utterances = bm.load_corpus(corpus_path)[:3]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "bench"
            records = bm.run_benchmark([bm.MockSineAdapter()], utterances, out_dir)
            self.assertEqual(len(records), 3)
            for rec in records:
                self.assertIsNone(rec.error)
                self.assertFalse(rec.is_digital_silence)
                self.assertGreater(rec.audio_duration_ms, 500.0)
                self.assertTrue((out_dir / rec.wav_rel_path).exists())
            self.assertTrue((out_dir / "results.json").exists())
            html_content = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("mock_24k", html_content)
            self.assertIn("<audio controls", html_content)

    def test_dry_run_reference_voice_generator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "ref.wav"
            grv.generate_dry_run_wav(wav_path, sample_rate=24000, duration_sec=1.5)
            metrics = bm.analyze_wav(wav_path)
            self.assertFalse(metrics.is_digital_silence)
            self.assertAlmostEqual(metrics.duration_ms, 1500.0, places=1)


if __name__ == "__main__":
    unittest.main()
