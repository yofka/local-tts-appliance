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
import jp_text_normalizer as jtn  # noqa: E402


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

    def test_jp_normalizer_handles_units_symbols_and_english_glossary(self) -> None:
        raw = "Galaxy S26 Ultra の USB-C で 48kHz、遅延は 120ms、バッテリーは 78%、15:30 に ¥1,500 です。"
        out = jtn.normalize_for_irodori(raw)
        self.assertIn("ギャラクシー エス26 ウルトラ", out)
        self.assertIn("ユーエスビー シー", out)
        self.assertIn("48キロヘルツ", out)
        self.assertIn("120ミリ秒", out)
        self.assertIn("78パーセント", out)
        self.assertIn("15時30分", out)
        self.assertIn("1500円", out)

    def test_jp_normalizer_preserves_irodori_v5_inline_tags(self) -> None:
        raw = "[cheerful, animated]Wi-Fi と WebSocket の接続が 100% 完了しました！"
        out = jtn.normalize_for_irodori(raw)
        self.assertTrue(out.startswith("[cheerful, animated]"))
        self.assertIn("ワイファイ", out)
        self.assertIn("ウェブソケット", out)
        self.assertIn("100パーセント", out)

    def test_irodori_adapter_prepare_text_and_end_to_end_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "fake_irodori"
            repo_dir.mkdir()
            # Minimal fake infer.py writing a valid 48 kHz mono 16-bit WAV
            (repo_dir / "infer.py").write_text(
                "\n".join(
                    [
                        "import argparse, math, struct, wave",
                        "p = argparse.ArgumentParser()",
                        "p.add_argument('--hf-checkpoint')",
                        "p.add_argument('--text')",
                        "p.add_argument('--num-steps', type=int)",
                        "p.add_argument('--output-wav')",
                        "p.add_argument('--ref-wav', default=None)",
                        "a = p.parse_args()",
                        "sr = 48000",
                        "n = sr // 2",
                        "pcm = b''.join(struct.pack('<h', int(0.25 * 32767 * math.sin(2*math.pi*200*i/sr))) for i in range(n))",
                        "with wave.open(a.output_wav, 'wb') as wf:",
                        "    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm)",
                    ]
                ),
                encoding="utf-8",
            )
            adapter = bm.build_adapters(
                ["irodori_v5_mf"],
                irodori_repo=repo_dir,
                normalize_ja=True,
            )[0]
            self.assertIsInstance(adapter, bm.IrodoriTtsPythonAdapter)

            utt = bm.Utterance(
                id="mix_test",
                lang="ja",
                category="code_switching",
                style="calm, natural",
                text="WebSocket で Raw PCM を 48kHz 出力します。",
            )
            prepared = adapter.prepare_text(utt)
            self.assertTrue(prepared.startswith("[calm, natural]"))
            self.assertIn("ウェブソケット", prepared)
            self.assertIn("48キロヘルツ", prepared)

            out_dir = Path(tmp) / "bench_out"
            records = bm.run_benchmark([adapter], [utt], out_dir)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertIsNone(rec.error)
            self.assertFalse(rec.is_digital_silence)
            self.assertAlmostEqual(rec.audio_duration_ms, 500.0, places=1)
            self.assertEqual(rec.normalized_text, prepared)
            html_content = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("irodori_v5_mf", html_content)
            self.assertIn("Normalized:", html_content)

    def test_google_tts_raw_and_seedvc_cascaded_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            guide_dir = tmp_path / "guide_wavs"
            guide_dir.mkdir()
            ref_wav = tmp_path / "ref.wav"
            grv.generate_dry_run_wav(ref_wav, sample_rate=24000, duration_sec=0.5)
            grv.generate_dry_run_wav(guide_dir / "ja_vc_01.wav", sample_rate=24000, duration_sec=0.4)

            seed_vc_repo = tmp_path / "fake_seed_vc"
            seed_vc_repo.mkdir()
            (seed_vc_repo / "inference.py").write_text(
                "\n".join(
                    [
                        "import argparse, math, struct, wave",
                        "from pathlib import Path",
                        "p = argparse.ArgumentParser()",
                        "p.add_argument('--source', required=True)",
                        "p.add_argument('--target', required=True)",
                        "p.add_argument('--output', required=True)",
                        "p.add_argument('--diffusion-steps', type=int, default=10)",
                        "p.add_argument('--f0-condition', default='False')",
                        "a = p.parse_args()",
                        "sr = 22050",
                        "n = int(sr * 0.4)",
                        "freq = 260.0 if a.f0_condition == 'False' else 310.0",
                        "pcm = b''.join(struct.pack('<h', int(0.3 * 32767 * math.sin(2*math.pi*freq*i/sr))) for i in range(n))",
                        "out = Path(a.output) / f'vc_{a.f0_condition}.wav'",
                        "with wave.open(str(out), 'wb') as wf:",
                        "    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm)",
                    ]
                ),
                encoding="utf-8",
            )

            adapters = bm.build_adapters(
                ["google_tts_raw", "google_tts_seedvc", "google_tts_seedvc_f0"],
                guide_audio_dir=guide_dir,
                seed_vc_repo=seed_vc_repo,
                vc_steps=8,
            )
            self.assertEqual(len(adapters), 3)
            self.assertFalse(adapters[1].f0_condition)  # type: ignore[attr-defined]
            self.assertTrue(adapters[2].f0_condition)  # type: ignore[attr-defined]

            utt = bm.Utterance(
                id="ja_vc_01",
                lang="ja",
                category="dialogue",
                style="calm",
                text="今日は一月一日です。辛い料理を食べに行きます。",
            )
            out_dir = tmp_path / "vc_bench"
            records = bm.run_benchmark(adapters, [utt], out_dir, ref_audio=ref_wav)
            self.assertEqual(len(records), 3)
            for rec in records:
                self.assertIsNone(rec.error)
                self.assertFalse(rec.is_digital_silence)
                self.assertAlmostEqual(rec.audio_duration_ms, 400.0, delta=5.0)
            html_content = (out_dir / "report.html").read_text(encoding="utf-8")
            self.assertIn("google_tts_raw", html_content)
            self.assertIn("google_tts_seedvc", html_content)
            self.assertIn("google_tts_seedvc_f0", html_content)

    def test_phonon_python_adapter_streams_24k_and_records_ttfa(self) -> None:
        class _FakeStream:
            sample_rate = 24000

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def __iter__(self):
                sr = 24000
                n = 1920  # 80 ms frame
                for f in range(4):
                    yield [0.25 * math.sin(2 * math.pi * 220 * (f * n + i) / sr) for i in range(n)]

        class _FakePtts:
            def stream(self, text, **kwargs):
                return _FakeStream()

        adapter = bm.build_adapters(["phonon_40m_ja"])[0]
        self.assertIsInstance(adapter, bm.PhononTtsPythonAdapter)
        adapter._tts = _FakePtts()  # type: ignore[attr-defined]

        utt = bm.Utterance(
            id="ja_phonon_01",
            lang="ja",
            category="dialogue",
            style="natural",
            text="採用されました！月曜日から働き始めます。",
        )
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "phonon_bench"
            records = bm.run_benchmark([adapter], [utt], out_dir)
            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertIsNone(rec.error)
            self.assertFalse(rec.is_digital_silence)
            self.assertAlmostEqual(rec.audio_duration_ms, 320.0, delta=5.0)
            self.assertLessEqual(rec.ttfa_ms, rec.total_gen_ms)


if __name__ == "__main__":
    unittest.main()
