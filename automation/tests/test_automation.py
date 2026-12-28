import json
import sys
import tempfile
import unittest
from pathlib import Path

AUTOMATION_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AUTOMATION_DIR))

import dictionary_helper  # noqa: E402
import ledger  # noqa: E402


class TestLedgerAndQueue(unittest.TestCase):
    def test_radar_record_and_dedup_latest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "radar.jsonl"
            ledger.record_radar_item(
                item_id="hf:model:demo/tts-1",
                title="Demo TTS 1",
                url="https://huggingface.co/demo/tts-1",
                track="C",
                status="watching",
                summary="Initial note",
                ledger_path=p,
            )
            ledger.record_radar_item(
                item_id="hf:model:demo/tts-1",
                title="Demo TTS 1",
                url="https://huggingface.co/demo/tts-1",
                track="C",
                status="queued",
                summary="Promoted to queue",
                ledger_path=p,
            )
            latest = ledger.latest_by_id(ledger.read_jsonl(p))
            self.assertEqual(len(latest), 1)
            self.assertEqual(latest["hf:model:demo/tts-1"]["status"], "queued")

    def test_queue_enqueue_dedup_and_priority_sort(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            q = Path(td) / "queue.jsonl"
            ledger.enqueue_task(
                task_id="task-low",
                track="B",
                title="Low priority",
                url="",
                priority=3,
                queue_path=q,
            )
            ledger.enqueue_task(
                task_id="task-high",
                track="C",
                title="High priority",
                url="",
                priority=9,
                queue_path=q,
            )
            # Duplicate enqueue of pending task should be a no-op
            ledger.enqueue_task(
                task_id="task-high",
                track="C",
                title="High priority dup",
                url="",
                priority=1,
                queue_path=q,
            )
            pending = ledger.list_queue("pending", queue_path=q)
            self.assertEqual([it["id"] for it in pending], ["task-high", "task-low"])

            updated = ledger.update_queue_status(task_id="task-high", status="done", note="OK", queue_path=q)
            self.assertIsNotNone(updated)
            pending_after = ledger.list_queue("pending", queue_path=q)
            self.assertEqual([it["id"] for it in pending_after], ["task-low"])


class TestDictionaryHelper(unittest.TestCase):
    def test_repo_dictionaries_and_glossaries_are_in_sync(self) -> None:
        tsv_err, tsv_n = dictionary_helper.verify_tsv(dictionary_helper.DEFAULT_TSV_PATH)
        self.assertEqual(tsv_err, [])
        self.assertGreater(tsv_n, 1000)

        gl_err, gl_n = dictionary_helper.verify_glossary_sync(
            dictionary_helper.DEFAULT_KT_PATH,
            dictionary_helper.DEFAULT_PY_PATH,
        )
        self.assertEqual(gl_err, [])
        self.assertGreater(gl_n, 20)

        cor_err, cor_n = dictionary_helper.verify_corpus(dictionary_helper.DEFAULT_CORPUS_PATH)
        self.assertEqual(cor_err, [])
        self.assertGreaterEqual(cor_n, 20)

    def test_add_tsv_sorted_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tsv = Path(td) / "words.tsv"
            tsv.write_text("chibi-yomi-words 2\nalpha\tアルファ\ngamma\tガンマ\n", encoding="utf-8")

            changed, _ = dictionary_helper.add_tsv_entry("Beta", "ベータ", tsv)
            self.assertTrue(changed)
            lines = tsv.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, ["chibi-yomi-words 2", "alpha\tアルファ", "beta\tベータ", "gamma\tガンマ"])

            changed_dup, _ = dictionary_helper.add_tsv_entry("beta", "ベータ", tsv)
            self.assertFalse(changed_dup)

    def test_add_glossary_dual_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kt = Path(td) / "Norm.kt"
            py = Path(td) / "norm.py"
            kt.write_text(
                'object T {\n    val defaultGlossary: Map<String, String> = linkedMapOf(\n        "AI" to "エーアイ",\n    )\n}\n',
                encoding="utf-8",
            )
            py.write_text(
                'DEFAULT_EN_TO_KANA_GLOSSARY: Dict[str, str] = {\n    "AI": "エーアイ",\n}\n',
                encoding="utf-8",
            )
            changed, _ = dictionary_helper.add_glossary_entry("GGUF", "ジージーユーエフ", kt, py)
            self.assertTrue(changed)
            errs, count = dictionary_helper.verify_glossary_sync(kt, py)
            self.assertEqual(errs, [])
            self.assertEqual(count, 2)


class TestAutomationDataIntegrity(unittest.TestCase):
    def test_watch_targets_schema(self) -> None:
        targets = json.loads((AUTOMATION_DIR / "watch_targets.json").read_text(encoding="utf-8"))
        self.assertEqual(targets.get("schema_version"), 1)
        repos = targets.get("github_repos", [])
        self.assertGreater(len(repos), 0)
        seen_repos = set()
        for spec in repos:
            repo = spec.get("repo", "")
            self.assertTrue(repo and "/" in repo, f"Invalid repo spec: {spec}")
            self.assertNotIn(repo, seen_repos, f"Duplicate repo in watch_targets.json: {repo}")
            seen_repos.add(repo)
            self.assertIn(spec.get("check"), {"releases", "commits"})
            self.assertIsInstance(spec.get("related_engines"), list)
        self.assertIn("bgub/pokka", seen_repos)
        self.assertIn("w-okada/irodori-tts-server", seen_repos)

        hf_queries = targets.get("huggingface_queries", [])
        self.assertGreater(len(hf_queries), 0)
        seen_q = set()
        for q in hf_queries:
            name = q.get("name", "")
            self.assertTrue(name)
            self.assertNotIn(name, seen_q)
            seen_q.add(name)
            self.assertIsInstance(q.get("params"), dict)

    def test_radar_ledger_jsonl_valid(self) -> None:
        rows = ledger.read_jsonl(ledger.RADAR_LEDGER_PATH)
        self.assertGreater(len(rows), 0)
        valid_tracks = {"A", "B", "C", "watch"}
        valid_statuses = {"adopted", "queued", "watching", "rejected", "pr_opened"}
        for row in rows:
            for key in ("id", "recorded_at", "source", "title", "url", "track", "status", "summary"):
                self.assertIn(key, row)
            self.assertTrue(isinstance(row["id"], str) and row["id"])
            self.assertIn(row["track"], valid_tracks)
            self.assertIn(row["status"], valid_statuses)
        latest = ledger.latest_by_id(rows)
        self.assertIn("hf:model:erlidev/serifu-tts", latest)
        self.assertIn("report:neutts-mini-1-ja-eval-20261227", latest)
        self.assertIn("hf:model:KittenML/multimodal.cpp-ggufs", latest)
        self.assertIn("gh:release:bgub/pokka:1.0.5", latest)
        self.assertIn("gh:repo:w-okada/irodori-tts-server:2026-12-27", latest)

    def test_queue_jsonl_valid(self) -> None:
        rows = ledger.read_jsonl(ledger.QUEUE_PATH)
        self.assertGreater(len(rows), 0)
        valid_tracks = {"B", "C"}
        valid_statuses = {"pending", "in_progress", "done", "skipped", "failed"}
        for row in rows:
            for key in ("id", "created_at", "updated_at", "track", "priority", "engine", "title", "url", "requires_device", "plan", "status"):
                self.assertIn(key, row)
            self.assertIn(row["track"], valid_tracks)
            self.assertIn(row["status"], valid_statuses)
            self.assertGreaterEqual(int(row["priority"]), 1)
            self.assertLessEqual(int(row["priority"]), 10)
        latest = ledger.latest_by_id(rows)
        self.assertIn("poc-serifu-tts-onnx", latest)
        self.assertIn("opt-neutts-mini-ja-preprocess-and-30s-split", latest)
        self.assertIn("opt-pokka-105-rust-memory", latest)

    def test_experiment_log_jsonl_valid(self) -> None:
        rows = ledger.read_jsonl(ledger.EXPERIMENT_LOG_PATH)
        self.assertGreater(len(rows), 0)
        for row in rows:
            for key in ("id", "recorded_at", "engine", "decision", "metrics", "summary"):
                self.assertIn(key, row)
            self.assertIn(row["decision"], {"accepted", "rejected", "inconclusive"})
            self.assertIsInstance(row["metrics"], dict)


if __name__ == "__main__":
    unittest.main()
