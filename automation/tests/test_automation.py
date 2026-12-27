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


if __name__ == "__main__":
    unittest.main()
