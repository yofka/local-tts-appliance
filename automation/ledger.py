#!/usr/bin/env python3
"""
Ledger, experiment log, and work queue manager for the Local TTS closed-loop pipeline.

Stores append-only / upsertable JSONL state under `automation/`:
- `radar_ledger.jsonl`: Seen trend items and triage decisions (adopted / queued / watching / rejected).
- `queue.jsonl`: Pending bench / engine optimization / PoC tasks handed off to Step 2+ runs.
- `experiment_log.jsonl`: Objective benchmark & evaluation history (including rejected trials).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


AUTOMATION_DIR = Path(__file__).resolve().parent
RADAR_LEDGER_PATH = AUTOMATION_DIR / "radar_ledger.jsonl"
QUEUE_PATH = AUTOMATION_DIR / "queue.jsonl"
EXPERIMENT_LOG_PATH = AUTOMATION_DIR / "experiment_log.jsonl"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def latest_by_id(records: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    indexed: Dict[str, Dict[str, Any]] = {}
    for rec in records:
        item_id = rec.get("id")
        if isinstance(item_id, str) and item_id:
            indexed[item_id] = rec
    return indexed


def record_radar_item(
    *,
    item_id: str,
    title: str,
    url: str,
    track: str,
    status: str,
    summary: str,
    source: str = "manual",
    reason: str = "",
    issue_url: str = "",
    pr_url: str = "",
    ledger_path: Path = RADAR_LEDGER_PATH,
) -> Dict[str, Any]:
    record = {
        "id": item_id,
        "recorded_at": utc_now_iso(),
        "source": source,
        "title": title,
        "url": url,
        "track": track,
        "status": status,
        "summary": summary,
        "reason": reason,
        "issue_url": issue_url,
        "pr_url": pr_url,
    }
    append_jsonl(ledger_path, record)
    return record


def enqueue_task(
    *,
    task_id: str,
    track: str,
    title: str,
    url: str,
    priority: int = 5,
    engine: str = "",
    requires_device: bool = True,
    plan: str = "",
    queue_path: Path = QUEUE_PATH,
) -> Dict[str, Any]:
    existing = read_jsonl(queue_path)
    latest = latest_by_id(existing)
    if task_id in latest and latest[task_id].get("status") in {"pending", "in_progress", "done"}:
        return latest[task_id]

    record = {
        "id": task_id,
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "track": track,
        "priority": max(1, min(10, int(priority))),
        "engine": engine,
        "title": title,
        "url": url,
        "requires_device": bool(requires_device),
        "plan": plan,
        "status": "pending",
    }
    append_jsonl(queue_path, record)
    return record


def update_queue_status(
    *,
    task_id: str,
    status: str,
    note: str = "",
    pr_url: str = "",
    queue_path: Path = QUEUE_PATH,
) -> Optional[Dict[str, Any]]:
    latest = latest_by_id(read_jsonl(queue_path))
    if task_id not in latest:
        return None
    updated = dict(latest[task_id])
    updated["status"] = status
    updated["updated_at"] = utc_now_iso()
    if note:
        updated["note"] = note
    if pr_url:
        updated["pr_url"] = pr_url
    append_jsonl(queue_path, updated)
    return updated


def record_experiment(
    *,
    exp_id: str,
    task_id: str,
    engine: str,
    decision: str,
    metrics: Dict[str, Any],
    summary: str,
    branch: str = "",
    pr_url: str = "",
    log_path: Path = EXPERIMENT_LOG_PATH,
) -> Dict[str, Any]:
    record = {
        "id": exp_id,
        "recorded_at": utc_now_iso(),
        "task_id": task_id,
        "engine": engine,
        "decision": decision,
        "metrics": metrics,
        "summary": summary,
        "branch": branch,
        "pr_url": pr_url,
    }
    append_jsonl(log_path, record)
    return record


def list_queue(status_filter: Optional[str] = None, queue_path: Path = QUEUE_PATH) -> List[Dict[str, Any]]:
    items = list(latest_by_id(read_jsonl(queue_path)).values())
    if status_filter:
        items = [it for it in items if it.get("status") == status_filter]
    items.sort(key=lambda it: (-int(it.get("priority", 5)), str(it.get("created_at", ""))))
    return items


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage Local TTS radar ledger, queue, and experiment log.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_radar = sub.add_parser("record-radar", help="Record a triaged trend item into radar_ledger.jsonl")
    p_radar.add_argument("--id", required=True)
    p_radar.add_argument("--title", required=True)
    p_radar.add_argument("--url", default="")
    p_radar.add_argument("--track", choices=["A", "B", "C", "watch"], required=True)
    p_radar.add_argument(
        "--status",
        choices=["adopted", "queued", "watching", "rejected", "pr_opened"],
        required=True,
    )
    p_radar.add_argument("--summary", required=True)
    p_radar.add_argument("--source", default="radar")
    p_radar.add_argument("--reason", default="")
    p_radar.add_argument("--issue-url", default="")
    p_radar.add_argument("--pr-url", default="")

    p_enq = sub.add_parser("enqueue", help="Enqueue a Track B/C bench or PoC task")
    p_enq.add_argument("--id", required=True)
    p_enq.add_argument("--track", choices=["B", "C"], required=True)
    p_enq.add_argument("--title", required=True)
    p_enq.add_argument("--url", default="")
    p_enq.add_argument("--priority", type=int, default=5)
    p_enq.add_argument("--engine", default="")
    p_enq.add_argument("--no-device", action="store_true")
    p_enq.add_argument("--plan", default="")

    p_qstat = sub.add_parser("update-queue", help="Update status of an existing queue item")
    p_qstat.add_argument("--id", required=True)
    p_qstat.add_argument("--status", choices=["pending", "in_progress", "done", "skipped", "failed"], required=True)
    p_qstat.add_argument("--note", default="")
    p_qstat.add_argument("--pr-url", default="")

    p_qlist = sub.add_parser("list-queue", help="List queued tasks sorted by priority")
    p_qlist.add_argument("--status", default="pending")
    p_qlist.add_argument("--all", action="store_true")

    p_exp = sub.add_parser("record-experiment", help="Record an evaluation/benchmark trial result")
    p_exp.add_argument("--id", required=True)
    p_exp.add_argument("--task-id", default="")
    p_exp.add_argument("--engine", required=True)
    p_exp.add_argument("--decision", choices=["accepted", "rejected", "inconclusive"], required=True)
    p_exp.add_argument("--metrics-json", default="{}")
    p_exp.add_argument("--summary", required=True)
    p_exp.add_argument("--branch", default="")
    p_exp.add_argument("--pr-url", default="")

    sub.add_parser("stats", help="Print counts of ledger, queue, and experiment records")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "record-radar":
        rec = record_radar_item(
            item_id=args.id,
            title=args.title,
            url=args.url,
            track=args.track,
            status=args.status,
            summary=args.summary,
            source=args.source,
            reason=args.reason,
            issue_url=args.issue_url,
            pr_url=args.pr_url,
        )
        print(json.dumps(rec, ensure_ascii=False))
        return 0

    if args.cmd == "enqueue":
        rec = enqueue_task(
            task_id=args.id,
            track=args.track,
            title=args.title,
            url=args.url,
            priority=args.priority,
            engine=args.engine,
            requires_device=not args.no_device,
            plan=args.plan,
        )
        print(json.dumps(rec, ensure_ascii=False))
        return 0

    if args.cmd == "update-queue":
        rec = update_queue_status(
            task_id=args.id,
            status=args.status,
            note=args.note,
            pr_url=args.pr_url,
        )
        if rec is None:
            print(f"Queue item not found: {args.id}", file=sys.stderr)
            return 1
        print(json.dumps(rec, ensure_ascii=False))
        return 0

    if args.cmd == "list-queue":
        items = list_queue(status_filter=None if args.all else args.status)
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "record-experiment":
        metrics = json.loads(args.metrics_json)
        rec = record_experiment(
            exp_id=args.id,
            task_id=args.task_id,
            engine=args.engine,
            decision=args.decision,
            metrics=metrics,
            summary=args.summary,
            branch=args.branch,
            pr_url=args.pr_url,
        )
        print(json.dumps(rec, ensure_ascii=False))
        return 0

    if args.cmd == "stats":
        radar = latest_by_id(read_jsonl(RADAR_LEDGER_PATH))
        queue = latest_by_id(read_jsonl(QUEUE_PATH))
        exps = read_jsonl(EXPERIMENT_LOG_PATH)
        out = {
            "radar_unique_items": len(radar),
            "queue_total": len(queue),
            "queue_pending": sum(1 for v in queue.values() if v.get("status") == "pending"),
            "experiments_total": len(exps),
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
