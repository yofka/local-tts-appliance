#!/usr/bin/env python3
"""
Deterministic primary-source fetcher for Local TTS Radar.

Fetches recent updates from:
- GitHub releases / commits (configured in `automation/watch_targets.json`)
- Hugging Face text-to-speech models (recent JA, trending, GGUF/edge)
- arXiv cs.SD / eess.AS recent lightweight/streaming/Japanese TTS preprints

Cross-references `automation/radar_ledger.jsonl` so already-triaged items are flagged
with `is_new: false`, and optionally inspects ADB-connected Android devices (including
battery temperature & charging state) to decide whether on-device benchmarking is safe.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger  # noqa: E402


AUTOMATION_DIR = Path(__file__).resolve().parent
DEFAULT_TARGETS_PATH = AUTOMATION_DIR / "watch_targets.json"
USER_AGENT = "local-tts-app-radar/1.0"


def _http_get(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 15) -> bytes:
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    context = None
    try:
        import certifi  # type: ignore
        import ssl

        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        pass
    with urllib.request.urlopen(req, timeout=timeout, context=context) as resp:
        return resp.read()


def _github_headers() -> Dict[str, str]:
    headers = {"Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        try:
            proc = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                token = proc.stdout.strip()
        except OSError:
            pass
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _parse_iso_dt(value: str) -> Optional[datetime]:
    if not value:
        return None
    normalized = value.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def fetch_github_repo(spec: Dict[str, Any], since_dt: datetime, gh_headers: Dict[str, str]) -> List[Dict[str, Any]]:
    repo = spec["repo"]
    mode = spec.get("check", "releases")
    items: List[Dict[str, Any]] = []

    if mode == "releases":
        url = f"https://api.github.com/repos/{repo}/releases?per_page=5"
        data = json.loads(_http_get(url, headers=gh_headers).decode("utf-8"))
        for rel in data:
            pub_str = rel.get("published_at") or rel.get("created_at") or ""
            pub_dt = _parse_iso_dt(pub_str)
            if pub_dt and pub_dt < since_dt:
                continue
            tag = rel.get("tag_name") or str(rel.get("id", ""))
            body = (rel.get("body") or "").strip()
            items.append(
                {
                    "id": f"gh:release:{repo}:{tag}",
                    "source": "github_release",
                    "repo": repo,
                    "category": spec.get("category", "runtime"),
                    "related_engines": spec.get("related_engines", []),
                    "title": f"{repo} {tag}: {rel.get('name') or tag}",
                    "url": rel.get("html_url", f"https://github.com/{repo}/releases"),
                    "published_at": pub_str,
                    "snippet": body[:400],
                }
            )
    else:
        since_iso = since_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")
        url = f"https://api.github.com/repos/{repo}/commits?since={urllib.parse.quote(since_iso)}&per_page=5"
        data = json.loads(_http_get(url, headers=gh_headers).decode("utf-8"))
        for commit in data:
            sha = (commit.get("sha") or "")[:10]
            cinfo = commit.get("commit") or {}
            msg = (cinfo.get("message") or "").splitlines()[0] if cinfo.get("message") else ""
            date_str = ((cinfo.get("committer") or {}).get("date")) or ""
            items.append(
                {
                    "id": f"gh:commit:{repo}:{sha}",
                    "source": "github_commit",
                    "repo": repo,
                    "category": spec.get("category", "engine"),
                    "related_engines": spec.get("related_engines", []),
                    "title": f"{repo}@{sha}: {msg}",
                    "url": commit.get("html_url", f"https://github.com/{repo}/commit/{sha}"),
                    "published_at": date_str,
                    "snippet": (cinfo.get("message") or "")[:300],
                }
            )
    return items


def fetch_huggingface_query(spec: Dict[str, Any], since_dt: datetime) -> List[Dict[str, Any]]:
    params = spec.get("params", {})
    query_str = urllib.parse.urlencode(params)
    url = f"https://huggingface.co/api/models?{query_str}"
    data = json.loads(_http_get(url).decode("utf-8"))
    items: List[Dict[str, Any]] = []
    qname = spec.get("name", "hf")
    is_trending = params.get("sort") == "trendingScore"

    for model in data:
        model_id = model.get("id") or model.get("modelId")
        if not model_id:
            continue
        modified = model.get("lastModified") or model.get("createdAt") or ""
        mod_dt = _parse_iso_dt(modified)
        if not is_trending and mod_dt and mod_dt < since_dt:
            continue
        tags = model.get("tags") or []
        items.append(
            {
                "id": f"hf:model:{model_id}",
                "source": f"huggingface:{qname}",
                "title": f"HF Model: {model_id}",
                "url": f"https://huggingface.co/{model_id}",
                "published_at": modified,
                "downloads": model.get("downloads", 0),
                "likes": model.get("likes", 0),
                "trending_score": model.get("trendingScore"),
                "tags": tags[:15],
                "snippet": f"downloads={model.get('downloads', 0)}, likes={model.get('likes', 0)}, tags={', '.join(tags[:8])}",
            }
        )
    return items


def fetch_arxiv_query(spec: Dict[str, Any], since_dt: datetime) -> List[Dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "search_query": spec["search_query"],
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": str(spec.get("max_results", 10)),
        }
    )
    url = f"https://export.arxiv.org/api/query?{params}"
    raw_xml = _http_get(url, timeout=20)
    root = ET.fromstring(raw_xml)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    items: List[Dict[str, Any]] = []

    for entry in root.findall("atom:entry", ns):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
        arxiv_id = raw_id.rsplit("/", 1)[-1]
        pub_str = (entry.findtext("atom:published", default="", namespaces=ns) or "").strip()
        pub_dt = _parse_iso_dt(pub_str)
        if pub_dt and pub_dt < since_dt:
            continue
        title = re.sub(r"\s+", " ", (entry.findtext("atom:title", default="", namespaces=ns) or "").strip())
        summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", default="", namespaces=ns) or "").strip())
        items.append(
            {
                "id": f"arxiv:{arxiv_id}",
                "source": f"arxiv:{spec.get('name', 'query')}",
                "title": title,
                "url": raw_id,
                "published_at": pub_str,
                "snippet": summary[:450],
            }
        )
    return items


def check_adb_devices(max_temp_c: float = 38.0) -> Dict[str, Any]:
    """Check whether any Android device is connected via ADB and cool enough to benchmark."""
    result: Dict[str, Any] = {
        "adb_available": False,
        "devices": [],
        "ready_for_bench": False,
    }
    try:
        proc = subprocess.run(
            ["adb", "devices", "-l"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except OSError:
        return result

    if proc.returncode != 0:
        result["error"] = (proc.stderr or proc.stdout).strip()
        return result

    result["adb_available"] = True
    for line in proc.stdout.splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) < 2 or parts[1] != "device":
            continue
        serial = parts[0]
        model = ""
        for tok in parts[2:]:
            if tok.startswith("model:"):
                model = tok.split(":", 1)[1]
        batt = _inspect_device_battery(serial)
        temp_c = batt.get("temperature_c")
        cool_ok = temp_c is None or temp_c < max_temp_c
        dev_info = {
            "serial": serial,
            "model": model,
            "battery": batt,
            "cool_ok": cool_ok,
        }
        result["devices"].append(dev_info)
        if cool_ok:
            result["ready_for_bench"] = True
    return result


def _inspect_device_battery(serial: str) -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    try:
        proc = subprocess.run(
            ["adb", "-s", serial, "shell", "dumpsys", "battery"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except OSError:
        return info
    if proc.returncode != 0:
        return info
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("level:"):
            try:
                info["level_pct"] = int(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif line.startswith("temperature:"):
            try:
                info["temperature_c"] = round(int(line.split(":", 1)[1].strip()) / 10.0, 1)
            except ValueError:
                pass
        elif line.startswith("AC powered:") or line.startswith("USB powered:"):
            key = "ac_powered" if line.startswith("AC") else "usb_powered"
            info[key] = line.split(":", 1)[1].strip().lower() == "true"
    return info


def collect_sources(
    targets_path: Path = DEFAULT_TARGETS_PATH,
    ledger_path: Path = ledger.RADAR_LEDGER_PATH,
    since_hours: int = 48,
    include_adb: bool = True,
) -> Dict[str, Any]:
    targets = json.loads(targets_path.read_text(encoding="utf-8"))
    now_dt = datetime.now(timezone.utc)
    since_dt = now_dt - timedelta(hours=since_hours)
    arxiv_since_dt = now_dt - timedelta(days=max(7, since_hours // 24 + 3))

    seen_ids: Set[str] = set(ledger.latest_by_id(ledger.read_jsonl(ledger_path)).keys())
    gh_headers = _github_headers()

    all_items: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for spec in targets.get("github_repos", []):
        try:
            all_items.extend(fetch_github_repo(spec, since_dt, gh_headers))
        except Exception as exc:  # noqa: BLE001
            errors.append({"source": f"github:{spec.get('repo')}", "error": str(exc)})

    for spec in targets.get("huggingface_queries", []):
        try:
            all_items.extend(fetch_huggingface_query(spec, since_dt))
        except Exception as exc:  # noqa: BLE001
            errors.append({"source": f"huggingface:{spec.get('name')}", "error": str(exc)})

    for spec in targets.get("arxiv_queries", []):
        try:
            all_items.extend(fetch_arxiv_query(spec, arxiv_since_dt))
        except Exception as exc:  # noqa: BLE001
            errors.append({"source": f"arxiv:{spec.get('name')}", "error": str(exc)})

    # Deduplicate across queries while keeping first occurrence.
    deduped: List[Dict[str, Any]] = []
    local_seen: Set[str] = set()
    for item in all_items:
        item_id = item["id"]
        if item_id in local_seen:
            continue
        local_seen.add(item_id)
        item["is_new"] = item_id not in seen_ids
        deduped.append(item)

    deduped.sort(key=lambda it: (not it["is_new"], str(it.get("published_at", ""))), reverse=False)
    # Put is_new=True first, newest published_at first within each group.
    deduped.sort(key=lambda it: (0 if it["is_new"] else 1, ""), reverse=False)
    new_items = sorted(
        [it for it in deduped if it["is_new"]],
        key=lambda it: str(it.get("published_at", "")),
        reverse=True,
    )
    seen_items = sorted(
        [it for it in deduped if not it["is_new"]],
        key=lambda it: str(it.get("published_at", "")),
        reverse=True,
    )

    payload: Dict[str, Any] = {
        "fetched_at": ledger.utc_now_iso(),
        "since_hours": since_hours,
        "summary": {
            "total_items": len(deduped),
            "new_items": len(new_items),
            "seen_items": len(seen_items),
            "error_count": len(errors),
        },
        "new_items": new_items,
        "seen_items": seen_items,
        "errors": errors,
        "pending_queue": ledger.list_queue(status_filter="pending"),
    }
    if include_adb:
        payload["adb"] = check_adb_devices()
    return payload


def render_markdown_brief(payload: Dict[str, Any], max_items: int = 30) -> str:
    s = payload["summary"]
    lines = [
        f"# Local TTS Radar Fetch ({payload['fetched_at']})",
        "",
        f"- Window: last **{payload['since_hours']}h**",
        f"- New items: **{s['new_items']}** / Total: {s['total_items']} (Errors: {s['error_count']})",
    ]
    if "adb" in payload:
        adb = payload["adb"]
        if adb.get("ready_for_bench"):
            devs = ", ".join(
                f"{d['serial']}({d.get('model') or 'device'}, {d['battery'].get('temperature_c', '?')}°C)"
                for d in adb["devices"]
            )
            lines.append(f"- ADB device: **READY** ({devs})")
        else:
            lines.append("- ADB device: not connected or not ready (PC-only / queue mode)")
    lines.append(f"- Pending benchmark queue: **{len(payload.get('pending_queue', []))}** item(s)")
    lines.append("")

    if payload["new_items"]:
        lines.append("## New Primary-Source Items")
        for item in payload["new_items"][:max_items]:
            pub = (item.get("published_at") or "")[:19]
            lines.append(f"- **[{item['source']}]** [{item['title']}]({item['url']}) (`{item['id']}`, {pub})")
            if item.get("snippet"):
                snippet = item["snippet"].replace("\n", " ")[:180]
                lines.append(f"  - {snippet}")
    else:
        lines.append("## New Primary-Source Items\n- (None in this window)")

    if payload["errors"]:
        lines.append("\n## Fetch Errors")
        for err in payload["errors"]:
            lines.append(f"- `{err['source']}`: {err['error']}")

    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch primary Local TTS sources and check ledger/ADB status.")
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS_PATH)
    parser.add_argument("--ledger", type=Path, default=ledger.RADAR_LEDGER_PATH)
    parser.add_argument("--since-hours", type=int, default=48)
    parser.add_argument("--no-adb", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args(argv)

    payload = collect_sources(
        targets_path=args.targets,
        ledger_path=args.ledger,
        since_hours=args.since_hours,
        include_adb=not args.no_adb,
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(render_markdown_brief(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
