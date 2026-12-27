#!/usr/bin/env python3
"""
SpeechFreq-Yomi (300-sentence stratified subset) on-device Japanese TTS evaluation harness.

Subcommands:
  prepare     Download SakanaAI/speechfreq-yomi-bench (pinned revision) into gitignored cache
              and build a deterministic 300-sentence stratified subset covering all 101 bins.
  synthesize  Run on-device synthesis via Android `server-app` WebSocket (ADB or direct WS URL)
              with resume support, thermal guard, and acoustic/latency telemetry.
  asr         Transcribe generated WAVs with `sbintuitions/kana-whisper` (CPU or CUDA, resumable).
  score       Compute official-compatible SpeechFreq-Yomi metrics + interactive HTML report.
  compare     Compare multiple evaluated engines side-by-side in JSON + HTML report.
  all         Run prepare -> synthesize -> (optional asr) -> score end-to-end.

License compliance:
  `SakanaAI/speechfreq-yomi-bench` is governed by SpeechFreq-Yomi Evaluation License v1.0
  (`speechfreq-yomi-eval-1.0`) for evaluation/benchmarking only. Never feed benchmark items,
  misread targets, or derived audio/transcripts into training, fine-tuning, distillation, or
  pronunciation dictionaries/lexicons (e.g., `en_katakana_words.tsv` / `dictionary_helper.py`).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import html
import io
import json
import math
import shlex
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import speechfreq_yomi_scoring as sfy  # noqa: E402

LTTS_MAGIC = 0x5354544C
LTTS_HEADER_BYTES = 24
DEFAULT_PORT = 18080
SERVICE_COMPONENT = "com.wearai.localtts.server/.service.TtsForegroundService"
ACTION_START = "com.wearai.localtts.server.START"
DIGITAL_SILENCE_RMS_THRESHOLD = 1e-3

KANA_WHISPER_REPO = "sbintuitions/kana-whisper"
ASR_SAMPLE_RATE = 16000
ASR_MAX_NEW_TOKENS = 440

EVAL_TOOLS_DIR = SCRIPTS_DIR.parent
DEFAULT_CACHE_DIR = EVAL_TOOLS_DIR / "output" / "speechfreq_yomi_cache"
DEFAULT_RUNS_ROOT = EVAL_TOOLS_DIR / "output" / "speechfreq_yomi_runs"

HF_DOWNLOAD_FILES = ("benchmark.jsonl", "items.csv", "LICENSE", "NOTICE.md")

# Exact `EngineLaunchParams` presets aligned with `server-app/.../engine/TtsEngine.kt`.
ENGINE_PRESETS: Dict[str, Optional[Dict[str, Any]]] = {
    "current": None,  # Reuse currently running server-app engine without restarting
    "longtail_int4": {
        "engineId": "longtail-tts-mnn",
        "backend": "CPU",
        "cpuThreads": 4,
        "useMmap": False,
        "enableJapaneseNormalization": False,
        "qwen3QuantBits": 4,
        "qwen3JaReadingMode": "OFF",
        "selectedVoiceId": "ref_audio",
        "sampling": {"temperature": 0.65, "topK": 50, "topP": 1.0, "repetitionPenalty": 1.05},
    },
    "longtail_int8": {
        "engineId": "longtail-tts-mnn",
        "backend": "CPU",
        "cpuThreads": 4,
        "useMmap": False,
        "enableJapaneseNormalization": False,
        "qwen3QuantBits": 8,
        "qwen3JaReadingMode": "OFF",
        "selectedVoiceId": "ref_audio",
        "sampling": {"temperature": 0.9, "topK": 50, "topP": 1.0, "repetitionPenalty": 1.05},
    },
    "qwen3_raw": {
        "engineId": "qwen3-tts-mnn",
        "backend": "CPU",
        "cpuThreads": 4,
        "useMmap": False,
        "enableJapaneseNormalization": False,
        "qwen3QuantBits": 4,
        "qwen3JaReadingMode": "OFF",
    },
    "qwen3_mecari": {
        "engineId": "qwen3-tts-mnn",
        "backend": "CPU",
        "cpuThreads": 4,
        "useMmap": False,
        "enableJapaneseNormalization": False,
        "qwen3QuantBits": 4,
        "qwen3JaReadingMode": "MECARI",
    },
    "qwen3_yomi": {
        "engineId": "qwen3-tts-mnn",
        "backend": "CPU",
        "cpuThreads": 4,
        "useMmap": False,
        "enableJapaneseNormalization": False,
        "qwen3QuantBits": 4,
        "qwen3JaReadingMode": "CHIBI_YOMI",
    },
    "irodori_v41_mf": {
        "engineId": "irodori-tts-onnx",
        "backend": "QNN_HTP",
        "cpuThreads": 4,
        "useMmap": True,
        "enableJapaneseNormalization": True,
        "irodoriVariantId": "v4.1-mf",
        "irodoriSteps": 4,
        "preferDistilledDecoder": True,
        "streamingDecodeEnabled": True,
    },
    "irodori_cpu_v5_pdd2": {
        "engineId": "irodori-cpu-native",
        "backend": "CPU",
        "cpuThreads": 8,
        "useMmap": True,
        "enableJapaneseNormalization": True,
        "irodoriVariantId": "v5-pdd-2step",
        "irodoriSteps": 2,
        "irodoriCpuPrecision": "int8,text=bf16",
        "preferDistilledDecoder": True,
        "irodoriCpuLowMemory": False,
        "irodoriCacheCaption": True,
    },
    "chibi_yomi": {
        "engineId": "chibi-tts",
        "backend": "CPU",
        "cpuThreads": 4,
        "chibiReaderMode": "CHIBI_YOMI",
        "chibiUseInt8": False,
        "chibiSpeed": 1.0,
    },
    "chibi_mecari": {
        "engineId": "chibi-tts",
        "backend": "CPU",
        "cpuThreads": 4,
        "chibiReaderMode": "MECARI",
        "chibiUseInt8": False,
        "chibiSpeed": 1.0,
    },
    "pokka_mini": {
        "engineId": "pokka-tts",
        "backend": "CPU",
        "cpuThreads": 4,
        "pokkaVariantId": "mini-q8",
        "pokkaLanguage": "ja",
        "pokkaJaReadingMode": "AUTO",
    },
    "phonon_40m": {
        "engineId": "phonon-40m-ja",
        "backend": "CPU",
        "cpuThreads": 4,
        "phononLanguage": "ja",
        "phononTemperature": 0.7,
        "phononSpeed": 1.0,
    },
    "google_tts_passthrough": {
        "engineId": "google-tts-vc",
        "backend": "CPU",
        "cpuThreads": 4,
        "vcFilterEnabled": False,
    },
    "google_tts_vc": {
        "engineId": "google-tts-vc",
        "backend": "QNN_HTP",
        "cpuThreads": 4,
        "vcFilterEnabled": True,
        "vcPreserveF0": False,
    },
    "lfm3_6t": {
        "engineId": "lfm3-audio-gguf",
        "backend": "CPU",
        "cpuThreads": 6,
        "lfm3Language": "ja",
        "lfm3GpuLayers": 0,
    },
}


@dataclass(frozen=True)
class SynthMetric:
    id: str
    bin: int
    surface: str
    reading: str
    ttfa_ms: float
    total_gen_ms: float
    audio_duration_ms: float
    rtf: float
    sample_rate: int
    rms: float
    peak: float
    silence_ratio: float
    is_digital_silence: bool
    wav_sha256: str
    battery_temp_c: Optional[float] = None
    memory_pss_mb: Optional[int] = None
    error: Optional[str] = None
    timestamp: str = ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_pcm16_wav(path: Path, pcm_bytes: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".wav.tmp")
    with wave.open(str(tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    tmp.replace(path)


def is_valid_wav(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 44:
        return False
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnframes() > 0 and wf.getframerate() > 0
    except Exception:
        return False


def analyze_pcm16(pcm_bytes: bytes, sample_rate: int, frame_ms: int = 20) -> Dict[str, Any]:
    if len(pcm_bytes) % 2 != 0:
        pcm_bytes = pcm_bytes[:-1]
    n_samples = len(pcm_bytes) // 2
    if n_samples == 0 or sample_rate <= 0:
        return {
            "duration_ms": 0.0,
            "rms": 0.0,
            "peak": 0.0,
            "silence_ratio": 1.0,
            "is_digital_silence": True,
        }
    samples = struct.unpack(f"<{n_samples}h", pcm_bytes)
    sum_sq = 0.0
    peak_i = 0
    for s in samples:
        a = -s if s < 0 else s
        if a > peak_i:
            peak_i = a
        x = s / 32768.0
        sum_sq += x * x
    rms = math.sqrt(sum_sq / n_samples)
    peak = peak_i / 32768.0

    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    total_frames = 0
    silent_frames = 0
    for idx in range(0, n_samples, frame_len):
        chunk = samples[idx : idx + frame_len]
        if not chunk:
            continue
        total_frames += 1
        f_rms = math.sqrt(sum((s / 32768.0) ** 2 for s in chunk) / len(chunk))
        if f_rms < 0.005:
            silent_frames += 1
    silence_ratio = (silent_frames / total_frames) if total_frames else 1.0
    duration_ms = (n_samples / sample_rate) * 1000.0
    return {
        "duration_ms": duration_ms,
        "rms": rms,
        "peak": peak,
        "silence_ratio": silence_ratio,
        "is_digital_silence": rms < DIGITAL_SILENCE_RMS_THRESHOLD,
    }


def decode_ltts_binary_frame(raw: bytes) -> Tuple[int, int, int, int, bytes]:
    if len(raw) < LTTS_HEADER_BYTES:
        raise ValueError(f"LTTS frame too short: {len(raw)}")
    magic, _version, flags, _utt_hash, seg_index, seq_no, sample_rate = struct.unpack_from(
        "<IHHiiii", raw, 0
    )
    if magic != LTTS_MAGIC:
        raise ValueError(f"Invalid LTTS magic: 0x{magic:08x}")
    return flags, seg_index, seq_no, sample_rate, raw[LTTS_HEADER_BYTES:]


# ---------------------------------------------------------------------------
# Dataset download & subset preparation
# ---------------------------------------------------------------------------


def download_dataset_files(
    cache_dir: Path,
    revision: str = sfy.DEFAULT_DATASET_REVISION,
    force: bool = False,
    timeout_sec: float = 60.0,
) -> Path:
    rev_dir = cache_dir / revision[:12]
    rev_dir.mkdir(parents=True, exist_ok=True)
    for filename in HF_DOWNLOAD_FILES:
        dst = rev_dir / filename
        if dst.is_file() and dst.stat().st_size > 0 and not force:
            continue
        url = f"https://huggingface.co/datasets/{sfy.DATASET_REPO_ID}/resolve/{revision}/{filename}"
        print(f"[prepare] Downloading {filename} ({revision[:12]})...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "local-tts-app-eval/1.0"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            data = resp.read()
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
    return rev_dir


def default_subset_path(cache_dir: Path, size: int, seed: int) -> Path:
    label = "full" if size <= 0 else f"{size}_seed{seed}"
    return cache_dir / f"subset_{label}.jsonl"


def prepare_subset(
    cache_dir: Path = DEFAULT_CACHE_DIR,
    out_path: Optional[Path] = None,
    size: int = sfy.DEFAULT_SUBSET_SIZE,
    seed: int = sfy.DEFAULT_SUBSET_SEED,
    revision: str = sfy.DEFAULT_DATASET_REVISION,
    force_download: bool = False,
) -> Tuple[Path, Dict[str, Any]]:
    rev_dir = download_dataset_files(cache_dir=cache_dir, revision=revision, force=force_download)
    raw_rows = sfy.parse_speechfreq_rows((rev_dir / "benchmark.jsonl").read_bytes())
    items = sfy.parse_speechfreq_items((rev_dir / "items.csv").read_bytes())
    joined = sfy.join_benchmark_and_items(raw_rows, items)
    subset = sfy.build_stratified_subset(joined, size=size, seed=seed)

    target_path = out_path or default_subset_path(cache_dir, size=size, seed=seed)
    sfy.write_jsonl_rows(target_path, subset)
    summary = sfy.summarize_subset(subset)
    summary.update(
        {
            "dataset_repo": sfy.DATASET_REPO_ID,
            "dataset_revision": revision,
            "requested_size": size,
            "seed": seed,
            "license": "speechfreq-yomi-eval-1.0 (evaluation-only; no training/lexicon use)",
            "subset_path": str(target_path),
        }
    )
    summary_path = target_path.with_name(target_path.stem + "_summary.json")
    write_json_atomic(summary_path, summary)
    return target_path, summary


# ---------------------------------------------------------------------------
# ADB & WebSocket device synthesis
# ---------------------------------------------------------------------------


def run_adb(serial: Optional[str], args: Sequence[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    cmd = ["adb"]
    if serial:
        cmd.extend(["-s", serial])
    cmd.extend(args)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def get_battery_temp_c(serial: Optional[str]) -> Optional[float]:
    res = run_adb(serial, ["shell", "dumpsys", "battery"], timeout=10)
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        s = line.strip()
        if s.startswith("temperature:"):
            try:
                return int(s.split(":", 1)[1].strip()) / 10.0
            except ValueError:
                return None
    return None


def http_get_json(url: str, timeout: float = 3.0) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def setup_adb_forward(serial: Optional[str], port: int) -> None:
    res = run_adb(serial, ["forward", f"tcp:{port}", f"tcp:{port}"], timeout=15)
    if res.returncode != 0:
        raise RuntimeError(f"adb forward failed: {res.stderr or res.stdout}")


def keep_screen_awake(serial: Optional[str]) -> None:
    run_adb(serial, ["shell", "svc power stayon usb; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard"], timeout=10)


def restore_screen_stayon(serial: Optional[str]) -> None:
    run_adb(serial, ["shell", "svc power stayon false"], timeout=10)


def start_device_engine(
    serial: Optional[str],
    port: int,
    launch_params: Dict[str, Any],
    timeout_sec: float = 120.0,
) -> Dict[str, Any]:
    keep_screen_awake(serial)
    run_adb(serial, ["shell", "am force-stop com.wearai.localtts.server"], timeout=15)
    time.sleep(0.6)
    run_adb(serial, ["shell", "am start -W -n com.wearai.localtts.server/.ui.MainActivity >/dev/null 2>&1"], timeout=20)
    time.sleep(0.5)

    params_json = json.dumps(launch_params, ensure_ascii=False, separators=(",", ":"))
    shell_cmd = (
        f"am start-foreground-service -n {SERVICE_COMPONENT} -a {ACTION_START} "
        f"--ei port {port} --es launch_params_json {shlex.quote(params_json)}"
    )
    res = run_adb(serial, ["shell", shell_cmd], timeout=20)
    if res.returncode != 0:
        raise RuntimeError(f"adb start-foreground-service failed: {res.stderr or res.stdout}")

    expected_engine = launch_params.get("engineId")
    deadline = time.perf_counter() + timeout_sec
    last_diag: Optional[Dict[str, Any]] = None
    while time.perf_counter() < deadline:
        diag = http_get_json(f"http://127.0.0.1:{port}/v1/diagnostics", timeout=2.0)
        if diag is not None:
            last_diag = diag
            if diag.get("status") == "ok" and (
                not expected_engine or diag.get("activeEngine") == expected_engine
            ):
                return diag
        time.sleep(0.3)
    raise TimeoutError(f"server-app did not become ready within {timeout_sec}s (last={last_diag})")


def cooldown_if_hot(
    serial: Optional[str],
    max_temp_c: float,
    max_wait_sec: int,
    stop_on_hot: bool = False,
) -> Tuple[Optional[float], bool]:
    """
    Check device battery temperature. Returns `(temp_c, should_stop)`.
    When `temp_c >= max_temp_c`, either returns `should_stop=True` (if `stop_on_hot`)
    or sleeps in 10s intervals until `temp_c < max_temp_c - 1.5` or `max_wait_sec` expires.
    """
    temp = get_battery_temp_c(serial)
    if temp is None or temp < max_temp_c:
        return temp, False
    if stop_on_hot:
        print(
            f"[thermal] Battery {temp:.1f}C >= {max_temp_c:.1f}C (--stop-on-hot). Stopping cleanly for resume.",
            flush=True,
        )
        return temp, True
    target = max_temp_c - 1.5
    print(f"[thermal] Battery {temp:.1f}C >= {max_temp_c:.1f}C; cooling down to < {target:.1f}C...", flush=True)
    waited = 0
    while waited < max_wait_sec:
        time.sleep(10)
        waited += 10
        temp = get_battery_temp_c(serial)
        print(f"  ... {waited}s elapsed, temp={temp}C", flush=True)
        if temp is not None and temp < target:
            break
    return temp, False


async def synthesize_single_on_ws(
    ws: Any,
    text: str,
    utt_id: str,
    default_sample_rate: int,
    voice_id: str = "",
    style_instruct: str = "",
    language: str = "ja",
    timeout_sec: float = 120.0,
) -> Tuple[bytes, int, float, float]:
    req: Dict[str, Any] = {
        "type": "synthesize",
        "uttId": utt_id,
        "segIndex": 0,
        "text": text,
        "language": language,
    }
    if voice_id:
        req["voiceId"] = voice_id
    if style_instruct:
        req["styleInstruct"] = style_instruct

    t0 = time.perf_counter()
    await ws.send(json.dumps(req, ensure_ascii=False))

    sample_rate = default_sample_rate
    pcm_buf = bytearray()
    ttfa_ms: Optional[float] = None

    while True:
        msg = await asyncio.wait_for(ws.recv(), timeout=timeout_sec)
        now_ms = (time.perf_counter() - t0) * 1000.0
        if isinstance(msg, bytes):
            _flags, _seg, _seq, sr, payload = decode_ltts_binary_frame(msg)
            if sr > 0:
                sample_rate = sr
            if payload:
                if ttfa_ms is None:
                    ttfa_ms = now_ms
                pcm_buf.extend(payload)
        else:
            obj = json.loads(msg)
            mtype = obj.get("type")
            if mtype == "segment_start":
                sr = int(obj.get("sampleRate", sample_rate))
                if sr > 0:
                    sample_rate = sr
            elif mtype == "segment_end":
                total_gen_ms = now_ms
                return (
                    bytes(pcm_buf),
                    sample_rate,
                    ttfa_ms if ttfa_ms is not None else total_gen_ms,
                    total_gen_ms,
                )
            elif mtype == "error":
                raise RuntimeError(f"Server error ({obj.get('code')}): {obj.get('message')}")
            elif mtype == "cancelled":
                raise RuntimeError("Server cancelled utterance unexpectedly")


def load_synth_metrics(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.is_file():
        return {}
    records: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if isinstance(obj, dict) and "id" in obj:
            records[str(obj["id"])] = obj
    return records


async def run_synthesis_loop(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    ws_url: str,
    voice_id: str = "",
    style_instruct: str = "",
    language: str = "ja",
    timeout_sec: float = 120.0,
    serial: Optional[str] = None,
    use_adb_thermal: bool = False,
    max_temp_c: float = 38.0,
    max_cooldown_sec: int = 120,
    stop_on_hot: bool = False,
    temp_check_every: int = 5,
    cooldown_sec: float = 0.0,
    diag_url: Optional[str] = None,
    recover_callback: Optional[Any] = None,
) -> Dict[str, Any]:
    import websockets  # Lazy import so pure `prepare`/`score`/`compare` have zero external deps

    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "synth_metrics.jsonl"

    pending = [row for row in rows if not is_valid_wav(wav_dir / f"{row['id']}.wav")]
    skipped = len(rows) - len(pending)
    print(
        f"[synthesize] Total={len(rows)}, already completed={skipped}, pending={len(pending)} -> {out_dir}",
        flush=True,
    )
    if not pending:
        return {"total": len(rows), "skipped": skipped, "synthesized": 0, "errors": 0, "stopped_hot": False}

    synthesized = 0
    errors = 0
    stopped_hot = False
    current_temp: Optional[float] = None

    ws = None
    default_sr = 24000

    async def ensure_ws() -> Any:
        nonlocal ws, default_sr
        if ws is not None:
            return ws
        ws = await websockets.connect(ws_url, max_size=16 * 1024 * 1024, ping_interval=None)
        hello_raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
        hello = json.loads(hello_raw) if isinstance(hello_raw, str) else {}
        default_sr = int(hello.get("sampleRate", 24000))
        return ws

    try:
        with metrics_path.open("a", encoding="utf-8", newline="\n") as mf:
            for idx, row in enumerate(pending, start=1):
                row_id = str(row["id"])
                if use_adb_thermal and (idx == 1 or (idx - 1) % max(1, temp_check_every) == 0):
                    current_temp, should_stop = cooldown_if_hot(
                        serial, max_temp_c=max_temp_c, max_wait_sec=max_cooldown_sec, stop_on_hot=stop_on_hot
                    )
                    if should_stop:
                        stopped_hot = True
                        break

                mem_pss: Optional[int] = None
                if diag_url and (idx == 1 or idx % 20 == 0):
                    diag = http_get_json(diag_url, timeout=1.5)
                    if diag and isinstance(diag.get("memoryPssMb"), int):
                        mem_pss = diag["memoryPssMb"]

                wav_out = wav_dir / f"{row_id}.wav"
                try:
                    conn = await ensure_ws()
                    pcm, sr, ttfa_ms, total_gen_ms = await synthesize_single_on_ws(
                        ws=conn,
                        text=str(row["text"]),
                        utt_id=f"sfy_{row_id}",
                        default_sample_rate=default_sr,
                        voice_id=voice_id,
                        style_instruct=style_instruct,
                        language=language,
                        timeout_sec=timeout_sec,
                    )
                    write_pcm16_wav(wav_out, pcm, sample_rate=sr)
                    ac = analyze_pcm16(pcm, sample_rate=sr)
                    rtf = (total_gen_ms / ac["duration_ms"]) if ac["duration_ms"] > 0 else float("inf")
                    metric = SynthMetric(
                        id=row_id,
                        bin=int(row["bin"]),
                        surface=str(row.get("surface", "")),
                        reading=str(row.get("reading", "")),
                        ttfa_ms=round(ttfa_ms, 1),
                        total_gen_ms=round(total_gen_ms, 1),
                        audio_duration_ms=round(ac["duration_ms"], 1),
                        rtf=round(rtf, 4) if math.isfinite(rtf) else 999.0,
                        sample_rate=sr,
                        rms=round(ac["rms"], 5),
                        peak=round(ac["peak"], 5),
                        silence_ratio=round(ac["silence_ratio"], 4),
                        is_digital_silence=bool(ac["is_digital_silence"]),
                        wav_sha256=sha256_file(wav_out),
                        battery_temp_c=current_temp,
                        memory_pss_mb=mem_pss,
                        error=None,
                        timestamp=datetime.now().isoformat(timespec="seconds"),
                    )
                    mf.write(json.dumps(asdict(metric), ensure_ascii=False) + "\n")
                    mf.flush()
                    synthesized += 1
                    silence_tag = " [SILENCE!]" if metric.is_digital_silence else ""
                    temp_tag = f" {current_temp:.1f}C" if current_temp is not None else ""
                    print(
                        f"  [{skipped + idx}/{len(rows)}] {row_id} (bin {row['bin']:3d} {row['surface']}) "
                        f"dur={metric.audio_duration_ms/1000:.2f}s gen={metric.total_gen_ms/1000:.2f}s "
                        f"RTF={metric.rtf:.2f} TTFA={metric.ttfa_ms:.0f}ms{temp_tag}{silence_tag}",
                        flush=True,
                    )
                except Exception as exc:
                    errors += 1
                    err_text = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                    # Drop broken WS connection so next utterance reconnects cleanly.
                    if ws is not None:
                        try:
                            await ws.close()
                        except Exception:
                            pass
                        ws = None
                    metric = SynthMetric(
                        id=row_id,
                        bin=int(row["bin"]),
                        surface=str(row.get("surface", "")),
                        reading=str(row.get("reading", "")),
                        ttfa_ms=0.0,
                        total_gen_ms=0.0,
                        audio_duration_ms=0.0,
                        rtf=999.0,
                        sample_rate=0,
                        rms=0.0,
                        peak=0.0,
                        silence_ratio=1.0,
                        is_digital_silence=True,
                        wav_sha256="",
                        battery_temp_c=current_temp,
                        memory_pss_mb=mem_pss,
                        error=err_text,
                        timestamp=datetime.now().isoformat(timespec="seconds"),
                    )
                    mf.write(json.dumps(asdict(metric), ensure_ascii=False) + "\n")
                    mf.flush()
                    print(f"  [{skipped + idx}/{len(rows)}] {row_id} ERROR: {err_text}", flush=True)
                    if recover_callback is not None and idx < len(pending):
                        print("  [recover] Restarting server-app after synthesis/connection error...", flush=True)
                        try:
                            recover_callback()
                            print("  [recover] server-app recovered cleanly.", flush=True)
                        except Exception as rec_exc:
                            rec_err = f"{type(rec_exc).__name__}: {rec_exc}" if str(rec_exc) else type(rec_exc).__name__
                            print(f"  [recover] Restart failed: {rec_err}", flush=True)

                if cooldown_sec > 0.0 and idx < len(pending):
                    await asyncio.sleep(cooldown_sec)
    finally:
        if ws is not None:
            try:
                await ws.close()
            except Exception:
                pass

    return {
        "total": len(rows),
        "skipped": skipped,
        "synthesized": synthesized,
        "errors": errors,
        "stopped_hot": stopped_hot,
    }


# ---------------------------------------------------------------------------
# Kana-Whisper ASR transcription (resumable, official-compatible)
# ---------------------------------------------------------------------------


def read_transcripts_jsonl(
    path: Path,
    wav_dir: Optional[Path] = None,
    field: str = "kana",
    verify_sha256: bool = True,
) -> Dict[str, str]:
    transcripts: Dict[str, str] = {}
    if not path.is_file():
        return transcripts
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        item = json.loads(raw)
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get(field), str):
            raise ValueError(f"Expected string id and '{field}' in {path}:{line_no}")
        key = item["id"]
        if verify_sha256 and wav_dir is not None and "wav_sha256" in item:
            audio = wav_dir / f"{key}.wav"
            if not audio.is_file() or sha256_file(audio) != item["wav_sha256"]:
                raise ValueError(
                    f"Audio changed or missing for {key} compared to cached {path}. Use a fresh --out-dir."
                )
        transcripts[key] = item[field]
    return transcripts


def _load_wav_16k_mono(data: bytes) -> Any:
    try:
        import librosa  # type: ignore[import-not-found]

        audio, _ = librosa.load(io.BytesIO(data), sr=ASR_SAMPLE_RATE, mono=True)
        return audio
    except ImportError:
        import numpy as np

        with wave.open(io.BytesIO(data), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw != 2:
            raise ValueError(f"Fallback WAV loader expects 16-bit PCM, got {sw * 8}-bit")
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        if sr != ASR_SAMPLE_RATE and arr.size > 0:
            out_len = max(1, int(round(arr.size * ASR_SAMPLE_RATE / sr)))
            idx = np.linspace(0, arr.size - 1, out_len, dtype=np.float64)
            arr = np.interp(idx, np.arange(arr.size, dtype=np.float64), arr).astype(np.float32)
        return arr


def run_kana_whisper_asr(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    device: str = "auto",
    batch_size: int = 8,
    dtype_name: str = "auto",
    asr_model_id: str = KANA_WHISPER_REPO,
) -> Dict[str, str]:
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor  # type: ignore[import-not-found]
    except ImportError as exc:
        rel_script = "eval-tools/scripts/benchmark_speechfreq_yomi.py"
        raise RuntimeError(
            f"Missing ASR dependency ({exc}). Run with uv (no global install needed):\n"
            f"  uv run --python 3.12 --with torch --with transformers==4.57.3 --with librosa "
            f"--with soundfile --with huggingface-hub python {rel_script} asr --out-dir \"{out_dir}\" --device cpu\n"
            f"Or upload '{out_dir / 'wav'}' to Google Colab GPU for fast batch transcription."
        ) from exc

    wav_dir = out_dir / "wav"
    transcripts_path = out_dir / "transcripts.jsonl"
    transcripts = read_transcripts_jsonl(transcripts_path, wav_dir=wav_dir, field="kana", verify_sha256=True)

    available = [str(r["id"]) for r in rows if is_valid_wav(wav_dir / f"{r['id']}.wav")]
    pending = [key for key in available if key not in transcripts]
    print(
        f"[asr] Available WAVs={len(available)}/{len(rows)}, cached={len(transcripts)}, pending={len(pending)}",
        flush=True,
    )
    if not pending:
        return transcripts

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if dtype_name == "auto":
        torch_dtype = torch.float16 if resolved_device == "cuda" else torch.float32
    elif dtype_name == "float16":
        torch_dtype = torch.float16
    elif dtype_name == "bfloat16":
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32

    print(f"[asr] Loading {asr_model_id} on {resolved_device} ({torch_dtype})...", flush=True)
    processor = AutoProcessor.from_pretrained(asr_model_id)
    model = (
        AutoModelForSpeechSeq2Seq.from_pretrained(asr_model_id, dtype=torch_dtype, use_safetensors=True)
        .to(resolved_device)
        .eval()
    )

    with transcripts_path.open("a+b") as fh:
        if fh.tell():
            fh.seek(-1, io.SEEK_END)
            if fh.read(1) != b"\n":
                fh.write(b"\n")
        done = 0
        for start in range(0, len(pending), max(1, batch_size)):
            keys = pending[start : start + batch_size]
            t0 = time.perf_counter()
            audio_batch = []
            digests: Dict[str, str] = {}
            for key in keys:
                raw_bytes = (wav_dir / f"{key}.wav").read_bytes()
                digests[key] = hashlib.sha256(raw_bytes).hexdigest()
                audio_batch.append(_load_wav_16k_mono(raw_bytes))

            features = processor.feature_extractor(
                audio_batch, sampling_rate=ASR_SAMPLE_RATE, return_tensors="pt"
            )
            with torch.inference_mode():
                tokens = model.generate(
                    input_features=features.input_features.to(resolved_device, torch_dtype),
                    language="ja",
                    task="transcribe",
                    max_new_tokens=ASR_MAX_NEW_TOKENS,
                )
            decoded = processor.batch_decode(tokens, skip_special_tokens=True)
            for key, kana_text in zip(keys, decoded):
                rec = {"id": key, "kana": kana_text, "wav_sha256": digests[key]}
                fh.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
                transcripts[key] = kana_text
            fh.flush()
            done += len(keys)
            dt = time.perf_counter() - t0
            print(f"  [asr] {done}/{len(pending)} transcribed ({dt:.1f}s for batch of {len(keys)})", flush=True)

    return transcripts


# ---------------------------------------------------------------------------
# Scoring & HTML report generation
# ---------------------------------------------------------------------------


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if val is not None else "N/A"


def _fmt_num(val: Optional[float], digits: int = 3) -> str:
    return f"{val:.{digits}f}" if val is not None else "N/A"


def summarize_synth_metrics(metrics: Mapping[str, Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if not metrics:
        return None
    vals = list(metrics.values())
    ok = [m for m in vals if not m.get("error")]
    rtfs = [float(m["rtf"]) for m in ok if float(m.get("rtf", 999.0)) < 900.0]
    ttfas = [float(m["ttfa_ms"]) for m in ok if float(m.get("ttfa_ms", 0.0)) > 0.0]
    temps = [float(m["battery_temp_c"]) for m in vals if m.get("battery_temp_c") is not None]
    silences = sum(1 for m in ok if m.get("is_digital_silence"))
    return {
        "recorded": len(vals),
        "succeeded": len(ok),
        "errors": len(vals) - len(ok),
        "digital_silence_count": silences,
        "avg_rtf": (sum(rtfs) / len(rtfs)) if rtfs else None,
        "avg_ttfa_ms": (sum(ttfas) / len(ttfas)) if ttfas else None,
        "max_battery_temp_c": max(temps) if temps else None,
    }


def render_single_html_report(
    run_name: str,
    rows: Sequence[Mapping[str, Any]],
    results: Sequence[Mapping[str, Any]],
    summary: Mapping[str, Any],
    transcripts: Mapping[str, str],
    synth_metrics: Mapping[str, Mapping[str, Any]],
    out_path: Path,
) -> None:
    row_by_id = {str(r["id"]): r for r in rows}

    subgroup_order = [
        ("absent", "未出現語 (bin 100)"),
        ("rarest", "最希少帯 (bin 0–9)"),
        ("proper", "固有名詞 (proper)"),
        ("minority_reading", "少数派読み (minority)"),
        ("regular", "一般語 (regular)"),
        ("targeted", "targeted=1"),
        ("non_targeted", "targeted=0"),
    ]
    sg_rows_html = []
    for key, label in subgroup_order:
        sg = summary.get("subgroups", {}).get(key)
        if not sg:
            continue
        acc = sg.get("accuracy")
        bar_w = int(round((acc or 0.0) * 100))
        sg_rows_html.append(
            f"<tr><td>{html.escape(label)}</td>"
            f"<td>{sg['correct']}/{sg['sentences']}</td>"
            f"<td><strong>{_fmt_pct(acc)}</strong>"
            f"<div class='bar-bg'><div class='bar' style='width:{bar_w}%'></div></div></td>"
            f"<td>{_fmt_num(sg.get('mean_span_cer'))}</td>"
            f"<td>{sg['missing']}</td></tr>"
        )

    decile_rows_html = []
    for band in summary.get("by_decile", []):
        acc = band.get("accuracy")
        bar_w = int(round((acc or 0.0) * 100))
        decile_rows_html.append(
            f"<tr><td><code>{html.escape(str(band['band']))}</code></td>"
            f"<td>{band['correct']}/{band['sentences']}</td>"
            f"<td><strong>{_fmt_pct(acc)}</strong>"
            f"<div class='bar-bg'><div class='bar' style='width:{bar_w}%'></div></div></td>"
            f"<td>{band['missing']}</td></tr>"
        )

    synth_summary = summary.get("synthesis")
    synth_cards = ""
    if synth_summary:
        synth_cards = (
            f"<div class='card'><div class='k'>Avg RTF</div><div class='v'>{_fmt_num(synth_summary.get('avg_rtf'), 2)}</div></div>"
            f"<div class='card'><div class='k'>Avg TTFA</div><div class='v'>{_fmt_num(synth_summary.get('avg_ttfa_ms'), 0)} ms</div></div>"
            f"<div class='card'><div class='k'>Digital Silence</div><div class='v'>{synth_summary.get('digital_silence_count', 0)}</div></div>"
            f"<div class='card'><div class='k'>Max Battery Temp</div><div class='v'>{_fmt_num(synth_summary.get('max_battery_temp_c'), 1)} °C</div></div>"
        )

    # Error / all-item inspection table (errors first, then correct)
    sorted_results = sorted(results, key=lambda r: (bool(r["correct"]), int(r["bin"]), str(r["id"])))
    detail_rows_html = []
    for res in sorted_results:
        rid = str(res["id"])
        row = row_by_id.get(rid, {})
        status = "MISSING" if res["missing"] else ("OK" if res["correct"] else "WRONG")
        cls = "row-miss" if res["missing"] else ("row-ok" if res["correct"] else "row-err")
        text = str(row.get("text", ""))
        left = int(row.get("target_start", 0))
        right = int(row.get("target_end", 0))
        if 0 <= left < right <= len(text):
            text_html = (
                html.escape(text[:left])
                + f"<mark>{html.escape(text[left:right])}</mark>"
                + html.escape(text[right:])
            )
        else:
            text_html = html.escape(text)
        wav_rel = f"wav/{rid}.wav"
        has_wav = (out_path.parent / wav_rel).is_file()
        audio_cell = (
            f"<audio controls preload='none' src='{html.escape(wav_rel)}'></audio>"
            if has_wav
            else "<span class='muted'>-</span>"
        )
        m = synth_metrics.get(rid)
        rtf_cell = f"{m['rtf']:.2f}" if m and not m.get("error") else "-"
        detail_rows_html.append(
            f"<tr class='{cls}' data-status='{status}'>"
            f"<td><code>{html.escape(rid)}</code><br><span class='muted'>bin {res['bin']} / {html.escape(str(res['stratum']))}</span></td>"
            f"<td><span class='badge badge-{status.lower()}'>{status}</span></td>"
            f"<td>{text_html}</td>"
            f"<td><strong>{html.escape(str(res['surface']))}</strong><br>正解: <code>{html.escape(str(res['reading']))}</code><br>"
            f"認識: <code>{html.escape(str(res.get('target_hyp') or '-'))}</code></td>"
            f"<td>{_fmt_num(res.get('span_cer'), 2)} / {_fmt_num(res.get('sent_cer'), 2)}</td>"
            f"<td>{rtf_cell}</td>"
            f"<td>{audio_cell}<br><small class='muted'>{html.escape(transcripts.get(rid, '')[:80])}</small></td>"
            f"</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>SpeechFreq-Yomi Evaluation — {html.escape(run_name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
  h1, h2 {{ color: #f8fafc; margin-top: 28px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin: 16px 0; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 14px; }}
  .card .k {{ font-size: 12px; color: #94a3b8; }}
  .card .v {{ font-size: 22px; font-weight: 700; color: #f8fafc; margin-top: 4px; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(380px, 1fr)); gap: 20px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 8px; }}
  th, td {{ border: 1px solid #334155; padding: 7px 9px; text-align: left; vertical-align: top; }}
  th {{ background: #1e293b; position: sticky; top: 0; }}
  .bar-bg {{ background: #0b1220; height: 6px; border-radius: 3px; margin-top: 4px; overflow: hidden; }}
  .bar {{ background: #38bdf8; height: 100%; }}
  mark {{ background: #f59e0b33; color: #fde68a; padding: 1px 3px; border-radius: 3px; }}
  .muted {{ color: #94a3b8; font-size: 11px; }}
  .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-weight: 700; font-size: 11px; }}
  .badge-ok {{ background: #14532d; color: #86efac; }}
  .badge-wrong {{ background: #7f1d1d; color: #fca5a5; }}
  .badge-missing {{ background: #78350f; color: #fcd34d; }}
  tr.row-err {{ background: #1f1318; }}
  tr.row-miss {{ background: #1e1a10; }}
  .controls {{ margin: 12px 0; display: flex; gap: 8px; flex-wrap: wrap; }}
  button {{ background: #1e293b; color: #e2e8f0; border: 1px solid #475569; padding: 6px 12px; border-radius: 6px; cursor: pointer; }}
  button.active {{ background: #0284c7; border-color: #38bdf8; }}
  audio {{ height: 28px; width: 200px; }}
  .notice {{ background: #1e293b; border-left: 4px solid #f59e0b; padding: 10px 14px; font-size: 12px; color: #cbd5e1; margin: 12px 0; }}
</style>
</head>
<body>
  <h1>SpeechFreq-Yomi Reading Accuracy Report: {html.escape(run_name)}</h1>
  <div class="notice">
    Benchmark: <strong>SpeechFreq-Yomi (Sakana AI)</strong> — Evaluation-only under
    <code>speechfreq-yomi-eval-1.0</code>. Do NOT copy misread entries into training data or pronunciation dictionaries.
  </div>
  <div class="cards">
    <div class="card"><div class="k">Overall Accuracy</div><div class="v">{_fmt_pct(summary.get('accuracy'))}</div></div>
    <div class="card"><div class="k">Correct / Total</div><div class="v">{summary['correct']} / {summary['sentences']}</div></div>
    <div class="card"><div class="k">Missing</div><div class="v">{summary['missing']}</div></div>
    <div class="card"><div class="k">Spearman's ρ (0–99)</div><div class="v">{_fmt_num(summary.get('spearman'), 3)}</div></div>
    <div class="card"><div class="k">Mean Span CER</div><div class="v">{_fmt_num(summary.get('mean_span_cer'), 3)}</div></div>
    <div class="card"><div class="k">Mean Sent CER</div><div class="v">{_fmt_num(summary.get('mean_sent_cer'), 3)}</div></div>
    {synth_cards}
  </div>

  <div class="grid2">
    <div>
      <h2>Subgroup Breakdown</h2>
      <table>
        <thead><tr><th>Subgroup</th><th>Correct</th><th>Accuracy</th><th>Span CER</th><th>Missing</th></tr></thead>
        <tbody>{''.join(sg_rows_html)}</tbody>
      </table>
    </div>
    <div>
      <h2>Frequency Decile Breakdown</h2>
      <table>
        <thead><tr><th>Frequency Band</th><th>Correct</th><th>Accuracy</th><th>Missing</th></tr></thead>
        <tbody>{''.join(decile_rows_html)}</tbody>
      </table>
    </div>
  </div>

  <h2>Sentence Inspection (Errors First)</h2>
  <div class="controls">
    <button class="active" onclick="filterRows('ALL', this)">All ({len(results)})</button>
    <button onclick="filterRows('WRONG', this)">Wrong ({sum(1 for r in results if not r['correct'] and not r['missing'])})</button>
    <button onclick="filterRows('MISSING', this)">Missing ({summary['missing']})</button>
    <button onclick="filterRows('OK', this)">Correct ({summary['correct']})</button>
  </div>
  <table id="details">
    <thead><tr><th>ID / Bin</th><th>Status</th><th>Sentence (Target Highlighted)</th><th>Target vs Heard</th><th>Span / Sent CER</th><th>RTF</th><th>Audio &amp; ASR Kana</th></tr></thead>
    <tbody>{''.join(detail_rows_html)}</tbody>
  </table>
<script>
function filterRows(status, btn) {{
  document.querySelectorAll('.controls button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#details tbody tr').forEach(tr => {{
    tr.style.display = (status === 'ALL' || tr.dataset.status === status) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")


def score_run(
    rows: Sequence[Mapping[str, Any]],
    out_dir: Path,
    transcripts_path: Optional[Path] = None,
    transcript_field: str = "kana",
    verify_wav_sha256: bool = True,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    t_path = transcripts_path or (out_dir / "transcripts.jsonl")
    wav_dir = out_dir / "wav"
    transcripts = read_transcripts_jsonl(
        t_path,
        wav_dir=wav_dir if verify_wav_sha256 and wav_dir.is_dir() else None,
        field=transcript_field,
        verify_sha256=verify_wav_sha256,
    )
    results, summary, by_freq, by_decile = sfy.score_dataset(rows, transcripts)

    synth_metrics = load_synth_metrics(out_dir / "synth_metrics.jsonl")
    synth_summary = summarize_synth_metrics(synth_metrics)
    if synth_summary is not None:
        summary["synthesis"] = synth_summary

    run_manifest = out_dir / "run.json"
    if run_manifest.is_file():
        summary["run"] = json.loads(run_manifest.read_text(encoding="utf-8"))

    sfy.write_jsonl_rows(out_dir / "scores.jsonl", results)

    with (out_dir / "by_frequency.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfy.BY_FREQUENCY_FIELDS)
        w.writeheader()
        w.writerows(by_freq)

    with (out_dir / "by_decile.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfy.BY_DECILE_FIELDS)
        w.writeheader()
        w.writerows(by_decile)

    write_json_atomic(out_dir / "summary.json", summary)
    render_single_html_report(
        run_name=run_name or out_dir.name,
        rows=rows,
        results=results,
        summary=summary,
        transcripts=transcripts,
        synth_metrics=synth_metrics,
        out_path=out_dir / "report.html",
    )
    return summary


# ---------------------------------------------------------------------------
# Multi-engine comparison
# ---------------------------------------------------------------------------


def compare_runs(run_specs: Sequence[Tuple[str, Path]], out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    for name, rdir in run_specs:
        summary_path = rdir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing summary.json in {rdir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sg = summary.get("subgroups", {})
        synth = summary.get("synthesis") or {}
        entries.append(
            {
                "name": name,
                "dir": str(rdir),
                "sentences": summary.get("sentences", 0),
                "correct": summary.get("correct", 0),
                "missing": summary.get("missing", 0),
                "overall_accuracy": summary.get("accuracy"),
                "absent_accuracy": (sg.get("absent") or {}).get("accuracy"),
                "rarest_accuracy": (sg.get("rarest") or {}).get("accuracy"),
                "proper_accuracy": (sg.get("proper") or {}).get("accuracy"),
                "minority_accuracy": (sg.get("minority_reading") or {}).get("accuracy"),
                "regular_accuracy": (sg.get("regular") or {}).get("accuracy"),
                "spearman": summary.get("spearman"),
                "mean_span_cer": summary.get("mean_span_cer"),
                "mean_sent_cer": summary.get("mean_sent_cer"),
                "avg_rtf": synth.get("avg_rtf"),
                "avg_ttfa_ms": synth.get("avg_ttfa_ms"),
                "by_decile": {b["band"]: b["accuracy"] for b in summary.get("by_decile", [])},
            }
        )

    entries.sort(key=lambda e: -(e["overall_accuracy"] if e["overall_accuracy"] is not None else -1.0))
    comparison = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "benchmark": "SpeechFreq-Yomi (Sakana AI)",
        "runs": entries,
    }
    write_json_atomic(out_dir / "comparison.json", comparison)

    all_bands = sorted({b for e in entries for b in e["by_decile"].keys()})
    summary_rows = []
    for e in entries:
        summary_rows.append(
            f"<tr><td><strong>{html.escape(e['name'])}</strong></td>"
            f"<td>{e['correct']}/{e['sentences']} ({e['missing']} miss)</td>"
            f"<td><strong>{_fmt_pct(e['overall_accuracy'])}</strong></td>"
            f"<td>{_fmt_pct(e['absent_accuracy'])}</td>"
            f"<td>{_fmt_pct(e['rarest_accuracy'])}</td>"
            f"<td>{_fmt_pct(e['proper_accuracy'])}</td>"
            f"<td>{_fmt_pct(e['minority_accuracy'])}</td>"
            f"<td>{_fmt_num(e['spearman'], 3)}</td>"
            f"<td>{_fmt_num(e['mean_span_cer'], 3)}</td>"
            f"<td>{_fmt_num(e['avg_rtf'], 2)}</td>"
            f"<td>{_fmt_num(e['avg_ttfa_ms'], 0)} ms</td></tr>"
        )

    decile_header = "".join(f"<th>{html.escape(e['name'])}</th>" for e in entries)
    decile_rows = []
    for band in all_bands:
        cells = "".join(f"<td>{_fmt_pct(e['by_decile'].get(band))}</td>" for e in entries)
        decile_rows.append(f"<tr><td><code>{html.escape(band)}</code></td>{cells}</tr>")

    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>SpeechFreq-Yomi Multi-Engine Comparison</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
  h1, h2 {{ color: #f8fafc; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin: 14px 0; }}
  th, td {{ border: 1px solid #334155; padding: 8px 10px; text-align: left; }}
  th {{ background: #1e293b; }}
  tr:nth-child(even) {{ background: #111c33; }}
</style>
</head>
<body>
  <h1>SpeechFreq-Yomi On-Device TTS Comparison</h1>
  <p>Benchmark: <strong>SpeechFreq-Yomi (Sakana AI)</strong> — Evaluation-only (<code>speechfreq-yomi-eval-1.0</code>).</p>
  <h2>Overall &amp; Subgroup Accuracy</h2>
  <table>
    <thead>
      <tr>
        <th>Engine</th><th>Scored</th><th>Overall</th><th>Absent (100)</th><th>Rarest (0–9)</th>
        <th>Proper</th><th>Minority</th><th>Spearman ρ</th><th>Span CER</th><th>Avg RTF</th><th>Avg TTFA</th>
      </tr>
    </thead>
    <tbody>{''.join(summary_rows)}</tbody>
  </table>
  <h2>Accuracy by Frequency Decile</h2>
  <table>
    <thead><tr><th>Band</th>{decile_header}</tr></thead>
    <tbody>{''.join(decile_rows)}</tbody>
  </table>
</body>
</html>
"""
    (out_dir / "comparison_report.html").write_text(doc, encoding="utf-8")
    return comparison


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


def _resolve_launch_params(preset: str, custom_json: Optional[str]) -> Optional[Dict[str, Any]]:
    if custom_json:
        if custom_json.startswith("@"):
            return json.loads(Path(custom_json[1:]).read_text(encoding="utf-8"))
        return json.loads(custom_json)
    if preset not in ENGINE_PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available: {', '.join(sorted(ENGINE_PRESETS))}")
    raw = ENGINE_PRESETS[preset]
    return dict(raw) if raw is not None else None


def _ensure_subset(args: argparse.Namespace) -> Tuple[Path, List[Dict[str, Any]]]:
    subset_path: Optional[Path] = getattr(args, "subset", None)
    if subset_path is not None:
        if not subset_path.is_file():
            raise FileNotFoundError(f"Subset file not found: {subset_path}")
        rows = sfy.load_jsonl_rows(subset_path)
    else:
        cache_dir: Path = getattr(args, "cache_dir", DEFAULT_CACHE_DIR)
        size: int = getattr(args, "size", sfy.DEFAULT_SUBSET_SIZE)
        seed: int = getattr(args, "seed", sfy.DEFAULT_SUBSET_SEED)
        revision: str = getattr(args, "revision", sfy.DEFAULT_DATASET_REVISION)
        subset_path = default_subset_path(cache_dir, size=size, seed=seed)
        if not subset_path.is_file():
            subset_path, _ = prepare_subset(cache_dir=cache_dir, out_path=subset_path, size=size, seed=seed, revision=revision)
        rows = sfy.load_jsonl_rows(subset_path)
    limit = getattr(args, "limit", None)
    if limit is not None:
        rows = rows[:limit]
    return subset_path, rows


def cmd_prepare(args: argparse.Namespace) -> int:
    out_path, summary = prepare_subset(
        cache_dir=args.cache_dir,
        out_path=args.out,
        size=args.size,
        seed=args.seed,
        revision=args.revision,
        force_download=args.force_download,
    )
    print(f"[prepare] Wrote {summary['sentences']} sentences ({summary['unique_items']} unique items, "
          f"{summary['unique_bins']} bins) -> {out_path}")
    print(f"[prepare] Strata: {summary['by_stratum']} | targeted={summary['targeted']} / non_targeted={summary['non_targeted']}")
    print(f"[prepare] Bands:  {summary['by_band']}")
    return 0


def cmd_synthesize(args: argparse.Namespace) -> int:
    subset_path, rows = _ensure_subset(args)
    out_dir: Path = args.out_dir or (DEFAULT_RUNS_ROOT / f"{args.preset}_{len(rows)}")
    out_dir.mkdir(parents=True, exist_ok=True)

    launch_params = _resolve_launch_params(args.preset, args.launch_params_json)
    use_adb = args.ws_url is None
    ws_url = args.ws_url or f"ws://127.0.0.1:{args.port}/v1/tts/stream"
    diag_url = None if args.ws_url else f"http://127.0.0.1:{args.port}/v1/diagnostics"

    diag_info: Optional[Dict[str, Any]] = None
    if use_adb:
        setup_adb_forward(args.serial, args.port)
        if launch_params is not None and not args.no_restart:
            print(f"[synthesize] Starting server-app preset '{args.preset}' ({launch_params.get('engineId')})...", flush=True)
            diag_info = start_device_engine(args.serial, args.port, launch_params, timeout_sec=args.start_timeout)
        else:
            diag_info = http_get_json(diag_url or "", timeout=3.0)
            if diag_info is None:
                raise RuntimeError(
                    f"No running server-app responded at {diag_url}. Start the server on device or omit --no-restart."
                )
        print(
            f"[synthesize] Ready: activeEngine={diag_info.get('activeEngine')} "
            f"sr={diag_info.get('sampleRate')} pss={diag_info.get('memoryPssMb')}MB",
            flush=True,
        )

    manifest = {
        "benchmark": sfy.DATASET_REPO_ID,
        "dataset_revision": getattr(args, "revision", sfy.DEFAULT_DATASET_REVISION),
        "subset_path": str(subset_path),
        "sentences": len(rows),
        "preset": args.preset,
        "launch_params": launch_params,
        "ws_url": ws_url,
        "device_diagnostics": diag_info,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    write_json_atomic(out_dir / "run.json", manifest)

    recover_cb = None
    if use_adb and launch_params is not None and not args.no_restart and not args.disable_auto_recover:
        def _recover() -> None:
            setup_adb_forward(args.serial, args.port)
            start_device_engine(args.serial, args.port, launch_params, timeout_sec=args.start_timeout)
        recover_cb = _recover

    try:
        stats = asyncio.run(
            run_synthesis_loop(
                rows=rows,
                out_dir=out_dir,
                ws_url=ws_url,
                voice_id=args.voice_id or (launch_params.get("selectedVoiceId", "") if launch_params else ""),
                style_instruct=args.style_instruct,
                language="ja",
                timeout_sec=args.timeout_sec,
                serial=args.serial,
                use_adb_thermal=use_adb and not args.disable_thermal_guard,
                max_temp_c=args.max_temp_c,
                max_cooldown_sec=args.max_cooldown_sec,
                stop_on_hot=args.stop_on_hot,
                temp_check_every=args.temp_check_every,
                cooldown_sec=args.cooldown_sec,
                diag_url=diag_url,
                recover_callback=recover_cb,
            )
        )
    finally:
        if use_adb and launch_params is not None and not args.no_restart:
            restore_screen_stayon(args.serial)

    print(
        f"[synthesize] Done: synthesized={stats['synthesized']}, skipped={stats['skipped']}, "
        f"errors={stats['errors']}, stopped_hot={stats['stopped_hot']} -> {out_dir}",
        flush=True,
    )
    return 2 if stats["stopped_hot"] else 0


def cmd_asr(args: argparse.Namespace) -> int:
    _subset_path, rows = _ensure_subset(args)
    run_kana_whisper_asr(
        rows=rows,
        out_dir=args.out_dir,
        device=args.device,
        batch_size=args.batch_size,
        dtype_name=args.dtype,
        asr_model_id=args.asr_model,
    )
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    _subset_path, rows = _ensure_subset(args)
    summary = score_run(
        rows=rows,
        out_dir=args.out_dir,
        transcripts_path=args.transcripts,
        transcript_field=args.transcript_field,
        verify_wav_sha256=not args.skip_wav_verify,
        run_name=args.run_name,
    )
    sg = summary["subgroups"]
    print(
        f"[score] {args.out_dir.name}: overall={_fmt_pct(summary['accuracy'])} "
        f"({summary['correct']}/{summary['sentences']}, miss={summary['missing']}) | "
        f"absent={_fmt_pct(sg['absent']['accuracy'])} | rarest={_fmt_pct(sg['rarest']['accuracy'])} | "
        f"proper={_fmt_pct(sg['proper']['accuracy'])} | minority={_fmt_pct(sg['minority_reading']['accuracy'])} | "
        f"spearman={_fmt_num(summary['spearman'], 3)}"
    )
    print(f"[score] Report -> {args.out_dir / 'report.html'}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    specs: List[Tuple[str, Path]] = []
    if args.runs:
        for raw in args.runs:
            if "=" in raw:
                name, path_str = raw.split("=", 1)
                specs.append((name.strip(), Path(path_str.strip())))
            else:
                p = Path(raw)
                specs.append((p.name, p))
    if args.runs_dir:
        for child in sorted(args.runs_dir.iterdir()):
            if child.is_dir() and (child / "summary.json").is_file():
                specs.append((child.name, child))
    if not specs:
        raise ValueError("Provide --runs name=dir ... or --runs-dir path")
    comp = compare_runs(specs, args.out_dir)
    print(f"[compare] Compared {len(comp['runs'])} runs -> {args.out_dir / 'comparison_report.html'}")
    for e in comp["runs"]:
        print(
            f"  {e['name']:24s} overall={_fmt_pct(e['overall_accuracy']):>6s}  "
            f"absent={_fmt_pct(e['absent_accuracy']):>6s}  rarest={_fmt_pct(e['rarest_accuracy']):>6s}  "
            f"RTF={_fmt_num(e['avg_rtf'], 2)}"
        )
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    rc = cmd_synthesize(args)
    if rc != 0:
        return rc
    if not args.skip_asr:
        cmd_asr(args)
        cmd_score(args)
    else:
        print(f"[all] Skipped ASR (--skip-asr). WAVs are ready in {args.out_dir / 'wav'} for Colab/GPU ASR.")
    return 0


def _add_subset_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--subset", type=Path, default=None, help="Path to prebuilt subset JSONL")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Dataset cache directory (gitignored)")
    p.add_argument("--size", type=int, default=sfy.DEFAULT_SUBSET_SIZE, help="Stratified subset size (0 = all 15,150)")
    p.add_argument("--seed", type=int, default=sfy.DEFAULT_SUBSET_SEED, help="Deterministic sampling seed")
    p.add_argument("--revision", default=sfy.DEFAULT_DATASET_REVISION, help="Hugging Face dataset commit SHA")
    p.add_argument("--limit", type=int, default=None, help="Optional limit on first N sentences (smoke test)")


def _add_synth_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="current", choices=sorted(ENGINE_PRESETS), help="server-app engine preset")
    p.add_argument("--launch-params-json", default=None, help="Custom EngineLaunchParams JSON or @file.json")
    p.add_argument("--out-dir", type=Path, default=None, help="Run output directory (wav/, synth_metrics.jsonl, etc.)")
    p.add_argument("--serial", default=None, help="ADB device serial")
    p.add_argument("--port", type=int, default=DEFAULT_PORT, help="server-app port (default 18080)")
    p.add_argument("--ws-url", default=None, help="Direct WebSocket URL (skips ADB forward/restart)")
    p.add_argument("--no-restart", action="store_true", help="Do not restart server-app before synthesizing")
    p.add_argument("--voice-id", default="", help="Optional voiceId override")
    p.add_argument("--style-instruct", default="", help="Optional styleInstruct override")
    p.add_argument("--timeout-sec", type=float, default=120.0, help="Per-utterance WebSocket timeout")
    p.add_argument("--start-timeout", type=float, default=120.0, help="Device engine startup timeout")
    p.add_argument("--max-temp-c", type=float, default=38.0, help="Battery thermal guard threshold in Celsius")
    p.add_argument("--max-cooldown-sec", type=int, default=120, help="Max wait seconds when cooling down")
    p.add_argument("--stop-on-hot", action="store_true", help="Stop cleanly for later resume when battery is hot")
    p.add_argument("--temp-check-every", type=int, default=5, help="Check battery temperature every N utterances")
    p.add_argument("--cooldown-sec", type=float, default=0.0, help="Optional fixed sleep between utterances")
    p.add_argument("--disable-thermal-guard", action="store_true", help="Disable ADB battery temperature checks")
    p.add_argument("--disable-auto-recover", action="store_true", help="Do not restart server-app automatically after an error")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Download dataset and generate deterministic stratified subset")
    p_prep.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p_prep.add_argument("--out", type=Path, default=None, help="Output subset JSONL path")
    p_prep.add_argument("--size", type=int, default=sfy.DEFAULT_SUBSET_SIZE)
    p_prep.add_argument("--seed", type=int, default=sfy.DEFAULT_SUBSET_SEED)
    p_prep.add_argument("--revision", default=sfy.DEFAULT_DATASET_REVISION)
    p_prep.add_argument("--force-download", action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    p_syn = sub.add_parser("synthesize", help="Synthesize subset sentences on Android device via WebSocket")
    _add_subset_args(p_syn)
    _add_synth_args(p_syn)
    p_syn.set_defaults(func=cmd_synthesize)

    p_asr = sub.add_parser("asr", help="Transcribe WAVs with Kana-Whisper (resumable)")
    _add_subset_args(p_asr)
    p_asr.add_argument("--out-dir", type=Path, required=True)
    p_asr.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_asr.add_argument("--batch-size", type=int, default=8)
    p_asr.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p_asr.add_argument("--asr-model", default=KANA_WHISPER_REPO)
    p_asr.set_defaults(func=cmd_asr)

    p_score = sub.add_parser("score", help="Score transcripts (ASR or G2P kana) and generate HTML report")
    _add_subset_args(p_score)
    p_score.add_argument("--out-dir", type=Path, required=True)
    p_score.add_argument("--transcripts", type=Path, default=None, help="Override transcripts JSONL path")
    p_score.add_argument("--transcript-field", default="kana", help="JSON field containing kana prediction")
    p_score.add_argument("--skip-wav-verify", action="store_true", help="Skip WAV SHA-256 check (useful for G2P-only)")
    p_score.add_argument("--run-name", default=None, help="Display name in HTML report")
    p_score.set_defaults(func=cmd_score)

    p_cmp = sub.add_parser("compare", help="Compare multiple scored runs side-by-side")
    p_cmp.add_argument("--runs", nargs="*", default=None, help="List of name=path or path entries")
    p_cmp.add_argument("--runs-dir", type=Path, default=None, help="Auto-discover scored subdirs here")
    p_cmp.add_argument("--out-dir", type=Path, default=DEFAULT_RUNS_ROOT / "comparison")
    p_cmp.set_defaults(func=cmd_compare)

    p_all = sub.add_parser("all", help="Run prepare -> synthesize -> (asr) -> score end-to-end")
    _add_subset_args(p_all)
    _add_synth_args(p_all)
    p_all.add_argument("--skip-asr", action="store_true", help="Stop after WAV synthesis (e.g. for Colab GPU ASR)")
    p_all.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p_all.add_argument("--batch-size", type=int, default=8)
    p_all.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    p_all.add_argument("--asr-model", default=KANA_WHISPER_REPO)
    p_all.add_argument("--transcripts", type=Path, default=None)
    p_all.add_argument("--transcript-field", default="kana")
    p_all.add_argument("--skip-wav-verify", action="store_true")
    p_all.add_argument("--run-name", default=None)
    p_all.set_defaults(func=cmd_all)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "all" and args.out_dir is None:
        args.out_dir = DEFAULT_RUNS_ROOT / f"{args.preset}_{args.limit or args.size}"
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
