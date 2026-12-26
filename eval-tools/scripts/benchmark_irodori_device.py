#!/usr/bin/env python3
"""
Automated real-device benchmark orchestrator for Irodori-TTS (ONNX Runtime Android).

Controls `TtsForegroundService` on an ADB-connected Android device (debug build with
`android:exported="true"`), sweeps execution providers (QNN HTP / QNN GPU / CPU MLAS /
CPU XNNPACK), per-submodel hybrid placements, thread counts, ORT options, decoders
(`dacvae`, `fast_24k`, `qnn_fp16_f64`, or custom Colab-converted models), caching,
parallelization, streaming window/overlap, and diffusion steps.

Collects per-chunk WebSocket timestamps (TTFA, RTF, playout continuity / underrun),
server-side 6-submodel stage profiles (`/v1/diagnostics`), thermal & memory telemetry,
acoustic quality & spectral similarity vs reference, and generates an interactive HTML
listening comparison report + JSON dataset.
"""

from __future__ import annotations

import argparse
import asyncio
import html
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
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import websockets


LTTS_MAGIC = 0x5354544C
LTTS_HEADER_BYTES = 24
SERVICE_COMPONENT = "com.wearai.localtts.server/.service.TtsForegroundService"
ACTION_START = "com.wearai.localtts.server.START"
ACTION_STOP = "com.wearai.localtts.server.STOP"


@dataclass(frozen=True)
class TestUtterance:
    id: str
    label: str
    text: str
    style_instruct: Optional[str] = None
    voice_id: str = "default"


UTTERANCES: Dict[str, TestUtterance] = {
    "short": TestUtterance(
        id="ja_01_ack",
        label="短文(16字)",
        text="あ、わかりました。確認しますね。",
    ),
    "medium": TestUtterance(
        id="ja_02_poster",
        label="中文(43字)",
        text="すぐ右手のポスターですね。Gemma 4 のオンデバイス推論パイプラインが図解されています。",
    ),
    "long": TestUtterance(
        id="ja_05_long",
        label="長文(84字)",
        text="今の構成だと、カメラとマイクの処理を端末エーに任せて、音声合成だけを端末ビーに逃がす形になります。なので、展示会みたいに電波が混んでいる場所でも途切れにくいんですよ。",
    ),
    "styled_short": TestUtterance(
        id="ja_01_styled",
        label="スタイル付短文",
        text="あ、わかりました。確認しますね。",
        style_instruct="落ち着いた優しい女性の声、ややゆっくり",
    ),
    "styled_med": TestUtterance(
        id="ja_02_styled",
        label="スタイル付中文",
        text="すぐ右手のポスターですね。Gemma 4 のオンデバイス推論パイプラインが図解されています。",
        style_instruct="落ち着いた優しい女性の声、ややゆっくり",
    ),
    "v5_tagged": TestUtterance(
        id="ja_06_v5_tag",
        label="v5感情タグ付短文",
        text="[laugh] それはすごいですね！本当にありがとうございます。",
        style_instruct="明るく元気な若い女性の声。ハキハキとした親しみやすいトーンで軽快に話す。",
    ),
}


@dataclass
class ConfigSpec:
    config_id: str
    phase: str
    division: str  # "baseline" | "screening" | "A_quality_4step" | "B_speed_tradeoff" | "thermal" | "colab"
    description: str
    launch_params: Dict[str, Any]
    utterance_sequence: List[Tuple[str, str]]  # list of (utt_key, run_tag) e.g. ("short", "cold1")


@dataclass
class RunMeasurement:
    config_id: str
    phase: str
    division: str
    description: str
    utt_key: str
    utt_id: str
    run_tag: str
    text: str
    style_instruct: Optional[str]
    load_ms: float
    ttfa_ms: float
    total_gen_ms: float
    audio_duration_ms: float
    rtf: float
    sample_rate: int
    chunk_count: int
    underrun_count: int
    max_stall_ms: float
    min_buffer_margin_ms: float
    underrun_count_80ms_jb: int
    rms: float
    peak: float
    clipping_ratio: float
    silence_ratio: float
    is_digital_silence: bool
    click_score: float
    log_mel_sim: Optional[float]
    battery_temp_c_before: Optional[float]
    battery_temp_c_after: Optional[float]
    thermal_state: str
    memory_pss_mb: int
    launch_params_tag: str
    runtime_diagnostics: str
    stage_profile: Optional[Dict[str, Any]]
    wav_rel_path: str
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))


def base_launch_params(**overrides: Any) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "engineId": "irodori-tts-onnx",
        "backend": "CPU",
        "cpuThreads": 4,
        "useMmap": True,
        "enableJapaneseNormalization": True,
        "irodoriVariantId": "v4.1-mf",
        "irodoriSteps": 4,
        "preferDistilledDecoder": False,
        "streamingDecodeEnabled": False,
        "irodoriStreamChunkFrames": 25,
        "irodoriStreamOverlapFrames": 6,
        "irodoriCfgScale": 2.0,
        "irodoriUseXnnpack": True,
        "irodoriAllowSpinning": True,
        "irodoriDenormalAsZero": False,
        "irodoriCacheCaption": False,
        "irodoriParallelDurationContext": False,
        "irodoriAsyncSpeakerLock": False,
        "irodoriDecoderOverride": "dacvae",
        "irodoriSubmodelOverrides": {},
        "irodoriModelFileOverrides": {},
    }
    params.update(overrides)
    return params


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


def get_cpu_max_mhz(serial: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    res = run_adb(
        serial,
        ["shell", "cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq /sys/devices/system/cpu/cpufreq/policy6/scaling_max_freq 2>/dev/null"],
        timeout=10,
    )
    if res.returncode != 0:
        return (None, None)
    lines = [l.strip() for l in res.stdout.splitlines() if l.strip().isdigit()]
    if len(lines) >= 2:
        return (int(lines[0]) // 1000, int(lines[1]) // 1000)
    return (None, None)


def pulse_screen_boost(serial: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    run_adb(
        serial,
        ["shell", "input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard; input tap 10 10"],
        timeout=10,
    )
    return get_cpu_max_mhz(serial)


def keep_screen_awake(serial: Optional[str]) -> None:
    run_adb(serial, ["shell", "svc power stayon usb; input keyevent KEYCODE_WAKEUP; wm dismiss-keyguard"], timeout=10)


def restore_screen_stayon(serial: Optional[str]) -> None:
    run_adb(serial, ["shell", "svc power stayon false"], timeout=10)


def stop_server(serial: Optional[str], port: int) -> None:
    run_adb(serial, ["shell", "am force-stop com.wearai.localtts.server"], timeout=15)
    deadline = time.perf_counter() + 6.0
    while time.perf_counter() < deadline:
        if http_get_json(f"http://127.0.0.1:{port}/health", timeout=0.5) is None:
            time.sleep(0.3)
            return
        time.sleep(0.2)


def start_server_and_wait(
    serial: Optional[str],
    port: int,
    launch_params: Dict[str, Any],
    timeout_sec: float = 90.0,
) -> Tuple[float, Dict[str, Any]]:
    keep_screen_awake(serial)
    stop_server(serial, port)
    # Launch MainActivity into foreground cleanly so ZTE AutoLaunch allows FGS start and Oryon Prime clocks stay boosted
    run_adb(serial, ["shell", "am start -W -n com.wearai.localtts.server/.ui.MainActivity >/dev/null 2>&1"], timeout=20)
    time.sleep(0.5)
    params_json = json.dumps(launch_params, ensure_ascii=False, separators=(",", ":"))
    shell_cmd = (
        f"am start-foreground-service -n {SERVICE_COMPONENT} -a {ACTION_START} "
        f"--ei port {port} --es launch_params_json {shlex.quote(params_json)}"
    )
    t0 = time.perf_counter()
    res = run_adb(serial, ["shell", shell_cmd], timeout=20)
    if res.returncode != 0:
        raise RuntimeError(f"adb start-foreground-service failed: {res.stderr or res.stdout}")

    deadline = t0 + timeout_sec
    last_diag: Optional[Dict[str, Any]] = None
    expected_engine = launch_params.get("engineId", "irodori-tts-onnx")
    while time.perf_counter() < deadline:
        diag = http_get_json(f"http://127.0.0.1:{port}/v1/diagnostics", timeout=1.5)
        if diag is not None:
            last_diag = diag
            if diag.get("status") == "ok" and diag.get("activeEngine") == expected_engine:
                load_ms = (time.perf_counter() - t0) * 1000.0
                return load_ms, diag
        time.sleep(0.25)
    raise TimeoutError(f"Server did not become ready within {timeout_sec}s (last={last_diag})")


def decode_ltts_binary_frame(raw: bytes) -> Tuple[int, int, int, int, bytes]:
    if len(raw) < LTTS_HEADER_BYTES:
        raise ValueError(f"LTTS frame too short: {len(raw)}")
    magic, version, flags, utt_hash, seg_index, seq_no, sample_rate = struct.unpack_from("<IHHiiii", raw, 0)
    if magic != LTTS_MAGIC:
        raise ValueError(f"Invalid LTTS magic: 0x{magic:08x}")
    return flags, seg_index, seq_no, sample_rate, raw[LTTS_HEADER_BYTES:]


def compute_playout_continuity(
    chunk_events: List[Tuple[float, float]],
    jitter_buffer_ms: float = 0.0,
) -> Tuple[int, float, float]:
    """
    Given [(rx_ms, audio_ms), ...] sorted by arrival time, simulate real-time playout
    starting at `chunk_events[0].rx_ms + jitter_buffer_ms`.
    Returns (underrun_count, max_stall_ms, min_buffer_margin_ms).
    """
    if not chunk_events:
        return (0, 0.0, 0.0)
    play_cursor = chunk_events[0][0] + jitter_buffer_ms
    buffered_until = play_cursor + chunk_events[0][1]
    underruns = 0
    max_stall = 0.0
    min_margin = float("inf")
    for rx_ms, audio_ms in chunk_events[1:]:
        margin = buffered_until - rx_ms
        if margin < 0.0:
            underruns += 1
            stall = -margin
            if stall > max_stall:
                max_stall = stall
            buffered_until = rx_ms + audio_ms
            min_margin = min(min_margin, margin)
        else:
            min_margin = min(min_margin, margin)
            buffered_until += audio_ms
    if not math.isfinite(min_margin):
        min_margin = chunk_events[0][1]
    return (underruns, max_stall, min_margin)


def pcm16_to_float(pcm_bytes: bytes) -> np.ndarray:
    n = len(pcm_bytes) // 2
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm_bytes[: n * 2], dtype="<i2").astype(np.float32) / 32768.0


def analyze_audio_np(pcm_bytes: bytes, sample_rate: int) -> Dict[str, Any]:
    x = pcm16_to_float(pcm_bytes)
    if x.size == 0 or sample_rate <= 0:
        return {
            "duration_ms": 0.0,
            "rms": 0.0,
            "peak": 0.0,
            "clipping_ratio": 0.0,
            "silence_ratio": 1.0,
            "is_digital_silence": True,
            "click_score": 0.0,
        }
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    clipping_ratio = float(np.mean(np.abs(x) >= 0.995))

    frame_len = max(1, int(sample_rate * 0.02))
    n_frames = x.size // frame_len
    if n_frames > 0:
        framed = x[: n_frames * frame_len].reshape(n_frames, frame_len)
        f_rms = np.sqrt(np.mean(framed * framed, axis=1))
        silence_ratio = float(np.mean(f_rms < 0.005))
    else:
        silence_ratio = 1.0 if rms < 0.005 else 0.0

    # Click / discontinuity indicator: ratio of 99.95th percentile |diff| to median RMS
    diff = np.abs(np.diff(x)) if x.size > 1 else np.zeros(1, dtype=np.float32)
    click_score = float(np.percentile(diff, 99.95) / max(rms, 1e-4))

    return {
        "duration_ms": (x.size / sample_rate) * 1000.0,
        "rms": rms,
        "peak": peak,
        "clipping_ratio": clipping_ratio,
        "silence_ratio": silence_ratio,
        "is_digital_silence": rms < 1e-3,
        "click_score": click_score,
    }


def _resample_to_16k(x: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000 or x.size == 0:
        return x
    out_len = max(1, int(round(x.size * 16000.0 / sr)))
    idx = np.linspace(0, x.size - 1, out_len, dtype=np.float64)
    return np.interp(idx, np.arange(x.size, dtype=np.float64), x).astype(np.float32)


def compute_log_mel_vector(pcm_bytes: bytes, sr: int, n_fft: int = 512, hop: int = 160, n_bands: int = 40) -> np.ndarray:
    x = _resample_to_16k(pcm16_to_float(pcm_bytes), sr)
    if x.size < n_fft:
        return np.zeros((1, n_bands), dtype=np.float32)
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (x.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + np.arange(n_frames)[:, None] * hop
    frames = x[idx] * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2  # [T, F]
    # Triangular mel-like log-spaced filterbank over 80..7600 Hz
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / 16000.0)
    mel_lo = 2595.0 * math.log10(1.0 + 80.0 / 700.0)
    mel_hi = 2595.0 * math.log10(1.0 + 7600.0 / 700.0)
    mels = np.linspace(mel_lo, mel_hi, n_bands + 2)
    hz = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    fb = np.zeros((n_bands, freqs.size), dtype=np.float32)
    for b in range(n_bands):
        l, c, r = hz[b], hz[b + 1], hz[b + 2]
        up = (freqs - l) / max(c - l, 1e-6)
        dn = (r - freqs) / max(r - c, 1e-6)
        fb[b] = np.maximum(0.0, np.minimum(up, dn))
    mel_spec = np.log(np.maximum(spec @ fb.T, 1e-8))
    return mel_spec.astype(np.float32)


def log_mel_similarity(ref_mel: np.ndarray, cand_mel: np.ndarray) -> float:
    """Cosine similarity of length-normalized log-mel spectrograms (0..1, 1.0 = identical)."""
    if ref_mel.shape[0] < 2 or cand_mel.shape[0] < 2:
        return 0.0
    # Align time axis to min length (up to 5% stretch) via linear interpolation so minor trim diffs don't dominate
    target_t = min(ref_mel.shape[0], cand_mel.shape[0])
    def _resize(m: np.ndarray, t: int) -> np.ndarray:
        if m.shape[0] == t:
            return m
        src_x = np.linspace(0, m.shape[0] - 1, t)
        out = np.empty((t, m.shape[1]), dtype=np.float32)
        ar = np.arange(m.shape[0], dtype=np.float64)
        for c in range(m.shape[1]):
            out[:, c] = np.interp(src_x, ar, m[:, c])
        return out
    a = _resize(ref_mel, target_t).reshape(-1)
    b = _resize(cand_mel, target_t).reshape(-1)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.dot(a, b) / denom)


def write_wav(path: Path, pcm_bytes: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


async def synthesize_over_ws(
    port: int,
    utt: TestUtterance,
    utt_id: str,
    seg_index: int = 0,
    timeout_sec: float = 120.0,
) -> Tuple[bytes, int, float, float, List[Tuple[float, float]]]:
    url = f"ws://127.0.0.1:{port}/v1/tts/stream"
    async with websockets.connect(url, max_size=16 * 1024 * 1024, ping_interval=None) as ws:
        # Consume hello
        hello_raw = await asyncio.wait_for(ws.recv(), timeout=10.0)
        hello = json.loads(hello_raw) if isinstance(hello_raw, str) else {}
        sample_rate = int(hello.get("sampleRate", 48000))

        req: Dict[str, Any] = {
            "type": "synthesize",
            "uttId": utt_id,
            "segIndex": seg_index,
            "text": utt.text,
            "language": "ja",
            "voiceId": utt.voice_id,
        }
        if utt.style_instruct:
            req["styleInstruct"] = utt.style_instruct

        t0 = time.perf_counter()
        await ws.send(json.dumps(req, ensure_ascii=False))

        pcm_buf = bytearray()
        chunk_events: List[Tuple[float, float]] = []
        ttfa_ms: Optional[float] = None

        while True:
            msg = await asyncio.wait_for(ws.recv(), timeout=timeout_sec)
            now_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(msg, bytes):
                flags, _, _, sr, payload = decode_ltts_binary_frame(msg)
                if sr > 0:
                    sample_rate = sr
                if payload:
                    if ttfa_ms is None:
                        ttfa_ms = now_ms
                    pcm_buf.extend(payload)
                    chunk_audio_ms = (len(payload) / 2.0) * 1000.0 / max(sample_rate, 1)
                    chunk_events.append((now_ms, chunk_audio_ms))
            else:
                obj = json.loads(msg)
                mtype = obj.get("type")
                if mtype == "segment_start":
                    sr = int(obj.get("sampleRate", sample_rate))
                    if sr > 0:
                        sample_rate = sr
                elif mtype == "segment_end":
                    total_gen_ms = now_ms
                    return bytes(pcm_buf), sample_rate, (ttfa_ms if ttfa_ms is not None else total_gen_ms), total_gen_ms, chunk_events
                elif mtype == "error":
                    raise RuntimeError(f"Server error ({obj.get('code')}): {obj.get('message')}")
                elif mtype == "cancelled":
                    raise RuntimeError("Server cancelled utterance unexpectedly")


def cooldown_if_hot(serial: Optional[str], max_temp_c: float = 39.5, max_wait_s: int = 90) -> Optional[float]:
    temp = get_battery_temp_c(serial)
    if temp is None or temp < max_temp_c:
        return temp
    print(f"  [THERMAL] Battery temp {temp:.1f}C >= {max_temp_c:.1f}C; cooling down...", flush=True)
    waited = 0
    while waited < max_wait_s:
        time.sleep(10)
        waited += 10
        temp = get_battery_temp_c(serial)
        print(f"    ... {waited}s elapsed, temp={temp}C", flush=True)
        if temp is not None and temp < (max_temp_c - 1.0):
            break
    return temp


def run_config(
    spec: ConfigSpec,
    serial: Optional[str],
    port: int,
    out_dir: Path,
    ref_mels: Dict[str, np.ndarray],
    save_ref_if_missing: bool = False,
    keep_boost_per_utt: bool = False,
) -> List[RunMeasurement]:
    results: List[RunMeasurement] = []
    temp_before = cooldown_if_hot(serial)
    print(f"\n=== [{spec.phase}] {spec.config_id}: {spec.description} (temp={temp_before}C) ===", flush=True)

    try:
        load_ms, init_diag = start_server_and_wait(serial, port, spec.launch_params)
    except Exception as exc:
        print(f"  [ERROR] Server startup failed: {exc}", flush=True)
        for utt_key, run_tag in spec.utterance_sequence:
            utt = UTTERANCES[utt_key]
            results.append(
                RunMeasurement(
                    config_id=spec.config_id,
                    phase=spec.phase,
                    division=spec.division,
                    description=spec.description,
                    utt_key=utt_key,
                    utt_id=utt.id,
                    run_tag=run_tag,
                    text=utt.text,
                    style_instruct=utt.style_instruct,
                    load_ms=0.0,
                    ttfa_ms=0.0,
                    total_gen_ms=0.0,
                    audio_duration_ms=0.0,
                    rtf=float("inf"),
                    sample_rate=0,
                    chunk_count=0,
                    underrun_count=0,
                    max_stall_ms=0.0,
                    min_buffer_margin_ms=0.0,
                    underrun_count_80ms_jb=0,
                    rms=0.0,
                    peak=0.0,
                    clipping_ratio=0.0,
                    silence_ratio=1.0,
                    is_digital_silence=True,
                    click_score=0.0,
                    log_mel_sim=None,
                    battery_temp_c_before=temp_before,
                    battery_temp_c_after=get_battery_temp_c(serial),
                    thermal_state="ERROR",
                    memory_pss_mb=0,
                    launch_params_tag="",
                    runtime_diagnostics="",
                    stage_profile=None,
                    wav_rel_path="",
                    error=f"Startup failed: {exc}",
                )
            )
        return results

    init_line = (init_diag.get("runtimeDiagnostics") or "").splitlines()[0] if init_diag.get("runtimeDiagnostics") else ""
    print(f"  Loaded in {load_ms:.0f}ms | {init_line}", flush=True)

    for idx, (utt_key, run_tag) in enumerate(spec.utterance_sequence):
        utt = UTTERANCES[utt_key]
        clock_str = ""
        if keep_boost_per_utt:
            p0, p6 = pulse_screen_boost(serial)
            clock_str = f" clk={p0}/{p6}MHz"
        t_b = get_battery_temp_c(serial)
        utt_req_id = f"{spec.config_id}_{utt_key}_{run_tag}_{idx}"
        rel_wav = Path("audio") / spec.config_id / f"{idx:02d}_{utt_key}_{run_tag}.wav"
        abs_wav = out_dir / rel_wav
        try:
            pcm, sr, ttfa_ms, total_gen_ms, chunk_events = asyncio.run(
                synthesize_over_ws(port=port, utt=utt, utt_id=utt_req_id, seg_index=0)
            )
            diag = http_get_json(f"http://127.0.0.1:{port}/v1/diagnostics", timeout=2.0) or {}
            t_a = get_battery_temp_c(serial)

            write_wav(abs_wav, pcm, sr)
            ac = analyze_audio_np(pcm, sr)
            dur_ms = ac["duration_ms"]
            rtf = (total_gen_ms / dur_ms) if dur_ms > 0 else float("inf")
            u0, stall0, margin0 = compute_playout_continuity(chunk_events, jitter_buffer_ms=0.0)
            u80, _, _ = compute_playout_continuity(chunk_events, jitter_buffer_ms=80.0)

            mel = compute_log_mel_vector(pcm, sr)
            if save_ref_if_missing and utt_key not in ref_mels and not ac["is_digital_silence"]:
                ref_mels[utt_key] = mel
            sim = log_mel_similarity(ref_mels[utt_key], mel) if utt_key in ref_mels else None

            sp = diag.get("irodoriStageProfile")
            sp_str = ""
            if isinstance(sp, dict):
                sp_str = (
                    f"text={sp.get('textMs')}ms cap={sp.get('capMs')}ms({'hit' if sp.get('capCached') else 'run'}) "
                    f"dur={sp.get('durMs')}ms ctx={sp.get('ctxMs')}ms dit={sp.get('ditTotalMs')}ms "
                    f"dec={sp.get('decTotalMs')}ms(1st={sp.get('decFirstWindowMs')}ms,w={sp.get('decWindows')}) "
                    f"spk={sp.get('spkLockMs')}ms"
                )
            sim_str = f"{sim:.3f}" if sim is not None else "ref"
            print(
                f"  [{utt_key}/{run_tag}] TTFA={ttfa_ms:.0f}ms total={total_gen_ms:.0f}ms "
                f"audio={dur_ms:.0f}ms RTF={rtf:.3f} u0={u0} sim={sim_str} {sr}Hz{clock_str} | {sp_str}",
                flush=True,
            )

            results.append(
                RunMeasurement(
                    config_id=spec.config_id,
                    phase=spec.phase,
                    division=spec.division,
                    description=spec.description,
                    utt_key=utt_key,
                    utt_id=utt.id,
                    run_tag=run_tag,
                    text=utt.text,
                    style_instruct=utt.style_instruct,
                    load_ms=load_ms,
                    ttfa_ms=ttfa_ms,
                    total_gen_ms=total_gen_ms,
                    audio_duration_ms=dur_ms,
                    rtf=rtf,
                    sample_rate=sr,
                    chunk_count=len(chunk_events),
                    underrun_count=u0,
                    max_stall_ms=stall0,
                    min_buffer_margin_ms=margin0,
                    underrun_count_80ms_jb=u80,
                    rms=ac["rms"],
                    peak=ac["peak"],
                    clipping_ratio=ac["clipping_ratio"],
                    silence_ratio=ac["silence_ratio"],
                    is_digital_silence=ac["is_digital_silence"],
                    click_score=ac["click_score"],
                    log_mel_sim=sim,
                    battery_temp_c_before=t_b,
                    battery_temp_c_after=t_a,
                    thermal_state=str(diag.get("thermalState", "UNKNOWN")),
                    memory_pss_mb=int(diag.get("memoryPssMb", 0)),
                    launch_params_tag=str(diag.get("launchParamsTag", "")),
                    runtime_diagnostics=str(diag.get("runtimeDiagnostics", "")),
                    stage_profile=sp if isinstance(sp, dict) else None,
                    wav_rel_path=rel_wav.as_posix(),
                )
            )
        except Exception as exc:
            t_a = get_battery_temp_c(serial)
            print(f"  [{utt_key}/{run_tag}] ERROR: {exc}", flush=True)
            results.append(
                RunMeasurement(
                    config_id=spec.config_id,
                    phase=spec.phase,
                    division=spec.division,
                    description=spec.description,
                    utt_key=utt_key,
                    utt_id=utt.id,
                    run_tag=run_tag,
                    text=utt.text,
                    style_instruct=utt.style_instruct,
                    load_ms=load_ms,
                    ttfa_ms=0.0,
                    total_gen_ms=0.0,
                    audio_duration_ms=0.0,
                    rtf=float("inf"),
                    sample_rate=0,
                    chunk_count=0,
                    underrun_count=0,
                    max_stall_ms=0.0,
                    min_buffer_margin_ms=0.0,
                    underrun_count_80ms_jb=0,
                    rms=0.0,
                    peak=0.0,
                    clipping_ratio=0.0,
                    silence_ratio=1.0,
                    is_digital_silence=True,
                    click_score=0.0,
                    log_mel_sim=None,
                    battery_temp_c_before=t_b,
                    battery_temp_c_after=t_a,
                    thermal_state="ERROR",
                    memory_pss_mb=0,
                    launch_params_tag="",
                    runtime_diagnostics="",
                    stage_profile=None,
                    wav_rel_path="",
                    error=str(exc),
                )
            )

    return results


def build_phase1_configs() -> List[ConfigSpec]:
    seq = [
        ("short", "cold1"),
        ("short", "warm2"),
        ("medium", "warm3"),
        ("long", "warm4"),
        ("styled_short", "styled1"),
        ("styled_med", "styled2"),
    ]
    return [
        ConfigSpec(
            config_id="p1_baseline_qnn_htp_4t_batch",
            phase="phase1",
            division="baseline",
            description="現行デフォルト: QNN_HTP / 4T / XNNPACK / dacvae 48k / Batch / 4-step",
            launch_params=base_launch_params(backend="QNN_HTP", cpuThreads=4, irodoriDecoderOverride="dacvae"),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="p1_baseline_cpu_xnn_4t_batch",
            phase="phase1",
            division="baseline",
            description="CPU基準: CPU_XNNPACK / 4T / dacvae 48k / Batch / 4-step",
            launch_params=base_launch_params(backend="CPU", cpuThreads=4, irodoriUseXnnpack=True, irodoriDecoderOverride="dacvae"),
            utterance_sequence=seq,
        ),
    ]


def build_phase2_screening_configs() -> List[ConfigSpec]:
    # Fast 3-utterance probe (cold1 short + warm2 medium + warm3 styled_short) to isolate each factor cleanly
    probe = [("short", "cold1"), ("medium", "warm2"), ("styled_short", "styled1"), ("styled_short", "styled2")]
    probe_short_med = [("short", "cold1"), ("medium", "warm2")]

    configs: List[ConfigSpec] = [
        # 1. Decoders (with CPU_XNN 4T baseline)
        ConfigSpec(
            config_id="p2_dec_fast24k_cpu4t",
            phase="phase2",
            division="screening",
            description="デコーダ: fast_decoder_24k.onnx (43.7MB, 24kHz) / CPU_XNN 4T",
            launch_params=base_launch_params(backend="CPU", cpuThreads=4, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_dec_qnn_fp16_f64_htp",
            phase="phase2",
            division="screening",
            description="デコーダ: dacvae_decode_qnn_fp16_f64.onnx (48kHz FP16固定64F) on QNN_HTP",
            launch_params=base_launch_params(
                backend="CPU",
                cpuThreads=4,
                irodoriDecoderOverride="qnn_fp16_f64",
                irodoriSubmodelOverrides={"dec": "qnn_htp"},
            ),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_dec_qnn_fp16_f64_gpu",
            phase="phase2",
            division="screening",
            description="デコーダ: dacvae_decode_qnn_fp16_f64.onnx (48kHz FP16固定64F) on QNN_GPU FP16",
            launch_params=base_launch_params(
                backend="CPU",
                cpuThreads=4,
                irodoriDecoderOverride="qnn_fp16_f64",
                irodoriSubmodelOverrides={"dec": "qnn_gpu_fp16"},
            ),
            utterance_sequence=probe_short_med,
        ),
        # 2. CPU MLAS vs XNNPACK & Thread Sweep (on fast_24k AND dacvae to see submodel scaling!)
        ConfigSpec(
            config_id="p2_cpu_mlas_4t_dacvae",
            phase="phase2",
            division="screening",
            description="CPU MLAS (XNNPACK OFF) / 4T / dacvae 48k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=4, irodoriUseXnnpack=False, irodoriDecoderOverride="dacvae"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_mlas_2t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU MLAS (XNNPACK OFF) / 2T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=2, irodoriUseXnnpack=False, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_mlas_3t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU MLAS (XNNPACK OFF) / 3T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=3, irodoriUseXnnpack=False, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_mlas_4t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU MLAS (XNNPACK OFF) / 4T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=4, irodoriUseXnnpack=False, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_mlas_6t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU MLAS (XNNPACK OFF) / 6T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=6, irodoriUseXnnpack=False, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_mlas_8t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU MLAS (XNNPACK OFF) / 8T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=8, irodoriUseXnnpack=False, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_xnn_2t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU XNNPACK / 2T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=2, irodoriUseXnnpack=True, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_xnn_3t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU XNNPACK / 3T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=3, irodoriUseXnnpack=True, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_xnn_6t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU XNNPACK / 6T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=6, irodoriUseXnnpack=True, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_cpu_xnn_8t_fast24k",
            phase="phase2",
            division="screening",
            description="CPU XNNPACK / 8T / fast_24k",
            launch_params=base_launch_params(backend="CPU", cpuThreads=8, irodoriUseXnnpack=True, irodoriDecoderOverride="fast_24k"),
            utterance_sequence=probe_short_med,
        ),
        # 3. QNN GPU FP16 / FP32 & QNN HTP Submodel Offload Screening
        ConfigSpec(
            config_id="p2_qnn_gpu_fp16_dit_dec48k",
            phase="phase2",
            division="screening",
            description="QNN GPU FP16 on DiT + dacvae 48k (CPU MLAS 4T on others)",
            launch_params=base_launch_params(
                backend="CPU",
                cpuThreads=4,
                irodoriUseXnnpack=False,
                irodoriDecoderOverride="dacvae",
                irodoriSubmodelOverrides={"dit": "qnn_gpu_fp16", "dec": "qnn_gpu_fp16"},
            ),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_qnn_gpu_fp16_all_fp32_submodels",
            phase="phase2",
            division="screening",
            description="QNN GPU FP16 on FP32 submodels (dur, ctx, spk, fast_24k) + MLAS on INT8 (text, dit)",
            launch_params=base_launch_params(
                backend="CPU",
                cpuThreads=4,
                irodoriUseXnnpack=False,
                irodoriDecoderOverride="fast_24k",
                irodoriSubmodelOverrides={"dur": "qnn_gpu_fp16", "ctx": "qnn_gpu_fp16", "spk": "qnn_gpu_fp16", "dec": "qnn_gpu_fp16"},
            ),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_qnn_htp_all_fp32_submodels",
            phase="phase2",
            division="screening",
            description="QNN HTP on FP32 submodels (dur, ctx, spk, fast_24k) + MLAS on INT8 (text, dit)",
            launch_params=base_launch_params(
                backend="CPU",
                cpuThreads=4,
                irodoriUseXnnpack=False,
                irodoriDecoderOverride="fast_24k",
                irodoriSubmodelOverrides={"dur": "qnn_htp", "ctx": "qnn_htp", "spk": "qnn_htp", "dec": "qnn_htp"},
            ),
            utterance_sequence=probe_short_med,
        ),
        # 4. ORT Runtime & Structural Optimizations
        ConfigSpec(
            config_id="p2_opt_nospin_daz_mlas4t",
            phase="phase2",
            division="screening",
            description="ORT最適化: allow_spinning=false + denormal_as_zero=true (MLAS 4T / fast_24k)",
            launch_params=base_launch_params(
                backend="CPU",
                cpuThreads=4,
                irodoriUseXnnpack=False,
                irodoriAllowSpinning=False,
                irodoriDenormalAsZero=True,
                irodoriDecoderOverride="fast_24k",
            ),
            utterance_sequence=probe_short_med,
        ),
        ConfigSpec(
            config_id="p2_opt_capcache_par_asyncspk",
            phase="phase2",
            division="screening",
            description="構造最適化: CaptionCache + Parallel(dur+ctx) + AsyncSpeakerLock (MLAS 4T / fast_24k)",
            launch_params=base_launch_params(
                backend="CPU",
                cpuThreads=4,
                irodoriUseXnnpack=False,
                irodoriCacheCaption=True,
                irodoriParallelDurationContext=True,
                irodoriAsyncSpeakerLock=True,
                irodoriDecoderOverride="fast_24k",
            ),
            utterance_sequence=probe,
        ),
        ConfigSpec(
            config_id="p2_opt_capcache_seq_asyncspk",
            phase="phase2",
            division="screening",
            description="構造最適化: CaptionCache + Sequential(dur,ctx) + AsyncSpeakerLock (MLAS 4T / fast_24k)",
            launch_params=base_launch_params(
                backend="CPU",
                cpuThreads=4,
                irodoriUseXnnpack=False,
                irodoriCacheCaption=True,
                irodoriParallelDurationContext=False,
                irodoriAsyncSpeakerLock=True,
                irodoriDecoderOverride="fast_24k",
            ),
            utterance_sequence=probe,
        ),
    ]
    return configs


def pick_best_screening_overrides(phase2_records: List[RunMeasurement]) -> Dict[str, Any]:
    """
    Inspect Phase 2 stage profiles to derive the empirically fastest per-submodel EP & thread count
    and best structural flags for Phase 3 composite benchmarks.
    """
    # Default safe baseline
    best_use_xnnpack = False
    best_threads = 4
    best_allow_spinning = True
    best_daz = False
    best_parallel = False

    # Compare warm2 medium runs across thread/xnnpack configs
    warm_by_cfg: Dict[str, RunMeasurement] = {}
    for r in phase2_records:
        if r.error is None and not r.is_digital_silence and r.utt_key == "medium" and r.run_tag == "warm2":
            warm_by_cfg[r.config_id] = r

    # 1. Pick best (ep, threads) for each submodel independently from stage profiles!
    submodel_best: Dict[str, Tuple[float, str]] = {}  # role -> (best_ms, ep_spec)
    role_key_map = {
        "text": "textMs",
        "dur": "durMs",
        "ctx": "ctxMs",
        "dit": "ditTotalMs",
        "dec_fast24k": "decTotalMs",
        "dec_dacvae": "decTotalMs",
    }

    def provider_to_spec(prov: str, default_threads: int) -> Optional[str]:
        if not prov or prov == "none" or "FB" in prov:
            return None
        if prov.startswith("CPU_MLAS("):
            t = prov.split("(")[1].rstrip("T)")
            return f"cpu_mlas:{t}"
        if prov.startswith("CPU_XNN("):
            t = prov.split("(")[1].rstrip("T)")
            return f"cpu_xnnpack:{t}"
        if prov.startswith("QNN_GPU(fp16"):
            return f"qnn_gpu_fp16:{default_threads}"
        if prov.startswith("QNN_GPU(fp32"):
            return f"qnn_gpu_fp32:{default_threads}"
        if prov.startswith("QNN_HTP("):
            return f"qnn_htp:{default_threads}"
        return None

    for cfg_id, rec in warm_by_cfg.items():
        sp = rec.stage_profile or {}
        provs = sp.get("submodelProviders") or {}
        dec_label = sp.get("decoderLabel", "")
        for role in ("text", "dur", "ctx", "dit"):
            ms = sp.get(role_key_map[role])
            spec = provider_to_spec(str(provs.get(role, "")), best_threads)
            if isinstance(ms, (int, float)) and ms > 0 and spec is not None:
                if role not in submodel_best or ms < submodel_best[role][0]:
                    submodel_best[role] = (float(ms), spec)
        # Decoder per type
        dec_ms = sp.get("decTotalMs")
        dec_spec = provider_to_spec(str(provs.get("dec", "")), best_threads)
        if isinstance(dec_ms, (int, float)) and dec_ms > 0 and dec_spec is not None:
            bucket = "dec_fast24k" if "fast" in dec_label else ("dec_qnn_fp16" if "qnn" in dec_label else "dec_dacvae")
            if bucket not in submodel_best or dec_ms < submodel_best[bucket][0]:
                submodel_best[bucket] = (float(dec_ms), dec_spec)

    # Check overall fastest fast_24k single-setting config
    fast_candidates = [
        (r.total_gen_ms, cid)
        for cid, r in warm_by_cfg.items()
        if "fast24k" in cid and (r.config_id.startswith("p2_cpu_") or r.config_id == "p2_dec_fast24k_cpu4t")
    ]
    if fast_candidates:
        fast_candidates.sort()
        winner_cid = fast_candidates[0][1]
        best_use_xnnpack = "xnn" in winner_cid or "dec_fast24k_cpu4t" in winner_cid
        for t in (2, 3, 4, 6, 8):
            if f"_{t}t_" in winner_cid or winner_cid.endswith(f"{t}t"):
                best_threads = t
                break

    # Check spinning/daz
    if "p2_opt_nospin_daz_mlas4t" in warm_by_cfg and "p2_cpu_mlas_4t_fast24k" in warm_by_cfg:
        if warm_by_cfg["p2_opt_nospin_daz_mlas4t"].total_gen_ms < warm_by_cfg["p2_cpu_mlas_4t_fast24k"].total_gen_ms * 0.98:
            best_allow_spinning = False
            best_daz = True

    # Check parallel dur+ctx
    if "p2_opt_capcache_par_asyncspk" in warm_by_cfg and "p2_opt_capcache_seq_asyncspk" in warm_by_cfg:
        if warm_by_cfg["p2_opt_capcache_par_asyncspk"].total_gen_ms < warm_by_cfg["p2_opt_capcache_seq_asyncspk"].total_gen_ms:
            best_parallel = True

    hybrid_fast24k: Dict[str, str] = {}
    hybrid_dacvae: Dict[str, str] = {}
    for role in ("text", "dur", "ctx", "dit"):
        if role in submodel_best:
            hybrid_fast24k[role] = submodel_best[role][1]
            hybrid_dacvae[role] = submodel_best[role][1]
    if "dec_fast24k" in submodel_best:
        hybrid_fast24k["dec"] = submodel_best["dec_fast24k"][1]
    if "dec_dacvae" in submodel_best:
        hybrid_dacvae["dec"] = submodel_best["dec_dacvae"][1]

    print("\n[Phase 2 Summary] Empirically fastest per-submodel EPs:", submodel_best, flush=True)
    return {
        "use_xnnpack": best_use_xnnpack,
        "threads": best_threads,
        "allow_spinning": best_allow_spinning,
        "daz": best_daz,
        "parallel": best_parallel,
        "hybrid_fast24k": hybrid_fast24k,
        "hybrid_dacvae": hybrid_dacvae,
        "submodel_best": submodel_best,
    }


def build_phase3_configs(picked: Dict[str, Any]) -> List[ConfigSpec]:
    full_seq = [
        ("short", "cold1"),
        ("short", "warm2"),
        ("medium", "warm3"),
        ("long", "warm4"),
        ("styled_short", "styled1"),
        ("styled_med", "styled2"),
    ]
    med_long_seq = [
        ("short", "cold1"),
        ("short", "warm2"),
        ("medium", "warm3"),
        ("long", "warm4"),
    ]

    common_opt = dict(
        backend="CPU",
        cpuThreads=picked["threads"],
        irodoriUseXnnpack=picked["use_xnnpack"],
        irodoriAllowSpinning=picked["allow_spinning"],
        irodoriDenormalAsZero=picked["daz"],
        irodoriCacheCaption=True,
        irodoriParallelDurationContext=picked["parallel"],
        irodoriAsyncSpeakerLock=True,
    )

    configs: List[ConfigSpec] = [
        # === Division A: 品質維持部門 (4-step 固定) ===
        # A1: Hybrid Fast 24kHz Batch
        ConfigSpec(
            config_id="p3_A_hybrid_fast24k_4step_batch",
            phase="phase3",
            division="A_quality_4step",
            description=f"[部門A] 最強ハイブリッド + fast_24k (24kHz) / 4-step / Batch ({picked['hybrid_fast24k']})",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=4,
                irodoriDecoderOverride="fast_24k",
                streamingDecodeEnabled=False,
                irodoriSubmodelOverrides=picked["hybrid_fast24k"],
            ),
            utterance_sequence=full_seq,
        ),
        # A2: Hybrid Fast 24kHz Streaming win=15 overlap=4
        ConfigSpec(
            config_id="p3_A_hybrid_fast24k_4step_win15o4",
            phase="phase3",
            division="A_quality_4step",
            description="[部門A] 最強ハイブリッド + fast_24k / 4-step / 逐次 win=15 ov=4",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=4,
                irodoriDecoderOverride="fast_24k",
                streamingDecodeEnabled=True,
                irodoriStreamChunkFrames=15,
                irodoriStreamOverlapFrames=4,
                irodoriSubmodelOverrides=picked["hybrid_fast24k"],
            ),
            utterance_sequence=med_long_seq,
        ),
        # A3: Hybrid DACVAE 48kHz Batch
        ConfigSpec(
            config_id="p3_A_hybrid_dacvae48k_4step_batch",
            phase="phase3",
            division="A_quality_4step",
            description=f"[部門A] 最強ハイブリッド + dacvae (48kHz) / 4-step / Batch ({picked['hybrid_dacvae']})",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=4,
                irodoriDecoderOverride="dacvae",
                streamingDecodeEnabled=False,
                irodoriSubmodelOverrides=picked["hybrid_dacvae"],
            ),
            utterance_sequence=full_seq,
        ),
        # A4..A7: Hybrid DACVAE 48kHz Streaming Window Sweep (big TTFA win for 48kHz!)
        ConfigSpec(
            config_id="p3_A_hybrid_dacvae48k_4step_win10o4",
            phase="phase3",
            division="A_quality_4step",
            description="[部門A] 最強ハイブリッド + dacvae 48k / 4-step / 逐次 win=10 (0.4s) ov=4",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=4,
                irodoriDecoderOverride="dacvae",
                streamingDecodeEnabled=True,
                irodoriStreamChunkFrames=10,
                irodoriStreamOverlapFrames=4,
                irodoriSubmodelOverrides=picked["hybrid_dacvae"],
            ),
            utterance_sequence=med_long_seq,
        ),
        ConfigSpec(
            config_id="p3_A_hybrid_dacvae48k_4step_win15o6",
            phase="phase3",
            division="A_quality_4step",
            description="[部門A] 最強ハイブリッド + dacvae 48k / 4-step / 逐次 win=15 (0.6s) ov=6",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=4,
                irodoriDecoderOverride="dacvae",
                streamingDecodeEnabled=True,
                irodoriStreamChunkFrames=15,
                irodoriStreamOverlapFrames=6,
                irodoriSubmodelOverrides=picked["hybrid_dacvae"],
            ),
            utterance_sequence=med_long_seq,
        ),
        ConfigSpec(
            config_id="p3_A_hybrid_dacvae48k_4step_win25o6",
            phase="phase3",
            division="A_quality_4step",
            description="[部門A] 最強ハイブリッド + dacvae 48k / 4-step / 逐次 win=25 (1.0s) ov=6",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=4,
                irodoriDecoderOverride="dacvae",
                streamingDecodeEnabled=True,
                irodoriStreamChunkFrames=25,
                irodoriStreamOverlapFrames=6,
                irodoriSubmodelOverrides=picked["hybrid_dacvae"],
            ),
            utterance_sequence=med_long_seq,
        ),
        # === Division B: 高速化部門 (ステップ数・オーバーラップ最適化) ===
        ConfigSpec(
            config_id="p3_B_fast24k_3step_batch",
            phase="phase3",
            division="B_speed_tradeoff",
            description="[部門B] 最強ハイブリッド + fast_24k / 3-step / Batch",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=3,
                irodoriDecoderOverride="fast_24k",
                streamingDecodeEnabled=False,
                irodoriSubmodelOverrides=picked["hybrid_fast24k"],
            ),
            utterance_sequence=full_seq,
        ),
        ConfigSpec(
            config_id="p3_B_fast24k_2step_batch",
            phase="phase3",
            division="B_speed_tradeoff",
            description="[部門B] 最強ハイブリッド + fast_24k / 2-step / Batch",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=2,
                irodoriDecoderOverride="fast_24k",
                streamingDecodeEnabled=False,
                irodoriSubmodelOverrides=picked["hybrid_fast24k"],
            ),
            utterance_sequence=full_seq,
        ),
        ConfigSpec(
            config_id="p3_B_fast24k_1step_batch",
            phase="phase3",
            division="B_speed_tradeoff",
            description="[部門B] 最強ハイブリッド + fast_24k / 1-step / Batch",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=1,
                irodoriDecoderOverride="fast_24k",
                streamingDecodeEnabled=False,
                irodoriSubmodelOverrides=picked["hybrid_fast24k"],
            ),
            utterance_sequence=med_long_seq,
        ),
        ConfigSpec(
            config_id="p3_B_dacvae48k_2step_win15o2",
            phase="phase3",
            division="B_speed_tradeoff",
            description="[部門B] 最強ハイブリッド + dacvae 48k / 2-step / 逐次 win=15 ov=2",
            launch_params=base_launch_params(
                **common_opt,
                irodoriSteps=2,
                irodoriDecoderOverride="dacvae",
                streamingDecodeEnabled=True,
                irodoriStreamChunkFrames=15,
                irodoriStreamOverlapFrames=2,
                irodoriSubmodelOverrides=picked["hybrid_dacvae"],
            ),
            utterance_sequence=med_long_seq,
        ),
    ]
    return configs


def build_phase4_thermal_configs(
    best_a_spec: ConfigSpec,
    best_b_spec: ConfigSpec,
) -> List[ConfigSpec]:
    thermal_seq = [
        ("short", "t01"),
        ("medium", "t02"),
        ("long", "t03"),
        ("short", "t04"),
        ("medium", "t05"),
        ("long", "t06"),
        ("short", "t07"),
        ("medium", "t08"),
        ("long", "t09"),
        ("medium", "t10"),
    ]
    return [
        ConfigSpec(
            config_id="p4_thermal_divA_winner",
            phase="phase4",
            division="thermal",
            description=f"[Phase4 連続10発話] 部門A最速: {best_a_spec.config_id}",
            launch_params=dict(best_a_spec.launch_params),
            utterance_sequence=thermal_seq,
        ),
        ConfigSpec(
            config_id="p4_thermal_divB_winner",
            phase="phase4",
            division="thermal",
            description=f"[Phase4 連続10発話] 部門B最速: {best_b_spec.config_id}",
            launch_params=dict(best_b_spec.launch_params),
            utterance_sequence=thermal_seq,
        ),
    ]


def save_results_and_report(records: List[RunMeasurement], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    render_html_report(records, out_dir / "report.html")


def render_html_report(records: List[RunMeasurement], out_path: Path) -> None:
    by_cfg: Dict[str, List[RunMeasurement]] = {}
    for r in records:
        by_cfg.setdefault(r.config_id, []).append(r)

    def summarize(recs: List[RunMeasurement]) -> Dict[str, Any]:
        valid = [r for r in recs if r.error is None and not r.is_digital_silence]
        warm = [r for r in valid if r.run_tag != "cold1"] or valid
        avg_ttfa = sum(r.ttfa_ms for r in warm) / len(warm) if warm else float("inf")
        avg_total = sum(r.total_gen_ms for r in warm) / len(warm) if warm else float("inf")
        avg_rtf = sum(r.rtf for r in warm if math.isfinite(r.rtf)) / len(warm) if warm else float("inf")
        max_rtf = max((r.rtf for r in warm if math.isfinite(r.rtf)), default=float("inf"))
        underruns = sum(r.underrun_count for r in valid)
        sims = [r.log_mel_sim for r in valid if r.log_mel_sim is not None]
        avg_sim = sum(sims) / len(sims) if sims else None
        # Avg stage profile over warm runs
        sps = [r.stage_profile for r in warm if isinstance(r.stage_profile, dict)]
        stage_avgs: Dict[str, float] = {}
        for k in ("textMs", "capMs", "durMs", "ctxMs", "ditTotalMs", "decFirstWindowMs", "decTotalMs", "spkLockMs"):
            vals = [float(sp.get(k, 0)) for sp in sps]
            stage_avgs[k] = sum(vals) / len(vals) if vals else 0.0
        return {
            "count": len(recs),
            "ok": len(valid),
            "load_ms": recs[0].load_ms if recs else 0.0,
            "avg_ttfa": avg_ttfa,
            "avg_total": avg_total,
            "avg_rtf": avg_rtf,
            "max_rtf": max_rtf,
            "underruns": underruns,
            "avg_sim": avg_sim,
            "stages": stage_avgs,
            "sample_rate": valid[0].sample_rate if valid else 0,
            "division": recs[0].division if recs else "",
            "phase": recs[0].phase if recs else "",
            "description": recs[0].description if recs else "",
            "pss_mb": max((r.memory_pss_mb for r in valid), default=0),
            "max_temp": max((r.battery_temp_c_after for r in valid if r.battery_temp_c_after is not None), default=None),
        }

    summaries = [(cid, summarize(recs)) for cid, recs in by_cfg.items()]

    def build_summary_table(items: List[Tuple[str, Dict[str, Any]]]) -> str:
        rows = []
        for cid, s in sorted(items, key=lambda kv: (kv[1]["max_rtf"] >= 1.0, kv[1]["avg_ttfa"])):
            st = s["stages"]
            total_st = max(1.0, st["textMs"] + st["capMs"] + st["durMs"] + st["ctxMs"] + st["ditTotalMs"] + st["decTotalMs"])
            def pct(v: float) -> float:
                return (v / total_st) * 100.0
            bar = (
                f'<div class="bar">'
                f'<span style="width:{pct(st["textMs"]):.1f}%;background:#38bdf8" title="text {st["textMs"]:.0f}ms"></span>'
                f'<span style="width:{pct(st["capMs"]):.1f}%;background:#818cf8" title="cap {st["capMs"]:.0f}ms"></span>'
                f'<span style="width:{pct(st["durMs"]):.1f}%;background:#a78bfa" title="dur {st["durMs"]:.0f}ms"></span>'
                f'<span style="width:{pct(st["ctxMs"]):.1f}%;background:#f59e0b" title="ctx {st["ctxMs"]:.0f}ms"></span>'
                f'<span style="width:{pct(st["ditTotalMs"]):.1f}%;background:#ef4444" title="dit {st["ditTotalMs"]:.0f}ms"></span>'
                f'<span style="width:{pct(st["decTotalMs"]):.1f}%;background:#10b981" title="dec {st["decTotalMs"]:.0f}ms"></span>'
                f'</div>'
                f'<div class="bar-lbl">txt:{st["textMs"]:.0f} ctx:{st["ctxMs"]:.0f} dit:{st["ditTotalMs"]:.0f} dec:{st["decTotalMs"]:.0f}ms</div>'
            )
            rtf_badge = "ok" if s["avg_rtf"] < 1.0 else "warn"
            sim_txt = f'{s["avg_sim"]:.3f}' if s["avg_sim"] is not None else "—"
            temp_txt = f'{s["max_temp"]:.1f}℃' if s["max_temp"] is not None else "—"
            rows.append(
                f"<tr>"
                f"<td><code>{html.escape(cid)}</code><br><small>{html.escape(s['description'])}</small></td>"
                f"<td><b>{s['avg_ttfa']:.0f} ms</b></td>"
                f"<td>{s['avg_total']:.0f} ms</td>"
                f'<td class="{rtf_badge}"><b>{s["avg_rtf"]:.3f}</b> (max {s["max_rtf"]:.3f})</td>'
                f"<td>{s['underruns']}</td>"
                f"<td>{sim_txt}</td>"
                f"<td>{bar}</td>"
                f"<td>{s['sample_rate']}Hz / {s['pss_mb']}MB / {temp_txt}</td>"
                f"</tr>"
            )
        return "\n".join(rows)

    div_a = [(c, s) for c, s in summaries if s["division"] in ("A_quality_4step", "baseline")]
    div_b = [(c, s) for c, s in summaries if s["division"] in ("B_speed_tradeoff", "baseline")]
    screening = [(c, s) for c, s in summaries if s["division"] in ("screening", "colab", "thermal")]

    detail_rows = []
    for r in records:
        audio_cell = (
            f'<audio controls preload="none" src="{html.escape(r.wav_rel_path)}"></audio>'
            if r.wav_rel_path and r.error is None
            else html.escape(r.error or "ERR")
        )
        sp = r.stage_profile or {}
        stage_txt = (
            f"txt={sp.get('textMs','-')} cap={sp.get('capMs','-')} dur={sp.get('durMs','-')} "
            f"ctx={sp.get('ctxMs','-')} dit={sp.get('ditTotalMs','-')} "
            f"dec={sp.get('decTotalMs','-')}({sp.get('decFirstWindowMs','-')}) spk={sp.get('spkLockMs','-')}"
            if sp
            else "—"
        )
        sim_txt = f"{r.log_mel_sim:.3f}" if r.log_mel_sim is not None else "ref"
        detail_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(r.config_id)}</code></td>"
            f"<td>{html.escape(r.utt_key)}/{html.escape(r.run_tag)}</td>"
            f"<td><b>{r.ttfa_ms:.0f}</b></td>"
            f"<td>{r.total_gen_ms:.0f}</td>"
            f"<td>{r.audio_duration_ms:.0f}</td>"
            f"<td>{r.rtf:.3f}</td>"
            f"<td>{r.underrun_count}</td>"
            f"<td>{sim_txt} / rms={r.rms:.3f}</td>"
            f"<td><small>{html.escape(stage_txt)}</small></td>"
            f"<td>{audio_cell}</td>"
            f"</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>Irodori-TTS 実機最速構成ベンチマークレポート (SM8750 / A502ZT)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0b1120; color: #e2e8f0; }}
  h1, h2 {{ color: #f8fafc; }}
  small {{ color: #94a3b8; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0 28px; font-size: 13px; }}
  th, td {{ border: 1px solid #24324a; padding: 8px 10px; text-align: left; vertical-align: middle; }}
  th {{ background: #162138; position: sticky; top: 0; }}
  tr:nth-child(even) {{ background: #10192c; }}
  .ok {{ color: #34d399; }}
  .warn {{ color: #fb7185; }}
  .bar {{ display: flex; height: 12px; width: 180px; background: #1e293b; border-radius: 4px; overflow: hidden; }}
  .bar-lbl {{ font-size: 11px; color: #94a3b8; margin-top: 2px; font-family: monospace; }}
  .legend span {{ display: inline-block; width: 10px; height: 10px; margin-right: 4px; border-radius: 2px; }}
  audio {{ height: 30px; width: 210px; }}
</style>
</head>
<body>
  <h1>Irodori-TTS 実機最速構成ベンチマークレポート (SM8750 / A502ZT)</h1>
  <p>生成時刻: {datetime.now().isoformat(timespec="seconds")} / 計測件数: {len(records)} ラン ({len(by_cfg)} 構成)</p>
  <p class="legend">
    ステージ内訳凡例:
    <span style="background:#38bdf8"></span>text
    <span style="background:#818cf8;margin-left:8px"></span>cap
    <span style="background:#a78bfa;margin-left:8px"></span>dur
    <span style="background:#f59e0b;margin-left:8px"></span>ctx
    <span style="background:#ef4444;margin-left:8px"></span>dit
    <span style="background:#10b981;margin-left:8px"></span>dec
  </p>

  <h2>部門 A: 品質維持部門（4-step 固定）ランキング（TTFA 最優先・RTF &lt; 1.0）</h2>
  <table>
    <thead><tr><th>構成</th><th>平均 TTFA</th><th>平均総時間</th><th>平均 RTF (最大)</th><th>途切れ</th><th>類似度</th><th>ステージ内訳 (ms)</th><th>SR / RAM / 温度</th></tr></thead>
    <tbody>{build_summary_table(div_a)}</tbody>
  </table>

  <h2>部門 B: 高速化部門（ステップ・オーバーラップ最適化）ランキング</h2>
  <table>
    <thead><tr><th>構成</th><th>平均 TTFA</th><th>平均総時間</th><th>平均 RTF (最大)</th><th>途切れ</th><th>類似度</th><th>ステージ内訳 (ms)</th><th>SR / RAM / 温度</th></tr></thead>
    <tbody>{build_summary_table(div_b)}</tbody>
  </table>

  <h2>スクリーニング / サーマル耐性 / Colab 変換モデル比較</h2>
  <table>
    <thead><tr><th>構成</th><th>平均 TTFA</th><th>平均総時間</th><th>平均 RTF (最大)</th><th>途切れ</th><th>類似度</th><th>ステージ内訳 (ms)</th><th>SR / RAM / 温度</th></tr></thead>
    <tbody>{build_summary_table(screening)}</tbody>
  </table>

  <h2>全発話 聴き比べマトリクス（WAV試聴）</h2>
  <table>
    <thead><tr><th>構成</th><th>発話/種別</th><th>TTFA(ms)</th><th>総時間(ms)</th><th>音声長(ms)</th><th>RTF</th><th>途切れ</th><th>類似度/RMS</th><th>ステージ(ms)</th><th>試聴</th></tr></thead>
    <tbody>{"".join(detail_rows)}</tbody>
  </table>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")


def build_fullclock_configs() -> List[ConfigSpec]:
    seq = [
        ("short", "cold1"),
        ("short", "warm2"),
        ("medium", "warm3"),
        ("long", "warm4"),
        ("styled_short", "styled1"),
        ("styled_med", "styled2"),
    ]
    short_med_long = [
        ("short", "cold1"),
        ("short", "warm2"),
        ("medium", "warm3"),
        ("long", "warm4"),
    ]
    opt_flags = dict(
        backend="CPU",
        irodoriAllowSpinning=True,
        irodoriDenormalAsZero=False,
        irodoriCacheCaption=True,
        irodoriParallelDurationContext=False,
        irodoriAsyncSpeakerLock=True,
    )
    hybrid8 = {"text": "cpu_mlas:8", "dur": "cpu_xnnpack:4", "ctx": "cpu_xnnpack:6", "dit": "cpu_mlas:8", "dec": "cpu_xnnpack:8", "spk": "cpu_mlas:8"}
    hybrid6 = {"text": "cpu_mlas:6", "dur": "cpu_xnnpack:4", "ctx": "cpu_xnnpack:6", "dit": "cpu_mlas:6", "dec": "cpu_xnnpack:6", "spk": "cpu_mlas:6"}
    hybrid4 = {"text": "cpu_mlas:4", "dur": "cpu_xnnpack:4", "ctx": "cpu_xnnpack:4", "dit": "cpu_mlas:4", "dec": "cpu_xnnpack:4", "spk": "cpu_mlas:4"}
    return [
        ConfigSpec(
            config_id="fc_baseline_dacvae48k_4t",
            phase="fullclock",
            division="baseline",
            description="[フルクロック] 現行デフォルト: dacvae 48k / CPU_XNN 4T / 4-step / Batch",
            launch_params=base_launch_params(backend="CPU", cpuThreads=4, irodoriUseXnnpack=True, irodoriDecoderOverride="dacvae"),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="fc_A_fast24k_4t_hybrid_batch",
            phase="fullclock",
            division="A_quality_4step",
            description="[フルクロック・部門A] fast_24k / ハイブリッド 4T / 4-step / Batch",
            launch_params=base_launch_params(**opt_flags, cpuThreads=4, irodoriUseXnnpack=False, irodoriSteps=4, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=False, irodoriSubmodelOverrides=hybrid4),
            utterance_sequence=short_med_long,
        ),
        ConfigSpec(
            config_id="fc_A_fast24k_6t_hybrid_batch",
            phase="fullclock",
            division="A_quality_4step",
            description="[フルクロック・部門A] fast_24k / ハイブリッド 6T / 4-step / Batch",
            launch_params=base_launch_params(**opt_flags, cpuThreads=6, irodoriUseXnnpack=False, irodoriSteps=4, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=False, irodoriSubmodelOverrides=hybrid6),
            utterance_sequence=short_med_long,
        ),
        ConfigSpec(
            config_id="fc_A_fast24k_8t_hybrid_batch",
            phase="fullclock",
            division="A_quality_4step",
            description="[フルクロック・部門A] fast_24k / ハイブリッド 8T / 4-step / Batch",
            launch_params=base_launch_params(**opt_flags, cpuThreads=8, irodoriUseXnnpack=False, irodoriSteps=4, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=False, irodoriSubmodelOverrides=hybrid8),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="fc_A_fast24k_6t_hybrid_win15o4",
            phase="fullclock",
            division="A_quality_4step",
            description="[フルクロック・部門A] fast_24k / ハイブリッド 6T / 4-step / 逐次 win=15 ov=4",
            launch_params=base_launch_params(**opt_flags, cpuThreads=6, irodoriUseXnnpack=False, irodoriSteps=4, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=True, irodoriStreamChunkFrames=15, irodoriStreamOverlapFrames=4, irodoriSubmodelOverrides=hybrid6),
            utterance_sequence=short_med_long,
        ),
        ConfigSpec(
            config_id="fc_A_fast24k_8t_hybrid_win15o4",
            phase="fullclock",
            division="A_quality_4step",
            description="[フルクロック・部門A] fast_24k / ハイブリッド 8T / 4-step / 逐次 win=15 ov=4",
            launch_params=base_launch_params(**opt_flags, cpuThreads=8, irodoriUseXnnpack=False, irodoriSteps=4, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=True, irodoriStreamChunkFrames=15, irodoriStreamOverlapFrames=4, irodoriSubmodelOverrides=hybrid8),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="fc_A_fast24k_8t_xnn_win15o4",
            phase="fullclock",
            division="A_quality_4step",
            description="[フルクロック・部門A] fast_24k / 全XNNPACK 8T / 4-step / 逐次 win=15 ov=4",
            launch_params=base_launch_params(**opt_flags, cpuThreads=8, irodoriUseXnnpack=True, irodoriSteps=4, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=True, irodoriStreamChunkFrames=15, irodoriStreamOverlapFrames=4),
            utterance_sequence=short_med_long,
        ),
        ConfigSpec(
            config_id="fc_B_fast24k_8t_hybrid_3step_win15o4",
            phase="fullclock",
            division="B_speed_tradeoff",
            description="[フルクロック・部門B] fast_24k / ハイブリッド 8T / 3-step / 逐次 win=15 ov=4",
            launch_params=base_launch_params(**opt_flags, cpuThreads=8, irodoriUseXnnpack=False, irodoriSteps=3, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=True, irodoriStreamChunkFrames=15, irodoriStreamOverlapFrames=4, irodoriSubmodelOverrides=hybrid8),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="fc_B_fast24k_8t_hybrid_2step_win15o4",
            phase="fullclock",
            division="B_speed_tradeoff",
            description="[フルクロック・部門B] fast_24k / ハイブリッド 8T / 2-step / 逐次 win=15 ov=4",
            launch_params=base_launch_params(**opt_flags, cpuThreads=8, irodoriUseXnnpack=False, irodoriSteps=2, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=True, irodoriStreamChunkFrames=15, irodoriStreamOverlapFrames=4, irodoriSubmodelOverrides=hybrid8),
            utterance_sequence=seq,
        ),
    ]


def build_nextgen_configs() -> List[ConfigSpec]:
    """
    Head-to-head full-clock comparison between:
      - Current fastest ORT ONNX v4.1-MF (Div A 4-step & Div B 2-step + fast_decoder_24k.onnx)
      - New C++ NDK `irodori-cpu-native` (v5-Small-PDD-2step Q8_0 GGUF + fast-24k.gguf / 48kHz)
        across precision modes (`int8`, `int8,attention=bf16`) and thread counts (4T / 6T / 8T).
    """
    seq = [
        ("short", "cold1"),
        ("short", "warm1"),
        ("medium", "warm1"),
        ("long", "warm1"),
        ("styled_short", "warm1"),
        ("styled_med", "warm1"),
        ("v5_tagged", "warm1"),
    ]
    seq_compact = [
        ("short", "cold1"),
        ("short", "warm1"),
        ("medium", "warm1"),
        ("long", "warm1"),
        ("styled_med", "warm1"),
    ]
    onnx_opt = dict(irodoriCacheCaption=True, irodoriAsyncSpeakerLock=True)
    hybrid8 = {"text": "cpu_mlas:8", "dit": "cpu_mlas:8", "spk": "cpu_mlas:8", "dur": "cpu_xnnpack:4", "ctx": "cpu_xnnpack:6", "dec": "cpu_xnnpack:8"}

    def cpp_params(threads: int, precision: str = "int8", fast24k: bool = True, low_mem: bool = False) -> Dict[str, Any]:
        return {
            "engineId": "irodori-cpu-native",
            "backend": "CPU",
            "cpuThreads": threads,
            "preferDistilledDecoder": fast24k,
            "irodoriCpuPrecision": precision,
            "irodoriCpuLowMemory": low_mem,
        }

    return [
        ConfigSpec(
            config_id="ng_onnx_v41_A1_4st_8t_fast24k",
            phase="nextgen",
            division="A_quality_4step",
            description="[基準 ONNX 部門A1] v4.1-MF 4-step / fast_24k / 8T Hybrid / 逐次15F",
            launch_params=base_launch_params(**onnx_opt, cpuThreads=8, irodoriUseXnnpack=True, irodoriSteps=4, preferDistilledDecoder=True, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=True, irodoriStreamChunkFrames=15, irodoriStreamOverlapFrames=4, irodoriSubmodelOverrides=hybrid8),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="ng_onnx_v41_B1_2st_8t_fast24k",
            phase="nextgen",
            division="B_speed_tradeoff",
            description="[基準 ONNX 部門B1] v4.1-MF 2-step / fast_24k / 8T Hybrid / 逐次15F",
            launch_params=base_launch_params(**onnx_opt, cpuThreads=8, irodoriUseXnnpack=True, irodoriSteps=2, preferDistilledDecoder=True, irodoriDecoderOverride="fast_24k", streamingDecodeEnabled=True, irodoriStreamChunkFrames=15, irodoriStreamOverlapFrames=4, irodoriSubmodelOverrides=hybrid8),
            utterance_sequence=seq_compact,
        ),
        ConfigSpec(
            config_id="ng_cpp_v5_pdd2_int8_8t_fast24k",
            phase="nextgen",
            division="A_quality_4step",
            description="[新 C++ NDK] irodori-cpu v5-PDD-2step (Q8_0) / fast-24k / int8 / 8T",
            launch_params=cpp_params(threads=8, precision="int8", fast24k=True),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="ng_cpp_v5_pdd2_int8_bf16attn_8t_fast24k",
            phase="nextgen",
            division="A_quality_4step",
            description="[新 C++ NDK] irodori-cpu v5-PDD-2step (Q8_0) / fast-24k / int8+bf16attn / 8T",
            launch_params=cpp_params(threads=8, precision="int8,attention=bf16", fast24k=True),
            utterance_sequence=seq_compact,
        ),
        ConfigSpec(
            config_id="ng_cpp_v5_pdd2_int8_6t_fast24k",
            phase="nextgen",
            division="A_quality_4step",
            description="[新 C++ NDK] irodori-cpu v5-PDD-2step (Q8_0) / fast-24k / int8 / 6T (省電力)",
            launch_params=cpp_params(threads=6, precision="int8", fast24k=True),
            utterance_sequence=seq_compact,
        ),
        ConfigSpec(
            config_id="ng_cpp_v5_pdd2_int8_4t_fast24k",
            phase="nextgen",
            division="A_quality_4step",
            description="[新 C++ NDK] irodori-cpu v5-PDD-2step (Q8_0) / fast-24k / int8 / 4T",
            launch_params=cpp_params(threads=4, precision="int8", fast24k=True),
            utterance_sequence=seq_compact,
        ),
        ConfigSpec(
            config_id="ng_cpp_v5_pdd2_int8_8t_codec48k",
            phase="nextgen",
            division="A_quality_4step",
            description="[新 C++ NDK] irodori-cpu v5-PDD-2step (Q8_0) / 内蔵48kHz逐次 / int8 / 8T",
            launch_params=cpp_params(threads=8, precision="int8", fast24k=False),
            utterance_sequence=seq_compact,
        ),
    ]


def build_cpp_opt_configs() -> List[ConfigSpec]:
    """
    A502ZT head-to-head comparison for irodori-cpu optimizations #1 & #2:
      - #1: Resident caption/style cache (styled_short -> styled_med -> styled_med2 hit!)
      - #2: TextEncoder precision (`f32` baseline vs `bf16` vs `int8`) + QKV/FFN apply_group fusion
    Reference acoustic baseline = `opt_cpp_int8_text_f32_8t` so `sim` measures exact Log-Mel parity!
    """
    seq = [
        ("short", "cold1"),
        ("short", "warm1"),
        ("medium", "warm1"),
        ("long", "warm1"),
        ("styled_short", "warm1"),   # caption miss (first time)
        ("styled_med", "warm1"),     # caption HIT! (same style_instruct!)
        ("styled_short", "warm2"),   # caption HIT!
        ("v5_tagged", "warm1"),
    ]

    def cpp(threads: int, precision: str, fast24k: bool = True) -> Dict[str, Any]:
        return {
            "engineId": "irodori-cpu-native",
            "backend": "CPU",
            "cpuThreads": threads,
            "preferDistilledDecoder": fast24k,
            "irodoriCpuPrecision": precision,
            "irodoriCpuLowMemory": False,
        }

    return [
        ConfigSpec(
            config_id="opt_cpp_int8_text_f32_8t",
            phase="cpp_opt",
            division="A_quality_4step",
            description="[#1 キャッシュ+融合のみ] int8 (Text FP32) / fast-24k / 8T",
            launch_params=cpp(8, "int8"),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="opt_cpp_int8_text_bf16_8t",
            phase="cpp_opt",
            division="A_quality_4step",
            description="[#1+#2a Text BF16] int8,text=bf16 / fast-24k / 8T",
            launch_params=cpp(8, "int8,text=bf16"),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="opt_cpp_int8_text_int8_8t",
            phase="cpp_opt",
            division="A_quality_4step",
            description="[#1+#2b Text INT8] int8,text=int8 / fast-24k / 8T",
            launch_params=cpp(8, "int8,text=int8"),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="opt_cpp_int8_attn_bf16_text_bf16_8t",
            phase="cpp_opt",
            division="A_quality_4step",
            description="[#1+#2c Attn+Text BF16] int8,attention=bf16,text=bf16 / fast-24k / 8T",
            launch_params=cpp(8, "int8,attention=bf16,text=bf16"),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="opt_cpp_int8_text_int8_6t",
            phase="cpp_opt",
            division="A_quality_4step",
            description="[#1+#2b 省電力6T] int8,text=int8 / fast-24k / 6T",
            launch_params=cpp(6, "int8,text=int8"),
            utterance_sequence=seq,
        ),
        ConfigSpec(
            config_id="opt_cpp_int8_text_int8_8t_48k",
            phase="cpp_opt",
            division="A_quality_4step",
            description="[#1+#2b 高音質48kHz] int8,text=int8 / 内蔵48kHz / 8T",
            launch_params=cpp(8, "int8,text=int8", fast24k=False),
            utterance_sequence=seq,
        ),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Automated real-device Irodori-TTS benchmark orchestrator")
    parser.add_argument("--device", default=None, help="ADB serial (optional if single device)")
    parser.add_argument("--port", type=int, default=8765, help="Local/remote TTS server port")
    parser.add_argument("--phase", choices=["1", "2", "3", "4", "fullclock", "nextgen", "cpp_opt", "all"], default="all")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None, help="Existing results.json to append/resume")
    args = parser.parse_args()

    # Setup adb port forward
    fwd = run_adb(args.device, ["forward", f"tcp:{args.port}", f"tcp:{args.port}"])
    if fwd.returncode != 0:
        print(f"[FATAL] adb forward failed: {fwd.stderr or fwd.stdout}", file=sys.stderr)
        return 1

    out_dir = args.out_dir or Path("eval-tools/output") / f"irodori_bench_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Benchmark output directory: {out_dir.resolve()}", flush=True)

    records: List[RunMeasurement] = []
    ref_mels: Dict[str, np.ndarray] = {}

    if args.resume and args.resume.is_file():
        raw = json.loads(args.resume.read_text(encoding="utf-8"))
        for item in raw:
            records.append(RunMeasurement(**item))
            if item.get("config_id") == "p1_baseline_cpu_xnn_4t_batch" and item.get("wav_rel_path"):
                wav_p = args.resume.parent / item["wav_rel_path"]
                if wav_p.is_file() and item["utt_key"] not in ref_mels:
                    with wave.open(str(wav_p), "rb") as wf:
                        ref_mels[item["utt_key"]] = compute_log_mel_vector(wf.readframes(wf.getnframes()), wf.getframerate())

    done_cfg_ids = {r.config_id for r in records}
    keep_screen_awake(args.device)

    try:
        # C++ irodori-cpu #1+#2 optimization benchmark mode
        if args.phase == "cpp_opt":
            for spec in build_cpp_opt_configs():
                if spec.config_id in done_cfg_ids:
                    continue
                save_ref = spec.config_id == "opt_cpp_int8_text_f32_8t"
                recs = run_config(
                    spec, args.device, args.port, out_dir, ref_mels,
                    save_ref_if_missing=save_ref,
                    keep_boost_per_utt=True,
                )
                records.extend(recs)
                save_results_and_report(records, out_dir)

        # Next-gen head-to-head mode (C++ irodori-cpu v5-PDD-2step vs ORT ONNX v4.1-MF)
        if args.phase == "nextgen":
            for spec in build_nextgen_configs():
                if spec.config_id in done_cfg_ids:
                    continue
                save_ref = spec.config_id == "ng_onnx_v41_A1_4st_8t_fast24k"
                recs = run_config(
                    spec, args.device, args.port, out_dir, ref_mels,
                    save_ref_if_missing=save_ref,
                    keep_boost_per_utt=True,
                )
                records.extend(recs)
                save_results_and_report(records, out_dir)

        # Full-clock head-to-head mode
        if args.phase == "fullclock":
            for spec in build_fullclock_configs():
                if spec.config_id in done_cfg_ids:
                    continue
                save_ref = spec.config_id == "fc_baseline_dacvae48k_4t"
                recs = run_config(
                    spec, args.device, args.port, out_dir, ref_mels,
                    save_ref_if_missing=save_ref,
                    keep_boost_per_utt=True,
                )
                records.extend(recs)
                save_results_and_report(records, out_dir)

        # Phase 1
        if args.phase in ("1", "all"):
            for spec in build_phase1_configs():
                if spec.config_id in done_cfg_ids:
                    continue
                save_ref = spec.config_id == "p1_baseline_cpu_xnn_4t_batch"
                recs = run_config(spec, args.device, args.port, out_dir, ref_mels, save_ref_if_missing=save_ref)
                records.extend(recs)
                save_results_and_report(records, out_dir)

        # Phase 2
        if args.phase in ("2", "all"):
            for spec in build_phase2_screening_configs():
                if spec.config_id in done_cfg_ids:
                    continue
                recs = run_config(spec, args.device, args.port, out_dir, ref_mels)
                records.extend(recs)
                save_results_and_report(records, out_dir)

        # Phase 3
        phase3_specs: List[ConfigSpec] = []
        if args.phase in ("3", "4", "all"):
            p2_recs = [r for r in records if r.phase in ("phase1", "phase2")]
            picked = pick_best_screening_overrides(p2_recs)
            phase3_specs = build_phase3_configs(picked)
            if args.phase in ("3", "all"):
                for spec in phase3_specs:
                    if spec.config_id in done_cfg_ids:
                        continue
                    recs = run_config(spec, args.device, args.port, out_dir, ref_mels)
                    records.extend(recs)
                    save_results_and_report(records, out_dir)

        # Phase 4: Thermal endurance on top Div A and Div B winners
        if args.phase in ("4", "all") and phase3_specs:
            def pick_winner(div: str) -> Optional[ConfigSpec]:
                cands = [s for s in phase3_specs if s.division == div]
                best_score = (True, float("inf"))
                best_spec = None
                for s in cands:
                    valid = [r for r in records if r.config_id == s.config_id and r.error is None and not r.is_digital_silence and r.run_tag != "cold1"]
                    if not valid:
                        continue
                    avg_ttfa = sum(r.ttfa_ms for r in valid) / len(valid)
                    max_rtf = max(r.rtf for r in valid)
                    score = (max_rtf >= 1.0, avg_ttfa)
                    if score < best_score:
                        best_score = score
                        best_spec = s
                return best_spec

            win_a = pick_winner("A_quality_4step")
            win_b = pick_winner("B_speed_tradeoff")
            if win_a and win_b:
                for spec in build_phase4_thermal_configs(win_a, win_b):
                    if spec.config_id in done_cfg_ids:
                        continue
                    recs = run_config(spec, args.device, args.port, out_dir, ref_mels)
                    records.extend(recs)
                    save_results_and_report(records, out_dir)
    finally:
        stop_server(args.device, args.port)
        restore_screen_stayon(args.device)
        save_results_and_report(records, out_dir)
    print(f"\n[DONE] Report generated at: {(out_dir / 'report.html').resolve()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
