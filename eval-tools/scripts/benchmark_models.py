#!/usr/bin/env python3
"""
Phase 1 multi-model TTS benchmark and listening-comparison report generator.

Evaluates Qwen3-TTS (0.6B/1.7B), Irodori-TTS (v5-Small-MF / v5-Small / v4.1-Small-MF
and exported ONNX INT8 models), or a mock synthetic adapter against
golden_utterances.jsonl and computes:
  - TTFA (Time To First Audio, ms)
  - Total generation time (ms) and RTF (Real-Time Factor)
  - Waveform RMS, peak amplitude, silence ratio, and digital-silence / EOS-failure flags
  - Standalone HTML report with embedded <audio> links for subjective listening tests
"""

from __future__ import annotations

import argparse
import html
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from jp_text_normalizer import normalize_for_irodori


DIGITAL_SILENCE_RMS_THRESHOLD = 1e-3  # Detects MNN Issue #5062 style digital silence


@dataclass(frozen=True)
class Utterance:
    id: str
    lang: str
    category: str
    style: str
    text: str


@dataclass(frozen=True)
class AudioMetrics:
    sample_rate: int
    duration_ms: float
    rms: float
    peak: float
    silence_ratio: float
    is_digital_silence: bool


@dataclass(frozen=True)
class BenchmarkRecord:
    engine: str
    utterance_id: str
    lang: str
    category: str
    text: str
    ttfa_ms: float
    total_gen_ms: float
    audio_duration_ms: float
    rtf: float
    rms: float
    peak: float
    silence_ratio: float
    is_digital_silence: bool
    wav_rel_path: str
    normalized_text: Optional[str] = None
    error: Optional[str] = None


def load_corpus(path: Path) -> List[Utterance]:
    utterances: List[Utterance] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line:
            continue
        obj = json.loads(line)
        for key in ("id", "lang", "category", "style", "text"):
            if key not in obj:
                raise ValueError(f"{path}:{line_no} missing required field '{key}'")
        utterances.append(
            Utterance(
                id=str(obj["id"]),
                lang=str(obj["lang"]),
                category=str(obj["category"]),
                style=str(obj["style"]),
                text=str(obj["text"]),
            )
        )
    return utterances


def analyze_pcm16(pcm_bytes: bytes, sample_rate: int, frame_ms: int = 20, silence_rms: float = 0.005) -> AudioMetrics:
    """Compute acoustic quality & EOS-silence diagnostics on 16-bit mono signed LE PCM."""
    if len(pcm_bytes) % 2 != 0:
        pcm_bytes = pcm_bytes[:-1]
    sample_count = len(pcm_bytes) // 2
    if sample_count == 0 or sample_rate <= 0:
        return AudioMetrics(
            sample_rate=sample_rate,
            duration_ms=0.0,
            rms=0.0,
            peak=0.0,
            silence_ratio=1.0,
            is_digital_silence=True,
        )

    samples = struct.unpack(f"<{sample_count}h", pcm_bytes)
    norm = [s / 32768.0 for s in samples]
    sum_sq = sum(x * x for x in norm)
    rms = math.sqrt(sum_sq / sample_count)
    peak = max(abs(x) for x in norm)

    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    total_frames = 0
    silent_frames = 0
    for idx in range(0, sample_count, frame_len):
        chunk = norm[idx : idx + frame_len]
        if not chunk:
            continue
        total_frames += 1
        f_rms = math.sqrt(sum(x * x for x in chunk) / len(chunk))
        if f_rms < silence_rms:
            silent_frames += 1

    silence_ratio = (silent_frames / total_frames) if total_frames > 0 else 1.0
    duration_ms = (sample_count / sample_rate) * 1000.0
    return AudioMetrics(
        sample_rate=sample_rate,
        duration_ms=duration_ms,
        rms=rms,
        peak=peak,
        silence_ratio=silence_ratio,
        is_digital_silence=(rms < DIGITAL_SILENCE_RMS_THRESHOLD),
    )


def analyze_wav(path: Path) -> AudioMetrics:
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
            raise ValueError(f"Expected 16-bit mono WAV, got {wf.getsampwidth()*8}-bit {wf.getnchannels()}ch: {path}")
        sr = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
    return analyze_pcm16(pcm, sample_rate=sr)


def write_pcm16_wav(path: Path, pcm_bytes: bytes, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def compute_rtf(total_gen_ms: float, audio_duration_ms: float) -> float:
    if audio_duration_ms <= 0.0:
        return float("inf")
    return total_gen_ms / audio_duration_ms


class BaseTtsAdapter:
    name: str = "base"
    sample_rate: int = 24000

    def synthesize(self, utt: Utterance, ref_audio: Optional[Path]) -> Tuple[bytes, float, float]:
        """Returns (pcm16_bytes, ttfa_ms, total_gen_ms)."""
        raise NotImplementedError


class MockSineAdapter(BaseTtsAdapter):
    """Offline synthetic adapter for verifying benchmark metrics and HTML reports."""

    def __init__(self, name: str = "mock_24k", sample_rate: int = 24000) -> None:
        self.name = name
        self.sample_rate = sample_rate

    def synthesize(self, utt: Utterance, ref_audio: Optional[Path]) -> Tuple[bytes, float, float]:
        t0 = time.perf_counter()
        duration_sec = max(0.6, min(6.0, len(utt.text) * 0.08))
        n_samples = int(self.sample_rate * duration_sec)
        freq = 155.0 if utt.lang == "ja" else 185.0
        pcm = bytearray(n_samples * 2)
        for i in range(n_samples):
            env = 0.25 * math.sin(2.0 * math.pi * freq * i / self.sample_rate)
            struct.pack_into("<h", pcm, i * 2, int(env * 32767.0))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ttfa_ms = min(elapsed_ms, 120.0)
        return bytes(pcm), ttfa_ms, elapsed_ms


class Qwen3TtsPythonAdapter(BaseTtsAdapter):
    """Adapter for official Qwen3-TTS Python package (`pip install qwen-tts`)."""

    def __init__(self, model_id: str, name: str, device: str = "cuda:0") -> None:
        self.name = name
        self.model_id = model_id
        self.device = device
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from qwen_tts import Qwen3TTSModel

        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self._model = Qwen3TTSModel.from_pretrained(self.model_id, device_map=self.device, dtype=dtype)

    def synthesize(self, utt: Utterance, ref_audio: Optional[Path]) -> Tuple[bytes, float, float]:
        self._ensure_loaded()
        if ref_audio is None:
            raise ValueError("Qwen3-TTS Base voice cloning requires --ref-audio")
        t0 = time.perf_counter()
        wavs, sr = self._model.generate_voice_clone(
            text=utt.text,
            language="Japanese" if utt.lang == "ja" else "English",
            ref_audio=str(ref_audio),
            x_vector_only_mode=True,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        self.sample_rate = int(sr)
        samples = wavs[0].tolist() if hasattr(wavs[0], "tolist") else list(wavs[0])
        pcm = bytearray()
        for x in samples:
            clamped = max(-1.0, min(1.0, float(x)))
            pcm.extend(struct.pack("<h", int(round(clamped * 32767.0))))
        return bytes(pcm), total_ms, total_ms


def style_to_irodori_tag(style: str) -> str:
    """Convert corpus style metadata into an Irodori-TTS v5 inline delivery tag."""
    cleaned = style.strip()
    if not cleaned:
        return ""
    if cleaned.startswith("[") and cleaned.endswith("]"):
        return cleaned
    return f"[{cleaned}]"


class IrodoriTtsPythonAdapter(BaseTtsAdapter):
    """
    Adapter for Aratako/Irodori-TTS checkpoints (v5-Small-MF, v5-Small, v4.1-Small-MF).

    Invokes the official `infer.py` CLI inside a local checkout of Aratako/Irodori-TTS
    (or uses an injected runner callable for offline testing) and reads back the
    48 kHz mono 16-bit PCM WAV output.
    """

    def __init__(
        self,
        checkpoint: str = "Aratako/Irodori-TTS-v5-Small-MF",
        name: str = "irodori_v5_mf",
        num_steps: int = 4,
        irodori_repo: Optional[Path] = None,
        normalize_ja: bool = True,
        use_style_tags: bool = True,
        python_executable: str = sys.executable,
    ) -> None:
        self.checkpoint = checkpoint
        self.name = name
        self.num_steps = num_steps
        self.irodori_repo = irodori_repo
        self.normalize_ja = normalize_ja
        self.use_style_tags = use_style_tags
        self.python_executable = python_executable
        self.sample_rate = 48000

    def prepare_text(self, utt: Utterance) -> str:
        body = normalize_for_irodori(utt.text) if self.normalize_ja else utt.text
        if self.use_style_tags and utt.style and "v5" in self.checkpoint.lower():
            tag = style_to_irodori_tag(utt.style)
            return f"{tag}{body}" if tag else body
        return body

    def build_command(self, prepared_text: str, out_wav: Path, ref_audio: Optional[Path]) -> List[str]:
        infer_script = (
            str(self.irodori_repo / "infer.py")
            if self.irodori_repo is not None
            else "infer.py"
        )
        cmd = [
            self.python_executable,
            infer_script,
            "--hf-checkpoint",
            self.checkpoint,
            "--text",
            prepared_text,
            "--num-steps",
            str(self.num_steps),
            "--output-wav",
            str(out_wav),
        ]
        if ref_audio is not None:
            cmd.extend(["--ref-wav", str(ref_audio)])
        return cmd

    def synthesize(self, utt: Utterance, ref_audio: Optional[Path]) -> Tuple[bytes, float, float]:
        prepared = self.prepare_text(utt)
        with tempfile.TemporaryDirectory(prefix="irodori_eval_") as tmp_dir:
            out_wav = Path(tmp_dir) / f"{utt.id}.wav"
            cmd = self.build_command(prepared, out_wav, ref_audio)
            cwd = str(self.irodori_repo) if self.irodori_repo is not None else None

            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
            total_ms = (time.perf_counter() - t0) * 1000.0
            if proc.returncode != 0 or not out_wav.is_file():
                stderr_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(
                    f"Irodori-TTS infer.py failed (rc={proc.returncode}) for {self.checkpoint}: {stderr_tail}"
                )

            with wave.open(str(out_wav), "rb") as wf:
                if wf.getsampwidth() != 2 or wf.getnchannels() != 1:
                    raise ValueError(
                        f"Expected 16-bit mono WAV from Irodori-TTS, got {wf.getsampwidth()*8}-bit {wf.getnchannels()}ch"
                    )
                self.sample_rate = int(wf.getframerate())
                pcm = wf.readframes(wf.getnframes())
            return pcm, total_ms, total_ms


def read_wav_pcm16_mono(wav_path: Path) -> Tuple[bytes, int]:
    """Read a 16-bit WAV file and downmix to mono PCM16LE if multi-channel."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"Expected 16-bit WAV, got {wf.getsampwidth() * 8}-bit: {wav_path}")
        sr = int(wf.getframerate())
        channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    if channels == 1:
        return raw, sr
    total_samples = len(raw) // 2
    samples = struct.unpack(f"<{total_samples}h", raw)
    frames = total_samples // channels
    mono = bytearray(frames * 2)
    for f in range(frames):
        avg = sum(samples[f * channels : (f + 1) * channels]) // channels
        struct.pack_into("<h", mono, f * 2, max(-32768, min(32767, avg)))
    return bytes(mono), sr


class GoogleTtsGuideAdapter(BaseTtsAdapter):
    """
    Baseline Google TTS guide audio adapter.

    Resolves guide audio from `--guide-audio-dir/<utt.id>.wav` (e.g. captured directly
    from Android Google TTS via `TextToSpeech.synthesizeToFile()`), or falls back to
    Python `gTTS` + `ffmpeg` when `--guide-audio-dir` is omitted.
    """

    def __init__(
        self,
        name: str = "google_tts_raw",
        guide_audio_dir: Optional[Path] = None,
        sample_rate: int = 24000,
    ) -> None:
        self.name = name
        self.guide_audio_dir = guide_audio_dir
        self.sample_rate = sample_rate

    def generate_guide_wav(self, utt: Utterance, work_dir: Path) -> Tuple[Path, float]:
        t0 = time.perf_counter()
        if self.guide_audio_dir is not None:
            candidate = self.guide_audio_dir / f"{utt.id}.wav"
            if not candidate.is_file():
                raise FileNotFoundError(f"Missing guide WAV for '{utt.id}': {candidate}")
            return candidate, (time.perf_counter() - t0) * 1000.0

        # Fallback: gTTS (Google Translate TTS) + ffmpeg -> 24 kHz mono PCM16 WAV
        from gtts import gTTS  # type: ignore[import-not-found]

        mp3_path = work_dir / f"{utt.id}_guide.mp3"
        wav_path = work_dir / f"{utt.id}_guide.wav"
        tts_lang = "ja" if utt.lang == "ja" else "en"
        gTTS(text=utt.text, lang=tts_lang).save(str(mp3_path))
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(mp3_path),
                "-ac",
                "1",
                "-ar",
                str(self.sample_rate),
                "-sample_fmt",
                "s16",
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not wav_path.is_file():
            raise RuntimeError(f"ffmpeg failed converting gTTS output: {proc.stderr.strip()}")
        return wav_path, (time.perf_counter() - t0) * 1000.0

    def synthesize(self, utt: Utterance, ref_audio: Optional[Path]) -> Tuple[bytes, float, float]:
        with tempfile.TemporaryDirectory(prefix="gtts_guide_") as tmp_dir:
            guide_wav, elapsed_ms = self.generate_guide_wav(utt, Path(tmp_dir))
            pcm, sr = read_wav_pcm16_mono(guide_wav)
            self.sample_rate = sr
            return pcm, elapsed_ms, elapsed_ms


class GoogleTtsSeedVcAdapter(GoogleTtsGuideAdapter):
    """
    Cascaded 'Google TTS -> Seed-VC' speech-to-speech filter adapter.

    Stage 1 produces an accurate reading guide WAV via Google TTS.
    Stage 2 converts the guide WAV into the target reference voice using Plachtaa/seed-vc
    (`inference.py`). By default `f0_condition=False` so Seed-VC keeps Google TTS's exact
    Japanese reading while re-synthesizing natural human prosody and timbre.
    """

    def __init__(
        self,
        name: str = "google_tts_seedvc",
        guide_audio_dir: Optional[Path] = None,
        seed_vc_repo: Optional[Path] = None,
        diffusion_steps: int = 10,
        f0_condition: bool = False,
        python_executable: str = sys.executable,
    ) -> None:
        super().__init__(name=name, guide_audio_dir=guide_audio_dir)
        self.seed_vc_repo = seed_vc_repo
        self.diffusion_steps = diffusion_steps
        self.f0_condition = f0_condition
        self.python_executable = python_executable

    def build_vc_command(self, source_wav: Path, target_wav: Path, out_dir: Path) -> List[str]:
        infer_script = (
            str(self.seed_vc_repo / "inference.py")
            if self.seed_vc_repo is not None
            else "inference.py"
        )
        return [
            self.python_executable,
            infer_script,
            "--source",
            str(source_wav),
            "--target",
            str(target_wav),
            "--output",
            str(out_dir),
            "--diffusion-steps",
            str(self.diffusion_steps),
            "--f0-condition",
            "True" if self.f0_condition else "False",
        ]

    def synthesize(self, utt: Utterance, ref_audio: Optional[Path]) -> Tuple[bytes, float, float]:
        if ref_audio is None:
            raise ValueError(f"{self.name} requires --ref-audio as the target voice for Seed-VC")
        with tempfile.TemporaryDirectory(prefix="gtts_seedvc_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            guide_wav, guide_ms = self.generate_guide_wav(utt, tmp_path)
            vc_out_dir = tmp_path / "vc_out"
            vc_out_dir.mkdir(parents=True, exist_ok=True)
            cmd = self.build_vc_command(guide_wav, ref_audio, vc_out_dir)
            cwd = str(self.seed_vc_repo) if self.seed_vc_repo is not None else None

            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
            vc_ms = (time.perf_counter() - t0) * 1000.0
            wav_outputs = sorted(vc_out_dir.glob("*.wav"))
            if proc.returncode != 0 or not wav_outputs:
                stderr_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(
                    f"Seed-VC inference.py failed (rc={proc.returncode}): {stderr_tail}"
                )

            pcm, sr = read_wav_pcm16_mono(wav_outputs[0])
            self.sample_rate = sr
            total_ms = guide_ms + vc_ms
            return pcm, total_ms, total_ms


class PhononTtsPythonAdapter(BaseTtsAdapter):
    """
    Adapter for Gradium Phonon TTS (`hf://gradium/phonon-40m-ja`) via `pip install ptts`.

    Streams 80 ms frames at 24 kHz mono via `tts.stream()` and records true TTFA
    (time to first audio frame) as well as total generation time.
    """

    def __init__(
        self,
        model_id: str = "hf://gradium/phonon-40m-ja",
        name: str = "phonon_40m_ja",
        lang: str = "ja",
        quant: str = "q8",
        voice: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.name = name
        self.lang = lang
        self.quant = quant
        self.voice = voice
        self.sample_rate = 24000
        self._tts = None

    def _ensure_loaded(self) -> None:
        if self._tts is not None:
            return
        import ptts  # type: ignore[import-not-found]

        self._tts = ptts.TTS(self.model_id, lang=self.lang, quant=self.quant)

    def synthesize(self, utt: Utterance, ref_audio: Optional[Path]) -> Tuple[bytes, float, float]:
        self._ensure_loaded()
        t0 = time.perf_counter()
        ttfa_ms: Optional[float] = None
        pcm = bytearray()
        kwargs = {"voice": self.voice} if self.voice else {}
        with self._tts.stream(utt.text, **kwargs) as audio:
            sr = getattr(audio, "sample_rate", None)
            if sr:
                self.sample_rate = int(sr)
            for chunk in audio:
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                samples = chunk.tolist() if hasattr(chunk, "tolist") else list(chunk)
                for x in samples:
                    clamped = max(-1.0, min(1.0, float(x)))
                    pcm.extend(struct.pack("<h", int(round(clamped * 32767.0))))
        total_ms = (time.perf_counter() - t0) * 1000.0
        return bytes(pcm), (ttfa_ms if ttfa_ms is not None else total_ms), total_ms


def render_html_report(records: List[BenchmarkRecord], out_path: Path) -> None:
    by_engine: Dict[str, List[BenchmarkRecord]] = {}
    for rec in records:
        by_engine.setdefault(rec.engine, []).append(rec)

    summary_rows = []
    for eng, recs in by_engine.items():
        valid = [r for r in recs if r.error is None]
        avg_ttfa = sum(r.ttfa_ms for r in valid) / len(valid) if valid else 0.0
        avg_rtf = sum(r.rtf for r in valid if math.isfinite(r.rtf)) / len(valid) if valid else 0.0
        silences = sum(1 for r in valid if r.is_digital_silence)
        summary_rows.append(
            f"<tr><td>{html.escape(eng)}</td><td>{len(valid)}/{len(recs)}</td>"
            f"<td>{avg_ttfa:.1f} ms</td><td>{avg_rtf:.3f}</td><td>{silences}</td></tr>"
        )

    detail_rows = []
    for r in records:
        audio_cell = (
            f'<audio controls preload="none" src="{html.escape(r.wav_rel_path)}"></audio>'
            if r.wav_rel_path and r.error is None
            else html.escape(r.error or "N/A")
        )
        silence_badge = "SILENCE!" if r.is_digital_silence else "OK"
        text_cell = html.escape(r.text)
        if r.normalized_text and r.normalized_text != r.text:
            text_cell += f'<br><small style="color:#94a3b8;">Normalized: {html.escape(r.normalized_text)}</small>'
        detail_rows.append(
            f"<tr><td>{html.escape(r.engine)}</td><td>{html.escape(r.utterance_id)}</td>"
            f"<td>{html.escape(r.lang)}</td><td>{text_cell}</td>"
            f"<td>{r.ttfa_ms:.1f}</td><td>{r.rtf:.3f}</td><td>{r.rms:.4f} ({silence_badge})</td>"
            f"<td>{audio_cell}</td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>Local TTS Phase 1 Benchmark Report</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
  h1, h2 {{ color: #f8fafc; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; font-size: 14px; }}
  th, td {{ border: 1px solid #334155; padding: 8px 10px; text-align: left; vertical-align: middle; }}
  th {{ background: #1e293b; }}
  tr:nth-child(even) {{ background: #111c33; }}
  audio {{ height: 32px; width: 220px; }}
</style>
</head>
<body>
  <h1>Local TTS Phase 1 Benchmark Report</h1>
  <h2>Engine Summary</h2>
  <table>
    <thead><tr><th>Engine</th><th>Success</th><th>Avg TTFA</th><th>Avg RTF</th><th>Digital Silence Failures</th></tr></thead>
    <tbody>{''.join(summary_rows)}</tbody>
  </table>
  <h2>Utterance Listening Matrix</h2>
  <table>
    <thead><tr><th>Engine</th><th>ID</th><th>Lang</th><th>Text</th><th>TTFA (ms)</th><th>RTF</th><th>RMS / Status</th><th>Audio</th></tr></thead>
    <tbody>{''.join(detail_rows)}</tbody>
  </table>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8")


def run_benchmark(
    adapters: Iterable[BaseTtsAdapter],
    utterances: List[Utterance],
    out_dir: Path,
    ref_audio: Optional[Path] = None,
) -> List[BenchmarkRecord]:
    records: List[BenchmarkRecord] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    for adapter in adapters:
        for utt in utterances:
            rel_wav = Path("audio") / adapter.name / f"{utt.id}.wav"
            abs_wav = out_dir / rel_wav
            normalized_text = (
                adapter.prepare_text(utt)
                if isinstance(adapter, IrodoriTtsPythonAdapter)
                else None
            )
            try:
                pcm, ttfa_ms, total_gen_ms = adapter.synthesize(utt, ref_audio)
                write_pcm16_wav(abs_wav, pcm, sample_rate=adapter.sample_rate)
                metrics = analyze_pcm16(pcm, sample_rate=adapter.sample_rate)
                rtf = compute_rtf(total_gen_ms, metrics.duration_ms)
                records.append(
                    BenchmarkRecord(
                        engine=adapter.name,
                        utterance_id=utt.id,
                        lang=utt.lang,
                        category=utt.category,
                        text=utt.text,
                        ttfa_ms=ttfa_ms,
                        total_gen_ms=total_gen_ms,
                        audio_duration_ms=metrics.duration_ms,
                        rtf=rtf,
                        rms=metrics.rms,
                        peak=metrics.peak,
                        silence_ratio=metrics.silence_ratio,
                        is_digital_silence=metrics.is_digital_silence,
                        wav_rel_path=rel_wav.as_posix(),
                        normalized_text=normalized_text,
                    )
                )
            except Exception as exc:
                records.append(
                    BenchmarkRecord(
                        engine=adapter.name,
                        utterance_id=utt.id,
                        lang=utt.lang,
                        category=utt.category,
                        text=utt.text,
                        ttfa_ms=0.0,
                        total_gen_ms=0.0,
                        audio_duration_ms=0.0,
                        rtf=float("inf"),
                        rms=0.0,
                        peak=0.0,
                        silence_ratio=1.0,
                        is_digital_silence=True,
                        wav_rel_path="",
                        normalized_text=normalized_text,
                        error=str(exc),
                    )
                )

    (out_dir / "results.json").write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    render_html_report(records, out_dir / "report.html")
    return records


def build_adapters(
    engine_names: Iterable[str],
    device: str = "cuda:0",
    irodori_repo: Optional[Path] = None,
    normalize_ja: bool = True,
    guide_audio_dir: Optional[Path] = None,
    seed_vc_repo: Optional[Path] = None,
    vc_steps: int = 10,
) -> List[BaseTtsAdapter]:
    adapters: List[BaseTtsAdapter] = []
    for name in engine_names:
        if name == "mock":
            adapters.append(MockSineAdapter())
        elif name == "qwen3_0.6b":
            adapters.append(Qwen3TtsPythonAdapter("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "qwen3_tts_0.6b", device))
        elif name == "qwen3_1.7b":
            adapters.append(Qwen3TtsPythonAdapter("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "qwen3_tts_1.7b", device))
        elif name == "irodori_v5_pdd2":
            adapters.append(
                IrodoriTtsPythonAdapter(
                    checkpoint="dena-ai/Irodori-TTS-v5-Small-PDD-2step",
                    name="irodori_v5_pdd2",
                    num_steps=2,
                    irodori_repo=irodori_repo,
                    normalize_ja=normalize_ja,
                )
            )
        elif name == "irodori_v5_pdd4":
            adapters.append(
                IrodoriTtsPythonAdapter(
                    checkpoint="dena-ai/Irodori-TTS-v5-Small-PDD-4step",
                    name="irodori_v5_pdd4",
                    num_steps=4,
                    irodori_repo=irodori_repo,
                    normalize_ja=normalize_ja,
                )
            )
        elif name == "irodori_v5_mf":
            adapters.append(
                IrodoriTtsPythonAdapter(
                    checkpoint="Aratako/Irodori-TTS-v5-Small-MF",
                    name="irodori_v5_mf",
                    num_steps=4,
                    irodori_repo=irodori_repo,
                    normalize_ja=normalize_ja,
                )
            )
        elif name == "irodori_v5":
            adapters.append(
                IrodoriTtsPythonAdapter(
                    checkpoint="Aratako/Irodori-TTS-v5-Small",
                    name="irodori_v5",
                    num_steps=40,
                    irodori_repo=irodori_repo,
                    normalize_ja=normalize_ja,
                )
            )
        elif name == "irodori_v41_mf":
            adapters.append(
                IrodoriTtsPythonAdapter(
                    checkpoint="Aratako/Irodori-TTS-v4.1-Small-MF",
                    name="irodori_v41_mf",
                    num_steps=4,
                    irodori_repo=irodori_repo,
                    normalize_ja=normalize_ja,
                    use_style_tags=False,
                )
            )
        elif name == "phonon_40m_ja":
            adapters.append(
                PhononTtsPythonAdapter(
                    model_id="hf://gradium/phonon-40m-ja",
                    name="phonon_40m_ja",
                    lang="ja",
                    quant="q8",
                )
            )
        elif name == "google_tts_raw":
            adapters.append(GoogleTtsGuideAdapter(name="google_tts_raw", guide_audio_dir=guide_audio_dir))
        elif name == "google_tts_seedvc":
            adapters.append(
                GoogleTtsSeedVcAdapter(
                    name="google_tts_seedvc",
                    guide_audio_dir=guide_audio_dir,
                    seed_vc_repo=seed_vc_repo,
                    diffusion_steps=vc_steps,
                    f0_condition=False,
                )
            )
        elif name == "google_tts_seedvc_f0":
            adapters.append(
                GoogleTtsSeedVcAdapter(
                    name="google_tts_seedvc_f0",
                    guide_audio_dir=guide_audio_dir,
                    seed_vc_repo=seed_vc_repo,
                    diffusion_steps=vc_steps,
                    f0_condition=True,
                )
            )
        else:
            raise ValueError(f"Unsupported engine '{name}'")
    return adapters


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark candidate local TTS models on golden_utterances.jsonl")
    parser.add_argument("--corpus", type=Path, default=Path("eval-tools/corpus/golden_utterances.jsonl"))
    parser.add_argument("--ref-audio", type=Path, default=None)
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["mock"],
        choices=[
            "mock",
            "qwen3_0.6b",
            "qwen3_1.7b",
            "irodori_v5_pdd2",
            "irodori_v5_pdd4",
            "irodori_v5_mf",
            "irodori_v5",
            "irodori_v41_mf",
            "phonon_40m_ja",
            "google_tts_raw",
            "google_tts_seedvc",
            "google_tts_seedvc_f0",
        ],
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--irodori-repo", type=Path, default=None, help="Path to local Aratako/Irodori-TTS checkout")
    parser.add_argument(
        "--guide-audio-dir",
        type=Path,
        default=None,
        help="Optional directory of pre-rendered Google TTS guide WAVs (<utt_id>.wav); uses gTTS if omitted",
    )
    parser.add_argument("--seed-vc-repo", type=Path, default=None, help="Path to local Plachtaa/seed-vc checkout")
    parser.add_argument("--vc-steps", type=int, default=10, help="Diffusion steps for Seed-VC (default: 10)")
    parser.add_argument(
        "--no-normalize-ja",
        action="store_true",
        help="Disable Japanese text normalization for Irodori-TTS (useful for A/B listening tests)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("eval-tools/output/benchmark"))
    args = parser.parse_args()

    utterances = load_corpus(args.corpus)
    adapters = build_adapters(
        engine_names=args.engines,
        device=args.device,
        irodori_repo=args.irodori_repo,
        normalize_ja=not args.no_normalize_ja,
        guide_audio_dir=args.guide_audio_dir,
        seed_vc_repo=args.seed_vc_repo,
        vc_steps=args.vc_steps,
    )

    records = run_benchmark(adapters, utterances, args.out_dir, ref_audio=args.ref_audio)
    print(f"[OK] Benchmarked {len(records)} samples. Report: {args.out_dir / 'report.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
