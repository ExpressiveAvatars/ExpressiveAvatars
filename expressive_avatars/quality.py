"""Automatic quality checks for lesson videos (Phase 0 metrics).

Reports A/V offset, cut spikes, lip-sync proxies, pointing accuracy, and
render cost/time. SyncNet LSE scores are optional when the model is available;
otherwise a mouth-motion vs audio-energy proxy is used.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from expressive_avatars.composite import CompositeError, detect_fingertip, pointing_tip


@dataclass
class StreamTiming:
    has_video: bool = False
    has_audio: bool = False
    video_start: float = 0.0
    audio_start: float = 0.0
    video_duration: float = 0.0
    audio_duration: float = 0.0
    fps: float = 0.0
    frame_count: int = 0


@dataclass
class QualityReport:
    path: str
    av_offset_ms: float = 0.0
    duration_mismatch_ms: float = 0.0
    cut_spikes: int = 0
    max_frame_diff: float = 0.0
    mean_frame_diff: float = 0.0
    lip_sync_score: float | None = None
    lip_sync_method: str = "unavailable"
    pointing_mean_px: float | None = None
    pointing_samples: int = 0
    render_seconds: float | None = None
    cost_per_second: float | None = None
    flagged: bool = False
    warnings: list[str] = field(default_factory=list)
    streams: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# Thresholds that flag a lesson for review / re-render.
AV_OFFSET_FLAG_MS = 80.0
DURATION_MISMATCH_FLAG_MS = 120.0
CUT_SPIKE_THRESHOLD = 38.0
CUT_SPIKE_FLAG = 2
POINTING_MEAN_FLAG_PX = 180.0
LIP_SYNC_PROXY_FLAG = 0.25


def probe_streams(path: Path) -> StreamTiming:
    """ffprobe video/audio start times, durations, and frame rate."""
    if shutil.which("ffprobe") is None:
        raise CompositeError("ffprobe is required for quality checks.")
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,r_frame_rate,duration,start_time,nb_frames",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=False,
    )
    try:
        data = json.loads(completed.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise CompositeError(f"ffprobe could not read {path.name}.") from exc
    timing = StreamTiming()
    for stream in data.get("streams") or []:
        kind = stream.get("codec_type")
        start = float(stream.get("start_time") or 0.0)
        duration = float(stream.get("duration") or 0.0)
        if kind == "video":
            timing.has_video = True
            timing.video_start = start
            timing.video_duration = duration
            rate = stream.get("r_frame_rate") or "25/1"
            try:
                num, den = rate.split("/")
                timing.fps = float(num) / float(den) if float(den) else 25.0
            except (ValueError, ZeroDivisionError):
                timing.fps = 25.0
            try:
                timing.frame_count = int(stream.get("nb_frames") or 0)
            except (TypeError, ValueError):
                timing.frame_count = 0
        elif kind == "audio":
            timing.has_audio = True
            timing.audio_start = start
            timing.audio_duration = duration
    return timing


def av_offset_ms(timing: StreamTiming) -> tuple[float, float]:
    """Return (start offset ms, duration mismatch ms). Positive offset = video starts later."""
    if not timing.has_video or not timing.has_audio:
        return 0.0, 0.0
    offset = (timing.video_start - timing.audio_start) * 1000.0
    mismatch = abs(timing.video_duration - timing.audio_duration) * 1000.0
    return offset, mismatch


def _decode_gray_frames(path: Path, *, width: int = 320, fps: float = 10.0) -> list[np.ndarray]:
    """Low-res grayscale frames for cut / motion analysis."""
    if shutil.which("ffmpeg") is None:
        return []
    process = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vf", f"fps={fps},scale={width}:-2,format=gray",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    frames: list[np.ndarray] = []
    try:
        # Read until EOF; height is inferred from first packet size once we know stride.
        first = process.stdout.read(width)  # type: ignore[union-attr]
        if not first:
            return []
        # Probe height via a still.
        still = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path),
            ],
            capture_output=True, text=True, check=False,
        )
        try:
            _w, h = still.stdout.strip().split(",")
            height = max(2, int(round(int(h) * width / int(_w) / 2) * 2))
        except (ValueError, ZeroDivisionError):
            height = int(width * 9 / 16)
            height -= height % 2
        size = width * height
        buf = first + process.stdout.read(size - len(first))  # type: ignore[union-attr]
        while len(buf) >= size:
            frames.append(np.frombuffer(buf[:size], np.uint8).reshape(height, width))
            buf = process.stdout.read(size)  # type: ignore[union-attr]
    finally:
        if process.stdout:
            process.stdout.close()
        process.wait()
    return frames


def cut_detection(path: Path, *, threshold: float = CUT_SPIKE_THRESHOLD) -> tuple[int, float, float]:
    """Count frame-diff spikes that look like hard cuts. Returns (spikes, max, mean)."""
    frames = _decode_gray_frames(path)
    if len(frames) < 2:
        return 0, 0.0, 0.0
    diffs = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))))
             for i in range(1, len(frames))]
    spikes = sum(1 for d in diffs if d >= threshold)
    return spikes, max(diffs), float(np.mean(diffs))


def _audio_energy(path: Path, *, fps: float = 10.0) -> np.ndarray:
    """Per-frame RMS energy of the mono audio track, sampled at `fps`."""
    if shutil.which("ffmpeg") is None:
        return np.zeros(0)
    process = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-ac", "1", "-f", "f32le", "-",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    raw = process.stdout.read() if process.stdout else b""  # type: ignore[union-attr]
    if process.stdout:
        process.stdout.close()
    process.wait()
    if not raw:
        return np.zeros(0)
    samples = np.frombuffer(raw, np.float32)
    # Assume 48 kHz; fall back gracefully.
    rate = 48000
    hop = max(1, int(rate / fps))
    if samples.size < hop:
        return np.array([float(np.sqrt(np.mean(samples ** 2)))], dtype=np.float32)
    n = samples.size // hop
    shaped = samples[: n * hop].reshape(n, hop)
    return np.sqrt(np.mean(shaped ** 2, axis=1)).astype(np.float32)


def _mouth_motion(path: Path, *, fps: float = 10.0) -> np.ndarray:
    """Proxy mouth activity: mean absolute diff in a center-face crop."""
    frames = _decode_gray_frames(path, width=160, fps=fps)
    if len(frames) < 2:
        return np.zeros(0)
    motions = []
    for i in range(1, len(frames)):
        h, w = frames[i].shape
        y0, y1 = int(h * 0.45), int(h * 0.75)
        x0, x1 = int(w * 0.30), int(w * 0.70)
        a = frames[i][y0:y1, x0:x1].astype(np.float32)
        b = frames[i - 1][y0:y1, x0:x1].astype(np.float32)
        motions.append(float(np.mean(np.abs(a - b))))
    return np.asarray(motions, dtype=np.float32)


def lip_sync_proxy(path: Path) -> tuple[float | None, str]:
    """Correlate mouth motion with audio energy. Higher is better (0..1).

    When a SyncNet installation is present (optional), prefer it. Otherwise
    return the correlation proxy as lip_sync_score.
    """
    syncnet = _try_syncnet(path)
    if syncnet is not None:
        return syncnet, "syncnet"
    audio = _audio_energy(path)
    mouth = _mouth_motion(path)
    if audio.size < 4 or mouth.size < 4:
        return None, "unavailable"
    n = min(audio.size, mouth.size)
    a = audio[:n]
    m = mouth[:n]
    if float(np.std(a)) < 1e-8 or float(np.std(m)) < 1e-8:
        return 0.0, "proxy"
    corr = float(np.corrcoef(a, m)[0, 1])
    # Map correlation [-1,1] to [0,1].
    score = max(0.0, min(1.0, (corr + 1.0) / 2.0))
    return score, "proxy"


def _try_syncnet(path: Path) -> float | None:
    """Optional SyncNet LSE-C if the package is installed; otherwise None."""
    try:
        import syncnet  # type: ignore  # noqa: F401
    except ImportError:
        return None
    # Placeholder hook: real SyncNet wiring depends on the installed package API.
    return None


def pointing_accuracy(
    path: Path,
    targets: list[tuple[float, float]] | None = None,
    *,
    work: Path | None = None,
    fingertip_at: Callable = detect_fingertip,
) -> tuple[float | None, int]:
    """Mean pixel distance from detected fingertip to expected board targets.

    `targets` are normalized (x, y) board-line centers for the active step(s).
    When no targets are given, only the fingertip sample count is reported.
    """
    tip = fingertip_at(path, work)
    if tip is None:
        return None, 0
    if not targets:
        return None, 1
    # Convert normalized tip to a reference 1920x1080 pixel space for the metric.
    tip_px = (tip[0] * 1920.0, tip[1] * 1080.0)
    distances = [
        math.hypot(tip_px[0] - tx * 1920.0, tip_px[1] - ty * 1080.0)
        for tx, ty in targets
    ]
    return float(sum(distances) / len(distances)), len(distances)


def evaluate_video(
    path: Path,
    *,
    pointing_targets: list[tuple[float, float]] | None = None,
    render_seconds: float | None = None,
    cost_usd: float | None = None,
    work: Path | None = None,
) -> QualityReport:
    """Run the full Phase 0 quality suite on one finished lesson MP4."""
    path = Path(path)
    report = QualityReport(path=str(path))
    if not path.is_file():
        report.flagged = True
        report.warnings.append("Video file is missing.")
        return report

    timing = probe_streams(path)
    report.streams = asdict(timing)
    offset, mismatch = av_offset_ms(timing)
    report.av_offset_ms = round(offset, 2)
    report.duration_mismatch_ms = round(mismatch, 2)
    if abs(offset) > AV_OFFSET_FLAG_MS:
        report.warnings.append(f"A/V start offset {offset:.0f} ms exceeds {AV_OFFSET_FLAG_MS:.0f} ms.")
    if mismatch > DURATION_MISMATCH_FLAG_MS:
        report.warnings.append(
            f"A/V duration mismatch {mismatch:.0f} ms exceeds {DURATION_MISMATCH_FLAG_MS:.0f} ms."
        )

    spikes, max_diff, mean_diff = cut_detection(path)
    report.cut_spikes = spikes
    report.max_frame_diff = round(max_diff, 2)
    report.mean_frame_diff = round(mean_diff, 2)
    if spikes >= CUT_SPIKE_FLAG:
        report.warnings.append(f"Detected {spikes} hard-cut spikes.")

    score, method = lip_sync_proxy(path)
    report.lip_sync_score = None if score is None else round(score, 4)
    report.lip_sync_method = method
    if score is not None and method == "proxy" and score < LIP_SYNC_PROXY_FLAG:
        report.warnings.append(f"Lip-sync proxy score {score:.2f} is low.")

    mean_px, samples = pointing_accuracy(path, pointing_targets, work=work)
    report.pointing_mean_px = None if mean_px is None else round(mean_px, 1)
    report.pointing_samples = samples
    if mean_px is not None and mean_px > POINTING_MEAN_FLAG_PX:
        report.warnings.append(f"Pointing error {mean_px:.0f} px exceeds {POINTING_MEAN_FLAG_PX:.0f} px.")

    report.render_seconds = render_seconds
    if cost_usd is not None and timing.video_duration > 0:
        report.cost_per_second = round(cost_usd / timing.video_duration, 4)

    report.flagged = bool(report.warnings)
    return report


def evaluate_lesson_outputs(
    videos: list[Path],
    *,
    pointing_targets: list[list[tuple[float, float]]] | None = None,
) -> list[dict]:
    """Evaluate several finished videos; used by scripts/eval.py."""
    reports = []
    for i, video in enumerate(videos):
        targets = None
        if pointing_targets and i < len(pointing_targets):
            targets = pointing_targets[i]
        reports.append(evaluate_video(video, pointing_targets=targets).to_dict())
    return reports
