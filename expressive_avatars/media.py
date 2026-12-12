"""ffmpeg helpers shared by the compositor, the aligner, and the quality checks.

Frames and audio move through pipes as raw bytes, so nothing is written to disk between steps.
Frame rates are kept as exact fractions (HeyGen plates are 25/1, phone footage is often
30000/1001), because rounding them to whole numbers makes the video drift against the audio.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterator

import numpy as np

AUDIO_RATE = 16000  # analysis rate for alignment and lip-sync checks


class MediaError(RuntimeError):
    """ffmpeg or ffprobe could not read or write a file."""


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: int  # rounded, for code that only needs an approximate rate
    duration: float  # the longer of the video and audio streams, in seconds
    rate: Fraction = Fraction(25)
    video_duration: float = 0.0
    audio_duration: float = 0.0
    has_audio: bool = False

    @property
    def frame_count(self) -> int:
        return max(1, int(round(self.video_duration * float(self.rate))))

    @property
    def rate_arg(self) -> str:
        return f"{self.rate.numerator}/{self.rate.denominator}"


def require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise MediaError("ffmpeg and ffprobe are required.")


def _rate(text: str | None) -> Fraction | None:
    if not text or text in ("0/0", "0"):
        return None
    try:
        value = Fraction(text)
    except (ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def probe_streams(path: Path) -> dict:
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "stream=index,codec_type,width,height,r_frame_rate,avg_frame_rate,start_time,duration,nb_frames,sample_rate"
            ":format=duration,start_time",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=False,
    )
    try:
        data = json.loads(completed.stdout or "{}")
    except ValueError as exc:
        raise MediaError(f"ffprobe could not read {Path(path).name}.") from exc
    if not data.get("streams"):
        raise MediaError(f"ffprobe found no streams in {Path(path).name}.")
    return data


def probe(path: Path) -> VideoInfo:
    data = probe_streams(path)
    video = next((s for s in data["streams"] if s.get("codec_type") == "video"), None)
    audio = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    if video is None:
        raise MediaError(f"{Path(path).name} has no video stream.")
    rate = _rate(video.get("r_frame_rate")) or _rate(video.get("avg_frame_rate")) or Fraction(25)
    if rate > 60:  # some containers report a timebase, not a frame rate
        rate = _rate(video.get("avg_frame_rate")) or Fraction(25)
    fmt = float((data.get("format") or {}).get("duration") or 0)
    vdur = float(video.get("duration") or 0) or fmt
    if video.get("nb_frames") and str(video["nb_frames"]).isdigit() and int(video["nb_frames"]) > 0:
        vdur = int(video["nb_frames"]) / float(rate)
    adur = float(audio.get("duration") or 0) if audio else 0.0
    if audio is not None and adur <= 0:
        adur = fmt
    width, height = int(video["width"]), int(video["height"])
    return VideoInfo(
        width - width % 2,
        height - height % 2,
        max(1, int(round(float(rate)))),
        max(vdur, adur),
        rate,
        vdur,
        adur,
        audio is not None,
    )


def read_frames(path: Path, width: int, height: int, rate: Fraction | int | None = None, *, gray: bool = False) -> Iterator[np.ndarray]:
    """Decoded frames of `path` at width x height.

    `rate` resamples the frame rate, which drops or repeats frames. Leave it None to keep every
    source frame, which is what the compositor wants: one output frame per plate frame.
    """
    filters = []
    if rate is not None:
        r = Fraction(rate)
        filters.append(f"fps={r.numerator}/{r.denominator}")
    filters.append(f"scale={width}:{height}")
    pix = "gray" if gray else "rgb24"
    channels = 1 if gray else 3
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vf", ",".join(filters), "-f", "rawvideo", "-pix_fmt", pix, "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    size = width * height * channels
    try:
        while True:
            raw = process.stdout.read(size)
            if len(raw) < size:
                break
            frame = np.frombuffer(raw, np.uint8).reshape(height, width, channels)
            yield frame[..., 0] if gray else frame
    finally:
        process.stdout.close()
        process.wait()


def decode_audio(path: Path, rate: int = AUDIO_RATE) -> np.ndarray:
    """Mono float32 samples in [-1, 1]. Empty when the file has no audio."""
    completed = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True, check=False,
    )
    if completed.returncode != 0:
        return np.zeros(0, np.float32)
    return np.frombuffer(completed.stdout, np.float32).copy()


def write_wav(path: Path, samples: np.ndarray, rate: int) -> Path:
    """16-bit mono WAV, written with the standard library only."""
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.tobytes())
    return path


def encoder_args(crf: int = 19, preset: str = "veryfast") -> list[str]:
    """H.264 at a constant frame rate with timestamps from zero, the same for every writer."""
    return [
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-fps_mode", "cfr", "-avoid_negative_ts", "make_zero",
    ]


def audio_args() -> list[str]:
    return ["-c:a", "aac", "-b:a", "160k", "-ar", "48000"]


def join_clips(clips: list[Path], dest: Path) -> None:
    """Join clips into one file with a single continuous timeline.

    The concat filter decodes and re-encodes, so audio priming and per-clip timestamp offsets
    cannot pile up at the joins the way they do with the concat demuxer and `-c copy`.
    """
    require_ffmpeg()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not clips:
        raise MediaError("There are no clips to join.")
    if len(clips) == 1:
        shutil.copyfile(clips[0], dest)
        return
    infos = [probe(clip) for clip in clips]
    width, height, rate = infos[0].width, infos[0].height, infos[0].rate
    inputs: list[str] = []
    parts: list[str] = []
    for i, (clip, info) in enumerate(zip(clips, infos)):
        inputs += ["-i", str(clip)]
        parts.append(
            f"[{i}:v]scale={width}:{height},fps={rate.numerator}/{rate.denominator},setpts=PTS-STARTPTS[v{i}];"
        )
        if info.has_audio:
            parts.append(f"[{i}:a]aresample=48000,asetpts=PTS-STARTPTS[a{i}];")
        else:
            parts.append(f"anullsrc=r=48000:cl=mono,atrim=duration={info.video_duration:.4f}[a{i}];")
    graph = "".join(parts) + "".join(f"[v{i}][a{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=1[v][a]"
    completed = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "[v]", "-map", "[a]",
         *encoder_args(), *audio_args(), str(dest)],
        capture_output=True, check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-500:]
        raise MediaError(detail or "ffmpeg could not join the clips.")


def mux_audio(video: Path, audio: Path, dest: Path) -> None:
    """Put `audio` under `video`. The last frame is held if the audio runs longer."""
    info = probe(video)
    sound = probe_audio_duration(audio)
    pad = max(0.0, sound - info.video_duration)
    vf = ["-vf", f"tpad=stop_mode=clone:stop_duration={pad:.4f}"] if pad > 0.001 else []
    completed = subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(video), "-i", str(audio), "-map", "0:v", "-map", "1:a",
         *vf, *encoder_args(), *audio_args(), str(dest)],
        capture_output=True, check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-500:]
        raise MediaError(detail or "ffmpeg could not add the audio.")


def probe_audio_duration(path: Path) -> float:
    data = probe_streams(path)
    audio = next((s for s in data["streams"] if s.get("codec_type") == "audio"), None)
    if audio is None:
        return 0.0
    return float(audio.get("duration") or (data.get("format") or {}).get("duration") or 0)
