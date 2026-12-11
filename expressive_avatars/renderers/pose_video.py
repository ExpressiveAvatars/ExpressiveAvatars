"""Pose-conditioned body renderer with overlapping chunks (Phase 2).

Backends are selected by name. Until a paid/self-hosted model is wired,
`synthetic` draws the stand-in avatar driven by the pose track so the rest
of the pipeline (timeline, lip-sync, compositor) can be exercised offline.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from expressive_avatars.renderers.base import AvatarRenderer, RenderRequest, RenderResult
from expressive_avatars.scene.synthetic import GREEN, HAIR, SHIRT, SKIN

# Candidate backends for the Phase 2 bakeoff.
BAKEOFF_BACKENDS = ("wan", "kling", "runway", "mimic", "synthetic")

CHUNK_SECONDS = 4.0
OVERLAP_SECONDS = 0.5


class PoseVideoRenderer(AvatarRenderer):
    name = "pose_video"

    def __init__(self, backend: str = "synthetic", **kwargs) -> None:
        self.backend = backend if backend in BAKEOFF_BACKENDS else "synthetic"
        self.appearance_image = kwargs.get("appearance_image")
        self.settings = kwargs.get("settings")

    def supports_pose(self) -> bool:
        return True

    def render(self, request: RenderRequest) -> RenderResult:
        work = request.work_dir or Path("outputs") / "pose-render"
        work.mkdir(parents=True, exist_ok=True)
        pose = request.pose_track
        if pose is None:
            raise ValueError("PoseVideoRenderer requires request.pose_track.")
        width, height = pose.width, pose.height
        fps = pose.fps
        appearance = (
            request.extra.get("appearance_image")
            or self.appearance_image
            or None
        )
        # MimicMotion already fuses long clips; send the full track in one job.
        if self.backend == "mimic":
            plate = work / "plate.mp4"
            _render_chunk(
                pose.joints,
                plate,
                width=width,
                height=height,
                fps=fps,
                backend=self.backend,
                appearance_image=appearance,
                settings=self.settings,
            )
            chunks = [(plate, 0, pose.frame_count)]
        else:
            chunks_ranges = list(_chunk_ranges(pose.frame_count, fps, CHUNK_SECONDS, OVERLAP_SECONDS))
            chunk_paths = []
            for ci, (start, end) in enumerate(chunks_ranges):
                chunk_path = work / f"chunk-{ci:03d}.mp4"
                _render_chunk(
                    pose.joints[start:end],
                    chunk_path,
                    width=width,
                    height=height,
                    fps=fps,
                    backend=self.backend,
                    appearance_image=appearance,
                    settings=self.settings,
                )
                chunk_paths.append((chunk_path, start, end))
            plate = work / "plate.mp4"
            _stitch_chunks(chunk_paths, plate, fps=fps, width=width, height=height, overlap=OVERLAP_SECONDS)
            chunks = chunk_paths
        if request.audio_path and Path(request.audio_path).is_file():
            from expressive_avatars.tts import mux_audio_onto_video

            muxed = work / "plate-audio.mp4"
            mux_audio_onto_video(plate, Path(request.audio_path), muxed)
            plate = muxed
        return RenderResult(
            plate=plate,
            audio_path=request.audio_path,
            backend=f"pose_video:{self.backend}",
            meta={"chunks": len(chunks), "frames": pose.frame_count},
        )


def _chunk_ranges(frame_count: int, fps: float, chunk_s: float, overlap_s: float) -> list[tuple[int, int]]:
    if frame_count <= 0:
        return [(0, 0)]
    chunk = max(1, int(round(chunk_s * fps)))
    overlap = max(0, int(round(overlap_s * fps)))
    step = max(1, chunk - overlap)
    ranges = []
    start = 0
    while start < frame_count:
        end = min(frame_count, start + chunk)
        ranges.append((start, end))
        if end >= frame_count:
            break
        start += step
    return ranges


def _render_chunk(
    joints: list[np.ndarray],
    dest: Path,
    *,
    width: int,
    height: int,
    fps: float,
    backend: str,
    appearance_image=None,
    settings=None,
) -> None:
    """Render one chunk. Non-synthetic backends fall back to synthetic until adapters exist."""
    if backend != "synthetic":
        adapter = _try_backend(backend)
        if adapter is not None:
            adapter(
                joints,
                dest,
                width=width,
                height=height,
                fps=fps,
                appearance_image=appearance_image,
                settings=settings,
            )
            return
    _render_synthetic_chunk(joints, dest, width=width, height=height, fps=fps)


def _try_backend(name: str):
    """Optional adapters live in renderers.backends (e.g. render_mimic)."""
    try:
        from expressive_avatars.renderers import backends
    except ImportError:
        return None
    return getattr(backends, f"render_{name}", None)


def _render_synthetic_chunk(
    joints: list[np.ndarray],
    dest: Path,
    *,
    width: int,
    height: int,
    fps: float,
) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for PoseVideoRenderer.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for i, pose in enumerate(joints):
            frame = _draw_posed_avatar(pose, width, height, t=i / max(fps, 1e-6))
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
        process.wait()
    if process.returncode != 0 or not dest.is_file():
        raise RuntimeError("ffmpeg could not write a pose chunk.")


def _draw_posed_avatar(pose: np.ndarray, width: int, height: int, *, t: float) -> np.ndarray:
    """Green-screen stand-in whose arms follow the planned skeleton."""
    image = Image.new("RGB", (width, height), GREEN)
    d = ImageDraw.Draw(image)
    # Body from hips to shoulders.
    def pt(i):
        return (float(pose[i, 0]), float(pose[i, 1]))

    neck = pt(1)
    r_sh, l_sh = pt(2), pt(5)
    r_hip, l_hip = pt(8), pt(11)
    # Torso.
    torso = [l_sh, r_sh, r_hip, l_hip]
    d.polygon(torso, fill=SHIRT)
    # Head.
    nose = pt(0)
    head_r = max(18, int(0.035 * height))
    d.ellipse((nose[0] - head_r, nose[1] - head_r * 1.2, nose[0] + head_r, nose[1] + head_r * 0.9), fill=SKIN)
    d.pieslice(
        (nose[0] - head_r, nose[1] - head_r * 1.35, nose[0] + head_r, nose[1] + head_r * 0.2),
        180, 360, fill=HAIR,
    )
    # Mouth opens with a simple speech envelope.
    mouth = 3 + 8 * (0.5 + 0.5 * math.sin(2 * math.pi * 3.0 * t))
    d.ellipse((nose[0] - 10, nose[1] + 12 - mouth / 2, nose[0] + 10, nose[1] + 12 + mouth / 2), fill=(120, 52, 52))
    # Arms.
    for a, b, c in ((2, 3, 4), (5, 6, 7)):
        d.line([pt(a), pt(b)], fill=SHIRT, width=max(10, int(0.02 * height)))
        d.line([pt(b), pt(c)], fill=SHIRT, width=max(10, int(0.02 * height)))
        wx, wy = pt(c)
        d.ellipse((wx - 10, wy - 10, wx + 10, wy + 10), fill=SKIN)
    return np.asarray(image, dtype=np.uint8)


def _stitch_chunks(
    chunks: list[tuple[Path, int, int]],
    dest: Path,
    *,
    fps: float,
    width: int,
    height: int,
    overlap: float,
) -> None:
    """Concatenate chunks; crossfade across overlap by dropping overlapped head frames."""
    if not chunks:
        raise RuntimeError("No pose chunks to stitch.")
    if len(chunks) == 1:
        shutil.copyfile(chunks[0][0], dest)
        return
    # Simple concat demuxer after trimming overlapped heads (except the first chunk).
    overlap_frames = max(0, int(round(overlap * fps)))
    trimmed = []
    work = dest.parent
    for i, (path, _start, _end) in enumerate(chunks):
        if i == 0 or overlap_frames == 0:
            trimmed.append(path)
            continue
        out = work / f"trim-{i:03d}.mp4"
        # Drop the first overlap_frames of this chunk.
        start_t = overlap_frames / fps
        completed = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{start_t:.3f}", "-i", str(path), "-c", "copy", str(out)],
            capture_output=True, check=False,
        )
        trimmed.append(out if completed.returncode == 0 and out.is_file() else path)
    listing = work / "chunks.txt"
    listing.write_text("".join(f"file '{p.resolve()}'\n" for p in trimmed))
    completed = subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", str(fps),
            str(dest),
        ],
        capture_output=True, check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(detail or "ffmpeg could not stitch pose chunks.")
