"""Build the lesson video: avatar plates in, one composited video out.

For every lesson step this does the following:

1. Read the green-screen plate and find where the avatar stands (layout.avatar_footprint).
2. Ask layout.plan_layout where the board text, props, and pointer line can go without
   covering the avatar.
3. For every frame: draw the board, the props (some of them moving), the chalk text writing
   itself on, the pointer line; then key the avatar, add its shadow and edge light, and lay it
   over the board. A shared vignette and film grain finish the frame so the avatar and board
   read as one picture.
4. Write the frames to ffmpeg with the plate's own audio, then join the steps.

Frames move between ffmpeg and numpy as raw RGB bytes, so no frame is ever saved to disk.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image, ImageFilter

from expressive_avatars.composite import CompositeError, _join, detect_fingertip
from expressive_avatars.scene import board as boardmod
from expressive_avatars.scene.keying import (
    background_is_green,
    blurred_alpha,
    key_green,
    light_wrap,
    shadow_map,
    smoothstep,
)
from expressive_avatars.scene.layout import Layout, avatar_footprint, plan_layout
from expressive_avatars.scene.plan import default_lines, step_scene
from expressive_avatars.scene.props import prop_size, render_prop

_SAMPLE_WIDTH = 480  # frames used to find the avatar are shrunk to this width
_SAMPLE_FPS = 3
_MAX_SAMPLES = 24
_FFMPEG_THREADS = str(max(1, min(4, int(os.getenv("FFMPEG_THREADS", "2") or "2"))))

# When each prop appears, as a share of the clip. The first one arrives while the title is
# being written. The second follows later so the two do not compete for attention.
_PROP_START = (0.22, 0.38)
_PROP_FADE_SECONDS = 0.5
_CONNECTOR_WINDOW = (0.10, 0.26)


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: int
    duration: float


def probe(path: Path) -> VideoInfo:
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,r_frame_rate,duration:format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=False,
    )
    try:
        data = json.loads(completed.stdout)
        stream = data["streams"][0]
        num, den = (stream.get("r_frame_rate") or "25/1").split("/")
        fps = int(round(float(num) / float(den))) if float(den) else 25
        duration = float(stream.get("duration") or data["format"]["duration"])
    except (ValueError, KeyError, IndexError, ZeroDivisionError) as exc:
        raise CompositeError(f"ffprobe could not read {path.name}.") from exc
    width, height = int(stream["width"]), int(stream["height"])
    return VideoInfo(width - width % 2, height - height % 2, max(1, min(fps, 30)), duration)


def read_frames(path: Path, width: int, height: int, fps: int) -> Iterator[np.ndarray]:
    """Decoded RGB frames of `path`, scaled to width x height, at `fps`."""
    process = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-threads", _FFMPEG_THREADS, "-i", str(path),
            "-vf", f"fps={fps},scale={width}:{height}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    )
    size = width * height * 3
    try:
        while True:
            raw = process.stdout.read(size)
            if len(raw) < size:
                break
            yield np.frombuffer(raw, np.uint8).reshape(height, width, 3)
    finally:
        process.stdout.close()
        process.wait()


def paste_rgba(dst: np.ndarray, sprite: np.ndarray, x: int, y: int, opacity: float = 1.0, column_alpha=None) -> None:
    """Alpha-blend an RGBA sprite onto dst in place, clipped to the frame."""
    h, w = sprite.shape[:2]
    dx0, dy0 = max(0, x), max(0, y)
    dx1, dy1 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if dx1 <= dx0 or dy1 <= dy0:
        return
    part = sprite[dy0 - y : dy1 - y, dx0 - x : dx1 - x]
    alpha = part[..., 3:4].astype(np.float32) / 255.0 * opacity
    if column_alpha is not None:
        alpha = alpha * column_alpha[dx0 - x : dx1 - x][None, :, None]
    region = dst[dy0:dy1, dx0:dx1].astype(np.float32)
    blended = region * (1.0 - alpha) + part[..., :3].astype(np.float32) * alpha
    dst[dy0:dy1, dx0:dx1] = np.clip(blended, 0, 255).astype(dst.dtype)


@dataclass
class _Prop:
    kind: str
    label: str
    layer: str
    rect: tuple[int, int, int, int]
    start: float  # fraction of the clip


class StepScene:
    """Everything drawn for one lesson step, prepared once and reused for every frame."""

    def __init__(self, info: VideoInfo, step: dict, plan_step: dict | None, footprint, fingertip, quality: dict):
        self.info = info
        W, H = info.width, info.height
        plan_step = plan_step or {}
        text = step.get("text") or ""
        title = plan_step.get("title") or f"Step {step.get('index', 1)}"
        lines = plan_step.get("lines") or default_lines(text) or [text[:30]]
        highlight = plan_step.get("highlight", -1)
        props = plan_step.get("props") or []

        self.board, interior = boardmod.make_board(W, H)
        self.layout: Layout = plan_layout(
            W, H, interior, footprint, fingertip,
            measure=lambda mw, mh: boardmod.measure_text_block(title, lines, mw, mh, H),
            prop_kinds=[p["kind"] for p in props],
            prop_scales=[p.get("scale", 1.0) for p in props],
            prop_slots=[p.get("slot", "auto") for p in props],
            connector=bool(plan_step.get("connector", True)),
        )
        self.sprites = boardmod.render_text_block(
            self.layout.block, title, highlight, self.layout.text_x, self.layout.text_y, W, H
        )
        self.props = [
            _Prop(p["kind"], p.get("label", ""), p.get("layer", "behind"), rect, _PROP_START[min(i, 1)])
            for i, (p, rect) in enumerate(zip(props, self.layout.prop_rects))
        ]
        self.connector = self.layout.connector

        # Lighting shared by the avatar and the board.
        yy, xx = np.ogrid[0:H, 0:W]
        radial = ((xx.astype(np.float32) - W / 2) / (W / 2)) ** 2 + ((yy.astype(np.float32) - H / 2) / (H / 2)) ** 2
        self.vignette = (1.0 - 0.20 * np.clip(radial, 0, 1.4))[..., None].astype(np.float32)
        rng = np.random.default_rng(5)
        self.grain = [rng.normal(0, 1.6, (H, W, 1)).astype(np.float32) for _ in range(4)]
        small = Image.fromarray(self.board).resize((max(1, W // 8), max(1, H // 8)), Image.BOX).filter(ImageFilter.GaussianBlur(3))
        self.board_blur = np.asarray(small.resize((W, H), Image.BILINEAR), np.float32)
        self.shadow_offset = (int(W * 0.012), int(H * 0.018))
        self.shadow_blur = H * 0.014
        self.quality = quality

    def compose(self, index: int, frame: np.ndarray, fps: int, duration: float) -> np.ndarray:
        W, H = self.info.width, self.info.height
        t = index / fps
        frac = t / max(duration, 1e-6)
        out = self.board.copy()

        for prop in self.props:
            if prop.layer == "behind":
                self._draw_prop(out, prop, t, frac, duration)
        if self.connector:
            progress = (frac - _CONNECTOR_WINDOW[0]) / (_CONNECTOR_WINDOW[1] - _CONNECTOR_WINDOW[0])
            drawn = boardmod.chalk_path(self.connector, float(np.clip(progress, 0, 1)), W, H)
            if drawn is not None:
                paste_rgba(out, drawn[0], drawn[1], drawn[2], 0.92)
        for sprite in self.sprites:
            p = float(np.clip((frac - sprite.start) / max(sprite.end - sprite.start, 1e-6), 0, 1))
            if p <= 0:
                continue
            width = sprite.rgba.shape[1]
            columns = np.clip((p * (width + 12) - np.arange(width)) / 12.0, 0, 1).astype(np.float32)
            paste_rgba(out, sprite.rgba, sprite.x, sprite.y, 1.0, columns)

        # Avatar: matte, shadow on the board, edge light, then over everything drawn so far.
        keyed = key_green(frame)
        out = out.astype(np.float32)
        dx, dy = self.shadow_offset
        shadow = shadow_map(keyed.alpha, dx, dy, self.shadow_blur)
        out *= (1.0 - 0.55 * shadow)[..., None]
        soft = blurred_alpha(keyed.alpha, 5.0)
        avatar = light_wrap(keyed.rgb, keyed.alpha, soft, self.board_blur, 0.30)
        alpha = keyed.alpha[..., None]
        out *= 1.0 - alpha
        out += avatar * alpha

        for prop in self.props:
            if prop.layer == "front":
                self._draw_prop(out, prop, t, frac, duration)

        out *= self.vignette
        out += self.grain[index % len(self.grain)]
        self.quality["spill_samples"].append(keyed.spill)
        return np.clip(out, 0, 255).astype(np.uint8)

    def _draw_prop(self, out: np.ndarray, prop: _Prop, t: float, frac: float, duration: float) -> None:
        since = t - prop.start * duration
        if since <= 0:
            return
        x, y, w, _h = prop.rect
        sprite = render_prop(prop.kind, w, since, prop.label)
        fade = float(smoothstep(0.0, 1.0, np.asarray(since / _PROP_FADE_SECONDS)))
        paste_rgba(out, sprite, x, y, fade)


def _find_avatar(plate: Path, info: VideoInfo) -> tuple[object, bool]:
    """Footprint of the avatar across the clip, and whether the background really is green."""
    sw = _SAMPLE_WIDTH
    sh = int(round(info.height * sw / info.width / 2)) * 2
    alphas = []
    green = True
    for i, frame in enumerate(read_frames(plate, sw, sh, _SAMPLE_FPS)):
        if i == 0:
            green = background_is_green(frame, patch=6)
        alphas.append(key_green(frame).alpha)
        if len(alphas) >= _MAX_SAMPLES:
            break
    return avatar_footprint(alphas, info.width, info.height), green


def integrate_lesson(
    plates: list[Path],
    steps: list[dict],
    dest: Path,
    *,
    scene: dict | None = None,
    work: Path | None = None,
    fingertip_at: Callable = detect_fingertip,
) -> dict:
    """Composite each plate over its own board and join the steps into `dest`.

    Same call shape as composite.assemble_lesson, plus `scene`, the validated plan from
    scene.plan. Returns {"placed": [...], "quality": [...]} where quality has one report per
    step: where things were placed, any layout warnings, and a flag when the step needs a look.
    """
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise CompositeError("ffmpeg and ffprobe are required to build the lesson video.")
    folder = work or dest.parent / f"{dest.stem}-build"
    folder.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    placed: list[dict] = []
    reports: list[dict] = []
    try:
        for position, (plate, step) in enumerate(zip(plates, steps)):
            started = time.monotonic()
            info = probe(plate)
            fingertip = fingertip_at(plate, folder)
            footprint, green = _find_avatar(plate, info)
            gc.collect()
            quality = {"spill_samples": []}
            index = step.get("index", position + 1)
            scene_step = StepScene(info, step, step_scene(scene, index), footprint, fingertip, quality)
            clip = folder / f"scene-{position}.mp4"
            _write_clip(plate, clip, scene_step, info)
            clips.append(clip)
            placed.append({"index": index, "fingertip": fingertip})

            warnings = list(scene_step.layout.warnings)
            if not green:
                warnings.append("The plate background is not green, so the avatar may not be cut out cleanly.")
            spill = quality.pop("spill_samples")
            reports.append(
                {
                    "index": index,
                    "side": scene_step.layout.side,
                    "fingertip_found": fingertip is not None,
                    "avatar_found": footprint is not None,
                    "overlap": scene_step.layout.overlap,
                    "edge_spill": round(float(np.mean(spill)) if spill else 0.0, 4),
                    "warnings": warnings,
                    "flagged": bool(warnings) and (not green or footprint is None or scene_step.layout.overlap > 0.02),
                    "render_seconds": round(time.monotonic() - started, 1),
                }
            )
            del scene_step
            gc.collect()
    finally:
        boardmod.grain_field.cache_clear()
    _join(clips, dest)
    return {"placed": placed, "quality": reports}


def _write_clip(plate: Path, dest: Path, scene_step: StepScene, info: VideoInfo) -> None:
    log = dest.with_suffix(".log")
    with log.open("wb") as errors:
        writer = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{info.width}x{info.height}", "-r", str(info.fps), "-i", "-",
                "-threads", _FFMPEG_THREADS, "-i", str(plate),
                "-map", "0:v", "-map", "1:a?",
                "-threads", _FFMPEG_THREADS, "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(dest),
            ],
            stdin=subprocess.PIPE, stderr=errors,
        )
        try:
            count = 0
            for i, frame in enumerate(read_frames(plate, info.width, info.height, info.fps)):
                writer.stdin.write(scene_step.compose(i, frame, info.fps, info.duration).tobytes())
                count += 1
            if count == 0:
                raise CompositeError("The plate had no frames to composite.")
        except BrokenPipeError:
            pass
        finally:
            try:
                writer.stdin.close()
            except BrokenPipeError:
                pass
            writer.wait()
    if writer.returncode != 0 or not dest.is_file():
        detail = log.read_bytes().decode("utf-8", errors="replace")[-500:]
        raise CompositeError(detail or "ffmpeg could not write the composited step.")
