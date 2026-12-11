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

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import numpy as np
from PIL import Image, ImageFilter

from expressive_avatars.composite import CompositeError, _join, detect_fingertip, pointing_tip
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

# When each prop appears, as a share of the clip. The first one arrives while the title is
# being written. The second follows later so the two do not compete for attention.
_PROP_START = (0.22, 0.38)
_PROP_FADE_SECONDS = 0.5
_CONNECTOR_WINDOW = (0.10, 0.26)


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    fps_num: int = 25
    fps_den: int = 1
    audio_duration: float = 0.0

    @property
    def fps_int(self) -> int:
        return max(1, int(round(self.fps)))

    @property
    def target_duration(self) -> float:
        """Longer of video/audio so speech is never cut short."""
        return max(self.duration, self.audio_duration or 0.0)


def probe(path: Path) -> VideoInfo:
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,duration:format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=False,
    )
    try:
        data = json.loads(completed.stdout)
        streams = data.get("streams") or []
        video = next(s for s in streams if s.get("codec_type") == "video")
        audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
        num_s, den_s = (video.get("r_frame_rate") or "25/1").split("/")
        fps_num = int(num_s)
        fps_den = int(den_s) if int(den_s) else 1
        fps = float(fps_num) / float(fps_den)
        duration = float(video.get("duration") or data["format"]["duration"])
        audio_duration = float((audio or {}).get("duration") or 0.0)
        if not audio_duration:
            audio_duration = float(data.get("format", {}).get("duration") or 0.0)
    except (ValueError, KeyError, IndexError, ZeroDivisionError, StopIteration) as exc:
        raise CompositeError(f"ffprobe could not read {path.name}.") from exc
    width, height = int(video["width"]), int(video["height"])
    return VideoInfo(
        width - width % 2,
        height - height % 2,
        fps,
        duration,
        fps_num=fps_num,
        fps_den=fps_den,
        audio_duration=audio_duration,
    )


def read_frames(
    path: Path,
    width: int,
    height: int,
    fps: float,
    *,
    resample: bool = False,
) -> Iterator[np.ndarray]:
    """Decoded RGB frames of `path`, scaled to width x height.

    When `resample` is False (default) and the source already matches `fps`,
    frames are decoded without an fps= filter to avoid timing drift.
    """
    filters = [f"scale={width}:{height}"]
    if resample:
        filters.insert(0, f"fps={fps}")
    process = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-vf", ",".join(filters),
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
            connector=False,
        )
        self.sprites = boardmod.render_text_block(
            self.layout.block, title, highlight, self.layout.text_x, self.layout.text_y, W, H
        )
        self.props = [
            _Prop(p["kind"], p.get("label", ""), p.get("layer", "behind"), rect, _PROP_START[min(i, 1)])
            for i, (p, rect) in enumerate(zip(props, self.layout.prop_rects))
        ]
        self.connector = None  # chalk pointer lines removed from the product

        # Lighting shared by the avatar and the board.
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        radial = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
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
        out = out * (1.0 - alpha) + avatar * alpha

        for prop in self.props:
            if prop.layer == "front":
                self._draw_prop(out, prop, t, frac, duration)

        out = out * self.vignette + self.grain[index % len(self.grain)]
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
    for i, frame in enumerate(read_frames(plate, sw, sh, _SAMPLE_FPS, resample=True)):
        if i == 0:
            green = background_is_green(frame, patch=6)
        alphas.append(key_green(frame).alpha)
        if len(alphas) >= _MAX_SAMPLES:
            break
    return avatar_footprint(alphas, info.width, info.height), green


class LessonScene:
    """One persistent board for a continuous take. Steps become timed write-ons and highlights."""

    def __init__(
        self,
        info: VideoInfo,
        steps: list[dict],
        scene: dict | None,
        footprint,
        fingertip,
        timeline,
        quality: dict,
        fingertip_track: list[tuple[float, float] | None] | None = None,
    ):
        from expressive_avatars.timeline import LessonTimeline

        self.info = info
        self.timeline: LessonTimeline = timeline
        self.fingertip_track = fingertip_track or []
        self.quality = quality
        W, H = info.width, info.height
        self.board, interior = boardmod.make_board(W, H)

        # Union of all board lines for a single layout measurement.
        titles = []
        all_lines: list[str] = []
        all_props: list[dict] = []
        self.step_blocks: list[dict] = []
        for step in steps:
            index = step.get("index", 1)
            plan = step_scene(scene, index) or {}
            title = plan.get("title") or f"Step {index}"
            lines = plan.get("lines") or default_lines(step.get("text") or "") or [(step.get("text") or "")[:30]]
            titles.append(title)
            all_lines.extend(lines[:1])
            props = plan.get("props") or []
            all_props.extend(props)
            self.step_blocks.append(
                {
                    "index": index,
                    "title": title,
                    "lines": lines,
                    "highlight": plan.get("highlight", 0),
                    "props": props,
                    "connector": False,
                }
            )

        # Layout once using the widest step text block so later steps still fit clear of the avatar.
        primary = self.step_blocks[0] if self.step_blocks else {"title": "Lesson", "lines": [""], "props": []}
        widest = max(self.step_blocks, key=lambda b: len(" ".join(b["lines"])), default=primary)
        layout_props = primary["props"][:2]
        self.layout: Layout = plan_layout(
            W, H, interior, footprint, fingertip,
            measure=lambda mw, mh: boardmod.measure_text_block(
                widest["title"], widest["lines"], mw, mh, H
            ),
            prop_kinds=[p["kind"] for p in layout_props],
            prop_scales=[p.get("scale", 1.0) for p in layout_props],
            prop_slots=[p.get("slot", "auto") for p in layout_props],
            connector=False,
        )
        # Pre-render sprites per step; absolute times come from the timeline.
        self.step_sprites: dict[int, list] = {}
        self.step_props: dict[int, list[_Prop]] = {}
        self.step_targets: dict[int, tuple[float, float]] = {}
        for block in self.step_blocks:
            sprites = boardmod.render_text_block(
                boardmod.measure_text_block(block["title"], block["lines"], W // 2, H // 2, H),
                block["title"],
                block["highlight"],
                self.layout.text_x,
                self.layout.text_y,
                W,
                H,
            )
            self.step_sprites[block["index"]] = sprites
            # Target point for the active board line (normalized).
            self.step_targets[block["index"]] = (
                (self.layout.text_x + 40) / W,
                (self.layout.text_y + 60) / H,
            )
            props = []
            for i, (p, rect) in enumerate(zip(block["props"], self.layout.prop_rects)):
                props.append(
                    _Prop(p["kind"], p.get("label", ""), p.get("layer", "behind"), rect, _PROP_START[min(i, 1)])
                )
            self.step_props[block["index"]] = props

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        radial = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        self.vignette = (1.0 - 0.20 * np.clip(radial, 0, 1.4))[..., None].astype(np.float32)
        rng = np.random.default_rng(5)
        self.grain = [rng.normal(0, 1.6, (H, W, 1)).astype(np.float32) for _ in range(4)]
        small = Image.fromarray(self.board).resize((max(1, W // 8), max(1, H // 8)), Image.BOX).filter(
            ImageFilter.GaussianBlur(3)
        )
        self.board_blur = np.asarray(small.resize((W, H), Image.BILINEAR), np.float32)
        self.shadow_offset = (int(W * 0.012), int(H * 0.018))
        self.shadow_blur = H * 0.014

    def compose(self, index: int, frame: np.ndarray, fps: float, duration: float) -> np.ndarray:
        W, H = self.info.width, self.info.height
        t = index / max(fps, 1e-6)
        step_index = self.timeline.active_step_at(t)
        out = self.board.copy()

        # Only the active step's board text and props — never stack previous steps.
        block = next((b for b in self.step_blocks if b["index"] == step_index), None)
        if block is not None:
            write_events = [
                e for e in self.timeline.events_of("board_write") if e.step_index == step_index
            ]
            write_t = write_events[0].t if write_events else 0.0
            step_starts = [e.t for e in self.timeline.events_of("step_start") if e.step_index == step_index]
            step_t0 = step_starts[0] if step_starts else 0.0
            next_starts = [e.t for e in self.timeline.events_of("step_start") if e.t > step_t0]
            step_dur = (next_starts[0] if next_starts else duration) - step_t0
            local = max(0.0, t - write_t)
            window = min(1.0, max(0.55, step_dur * 0.35))
            if t >= write_t:
                for sprite in self.step_sprites.get(step_index) or []:
                    start = (sprite.start if hasattr(sprite, "start") else 0.0) * window
                    end = (sprite.end if hasattr(sprite, "end") else 1.0) * window
                    p = float(np.clip((local - start) / max(end - start, 1e-6), 0, 1))
                    if p <= 0:
                        continue
                    width = sprite.rgba.shape[1]
                    columns = np.clip((p * (width + 12) - np.arange(width)) / 12.0, 0, 1).astype(np.float32)
                    paste_rgba(out, sprite.rgba, sprite.x, sprite.y, 1.0, columns)

            frac = (t - step_t0) / max(step_dur, 1e-6)
            for prop in self.step_props.get(step_index) or []:
                if prop.layer == "behind":
                    self._draw_prop(out, prop, t - step_t0, frac, step_dur)

        keyed = key_green(frame)
        out = out.astype(np.float32)
        dx, dy = self.shadow_offset
        shadow = shadow_map(keyed.alpha, dx, dy, self.shadow_blur)
        out *= (1.0 - 0.55 * shadow)[..., None]
        soft = blurred_alpha(keyed.alpha, 5.0)
        avatar = light_wrap(keyed.rgb, keyed.alpha, soft, self.board_blur, 0.30)
        alpha = keyed.alpha[..., None]
        out = out * (1.0 - alpha) + avatar * alpha

        if block is not None:
            step_starts = [e.t for e in self.timeline.events_of("step_start") if e.step_index == step_index]
            step_t0 = step_starts[0] if step_starts else 0.0
            next_starts = [e.t for e in self.timeline.events_of("step_start") if e.t > step_t0]
            step_dur = (next_starts[0] if next_starts else duration) - step_t0
            frac = (t - step_t0) / max(step_dur, 1e-6)
            for prop in self.step_props.get(step_index) or []:
                if prop.layer == "front":
                    self._draw_prop(out, prop, t - step_t0, frac, step_dur)

        out = out * self.vignette + self.grain[index % len(self.grain)]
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


def track_fingertips(plate: Path, work: Path, *, fps: float = 5.0) -> list[tuple[float, float] | None]:
    """Per-sampled-frame index fingertip in normalized coordinates."""
    from expressive_avatars.composite import _hand_tips, _landmarker

    folder = work / "tips"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("tip-*.png"):
        old.unlink()
    probe_run = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(plate),
            "-vf", f"fps={fps},scale=640:-1",
            str(folder / "tip-%04d.png"),
        ],
        capture_output=True, check=False,
    )
    frames = sorted(folder.glob("tip-*.png"))
    if probe_run.returncode != 0 or not frames:
        return []
    try:
        landmarker = _landmarker()
    except (OSError, RuntimeError, ImportError):
        return []
    track: list[tuple[float, float] | None] = []
    try:
        import mediapipe as mp

        for frame in frames:
            image = mp.Image.create_from_file(str(frame))
            result = landmarker.detect(image)
            tips = _hand_tips(result)
            track.append(pointing_tip(tips) if tips else None)
    finally:
        landmarker.close()
    return track


def integrate_lesson(
    plates: list[Path],
    steps: list[dict],
    dest: Path,
    *,
    scene: dict | None = None,
    work: Path | None = None,
    fingertip_at: Callable = detect_fingertip,
    timeline=None,
) -> dict:
    """Composite plates onto the board and write `dest`.

    When a single continuous plate is provided (or `timeline` is set), uses LessonScene
    with one persistent board. Multiple plates still work for backward compatibility.
    """
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise CompositeError("ffmpeg and ffprobe are required to build the lesson video.")
    folder = work or dest.parent / f"{dest.stem}-build"
    folder.mkdir(parents=True, exist_ok=True)

    # Continuous single-take path.
    if len(plates) == 1 and (timeline is not None or len(steps) >= 1):
        return _integrate_continuous(
            plates[0], steps, dest, scene=scene, work=folder, fingertip_at=fingertip_at, timeline=timeline
        )

    clips: list[Path] = []
    placed: list[dict] = []
    reports: list[dict] = []
    for position, (plate, step) in enumerate(zip(plates, steps)):
        started = time.monotonic()
        info = probe(plate)
        fingertip = fingertip_at(plate, folder)
        footprint, green = _find_avatar(plate, info)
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
    _join(clips, dest)
    return {"placed": placed, "quality": reports}


def _integrate_continuous(
    plate: Path,
    steps: list[dict],
    dest: Path,
    *,
    scene: dict | None,
    work: Path,
    fingertip_at: Callable,
    timeline,
) -> dict:
    from expressive_avatars.timeline import build_timeline, force_align_words

    started = time.monotonic()
    info = probe(plate)
    # Always re-time from the real plate. Provisional timelines from word-count
    # estimates (e.g. 44s) drift badly when HeyGen returns a shorter take (~32s).
    script = " ".join(s.get("speech") or s.get("text") or "" for s in steps)
    words = force_align_words(script, plate, duration=info.target_duration)
    timeline = build_timeline(
        steps, duration=info.target_duration, words=words, script_text=script, scene=scene
    )
    fingertip = fingertip_at(plate, work)
    track = track_fingertips(plate, work, fps=min(5.0, info.fps))
    footprint, green = _find_avatar(plate, info)
    quality = {"spill_samples": []}
    lesson = LessonScene(info, steps, scene, footprint, fingertip, timeline, quality, fingertip_track=track)
    _write_clip(plate, dest, lesson, info)
    warnings = list(lesson.layout.warnings)
    if not green:
        warnings.append("The plate background is not green, so the avatar may not be cut out cleanly.")
    spill = quality.pop("spill_samples")
    report = {
        "index": 0,
        "side": lesson.layout.side,
        "fingertip_found": fingertip is not None or any(track),
        "avatar_found": footprint is not None,
        "overlap": lesson.layout.overlap,
        "edge_spill": round(float(np.mean(spill)) if spill else 0.0, 4),
        "warnings": warnings,
        "flagged": bool(warnings) and (not green or footprint is None or lesson.layout.overlap > 0.02),
        "render_seconds": round(time.monotonic() - started, 1),
        "continuous": True,
        "timeline": timeline.to_dict(),
    }
    return {"placed": [{"index": s.get("index", i + 1), "fingertip": fingertip} for i, s in enumerate(steps)], "quality": [report]}


def _write_clip(plate: Path, dest: Path, scene_step: StepScene, info: VideoInfo) -> None:
    """Composite frames and mux plate audio. Pads video to audio length; never uses -shortest."""
    log = dest.with_suffix(".log")
    fps = info.fps if info.fps > 0 else 25.0
    target = info.target_duration
    expected = max(1, int(round(target * fps)))
    with log.open("wb") as errors:
        writer = subprocess.Popen(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{info.width}x{info.height}",
                "-r", f"{info.fps_num}/{info.fps_den}",
                "-i", "-",
                "-i", str(plate),
                "-map", "0:v", "-map", "1:a?",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
                "-fps_mode", "cfr",
                "-c:a", "aac",
                "-af", "asetpts=PTS-STARTPTS",
                "-t", f"{target:.3f}",
                "-movflags", "+faststart",
                str(dest),
            ],
            stdin=subprocess.PIPE, stderr=errors,
        )
        try:
            count = 0
            last = None
            # Avoid fps= resample when the plate already matches the rational rate.
            for i, frame in enumerate(read_frames(plate, info.width, info.height, fps, resample=False)):
                composed = scene_step.compose(i, frame, fps, target)
                writer.stdin.write(composed.tobytes())
                last = composed
                count += 1
            # Pad with cloned last frame if audio is longer than video.
            while count < expected and last is not None:
                writer.stdin.write(last.tobytes())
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
