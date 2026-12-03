"""Write each step on the blackboard in chalk while the avatar's hand is raised.

The MVP drew each step's line on a fresh board before the plate started, so the
text was simply there. Here the board fills in like a real lesson:

- Every plate is tracked frame by frame. A local hand tracker finds the raised
  index fingertip, and a green-screen mask finds where the avatar's body is.
- The lines go in one column on the side of the body the hand points to, close to
  the body, and earlier steps stay on the board.
- Each line is revealed character by character with a chalk texture and a little
  dust at the writing point. Writing advances only while the hand is up, so the
  text appears as the avatar gestures and pauses when the hand drops. When no hand
  is found, it is written at an even pace across the plate instead.
- Equations found in a step (``p = mv``, ``E = mc^2``) are typeset as math and
  written on their own line, instead of plain text.

All of this happens after the HeyGen render, so it adds no render cost.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Callable

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from expressive_avatars.composite import HEIGHT, WIDTH, CompositeError, _hand_tips, _join, _landmarker, pointing_tip
from expressive_avatars.scripting import find_equations

BOARD_COLOR = (22, 51, 44)
FRAME_COLOR = (215, 199, 161)
CHALK = (244, 241, 230)
HEADING_CHALK = (243, 226, 186)

# Hand tracking samples per second of plate.
TRACK_FPS = 8
# A fingertip within this share of frame height of the highest one counts as raised.
RAISED_BAND = 0.18
# Writing that would take less than this is written at an even pace instead.
MIN_WRITING_SECONDS = 0.8
# Even pace: start shortly after the plate begins, finish before it ends.
LEAD_SECONDS = 0.3
FINISH_SHARE = 0.85

# Board layout, in 1920x1080 pixels.
MARGIN = 80
TOP = 110
BODY_GAP = 50
MIN_COLUMN = 460
MAX_COLUMN = 900
STEP_GAP = 46

# Fonts tried in order. CHALK_FONT in the environment wins. The rest are common
# handwriting faces, then matplotlib's bundled DejaVu Sans, which is always there.
_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/ChalkboardSE.ttc",
    "/System/Library/Fonts/Supplemental/Chalkduster.ttf",
    "C:/Windows/Fonts/segoepr.ttf",
    "C:/Windows/Fonts/Inkfree.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


# ---------------------------------------------------------------- tracking


@dataclass
class HandTrack:
    """What the hand and body do across one plate.

    samples: (seconds, highest index fingertip or None), normalized to the frame.
    body: normalized left, top, right, bottom of everything that is not green screen.
    """

    samples: list[tuple[float, tuple[float, float] | None]] = field(default_factory=list)
    body: tuple[float, float, float, float] | None = None
    sample_seconds: float = 1.0 / TRACK_FPS
    # Body pose landmarks per sample (MediaPipe index -> normalized x, y), when found.
    poses: list[tuple[float, dict[int, tuple[float, float]] | None]] = field(default_factory=list)

    def found_poses(self) -> list[tuple[float, dict[int, tuple[float, float]]]]:
        return [(time, pose) for time, pose in self.poses if pose]

    def median_pose(self) -> dict[int, tuple[float, float]] | None:
        found = [pose for _, pose in self.found_poses()]
        if len(found) < max(1, len(self.poses) // 3):
            return None
        keys = set.intersection(*(set(pose) for pose in found))
        return {
            key: tuple(median(pose[key][axis] if axis < len(pose[key]) else 1.0 for pose in found) for axis in range(3))
            for key in keys
        }

    def landmark_at(self, index: int, t: float) -> tuple[float, float] | None:
        """One landmark at time t, interpolated between samples and lightly smoothed."""
        found = [(time, pose[index]) for time, pose in self.found_poses() if index in pose]
        if not found:
            return None
        window = [(time, point) for time, point in found if abs(time - t) <= 0.3] or [min(found, key=lambda item: abs(item[0] - t))]
        weights = [1.0 / (0.05 + abs(time - t)) for time, _ in window]
        total = sum(weights)
        return (
            sum(w * point[0] for w, (_, point) in zip(weights, window)) / total,
            sum(w * point[1] for w, (_, point) in zip(weights, window)) / total,
        )

    def tips(self) -> list[tuple[float, float]]:
        return [tip for _, tip in self.samples if tip is not None]

    def point(self) -> tuple[float, float] | None:
        """Where the raised hand usually is. None when no hand was found."""
        return pointing_tip(self.tips())

    def raised(self) -> list[bool]:
        """Per sample: is the hand up? One-sample dropouts inside a raise are closed."""
        tips = self.tips()
        if not tips:
            return [False] * len(self.samples)
        level = min(tip[1] for tip in tips) + RAISED_BAND
        flags = [tip is not None and tip[1] <= level for _, tip in self.samples]
        closed = list(flags)
        for index in range(1, len(flags) - 1):
            if not flags[index] and flags[index - 1] and flags[index + 1]:
                closed[index] = True
        return closed


def track_hand(video_path: Path, work: Path | None = None) -> HandTrack | None:
    """Fingertip per sampled frame plus the avatar's silhouette. None without ffmpeg."""
    if shutil.which("ffmpeg") is None:
        return None
    folder = (work or video_path.parent / f"{video_path.stem}-frames") / f"track-{video_path.stem}"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("f-*.png"):
        old.unlink()
    extracted = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-vf", f"fps={TRACK_FPS},scale=640:-1", str(folder / "f-%04d.png")],
        capture_output=True,
        check=False,
    )
    frames = sorted(folder.glob("f-*.png"))
    if extracted.returncode != 0 or not frames:
        return None
    track = HandTrack(body=_silhouette(frames))
    try:
        landmarker = _landmarker()
    except (OSError, RuntimeError, ImportError):
        landmarker = None
    try:
        from expressive_avatars.arm import landmarks_from, pose_landmarker

        poser = pose_landmarker()
    except (OSError, RuntimeError, ImportError):
        poser = None
    try:
        import mediapipe as mp
    except ImportError:
        landmarker = poser = None
    try:
        for index, frame in enumerate(frames):
            tip = None
            image = mp.Image.create_from_file(str(frame)) if (landmarker or poser) else None
            if landmarker is not None:
                found = _hand_tips(landmarker.detect(image))
                if found:
                    tip = min(found, key=lambda point: point[1])
            track.samples.append((index / TRACK_FPS, tip))
            track.poses.append((index / TRACK_FPS, landmarks_from(poser.detect(image)) if poser else None))
    finally:
        if landmarker is not None:
            landmarker.close()
        if poser is not None:
            poser.close()
    return track


def _silhouette(frames: list[Path]) -> tuple[float, float, float, float] | None:
    """Union box of the not-green pixels, ignoring rows and columns with only stray pixels."""
    try:
        import numpy as np
    except ImportError:
        return None
    union = None
    for frame in frames[:: max(1, len(frames) // 12)]:
        pixels = np.asarray(Image.open(frame).convert("RGB")).astype(int)
        red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
        subject = ~((green > 120) & (green > red + 50) & (green > blue + 50))
        union = subject if union is None else (union | subject)
    if union is None:
        return None
    height, width = union.shape
    cols = np.where(union.sum(axis=0) > height * 0.02)[0]
    rows = np.where(union.sum(axis=1) > width * 0.02)[0]
    if cols.size == 0 or rows.size == 0:
        return None
    return (float(cols[0] / width), float(rows[0] / height), float((cols[-1] + 1) / width), float((rows[-1] + 1) / height))


# ---------------------------------------------------------------- timing


def writing_schedule(track: HandTrack | None, duration: float) -> Callable[[float], float]:
    """Share of the step written by time t, from 0 to 1.

    With a hand track, writing advances only during samples where the hand is raised.
    Otherwise, or when the hand is up for too short a time, it runs at an even pace.
    """
    duration = max(duration, 0.1)
    flags = track.raised() if track else []
    step = track.sample_seconds if track else 0.0
    raised_seconds = sum(flags) * step
    if raised_seconds < MIN_WRITING_SECONDS:
        start = min(LEAD_SECONDS, duration * 0.1)
        end = max(start + 0.1, duration * FINISH_SHARE)

        def even(t: float) -> float:
            return max(0.0, min(1.0, (t - start) / (end - start)))

        return even

    times = [time for time, _ in track.samples]

    def gated(t: float) -> float:
        done = 0.0
        for time, up in zip(times, flags):
            if not up or t <= time:
                continue
            done += min(step, t - time)
        return max(0.0, min(1.0, done / raised_seconds))

    return gated


# ---------------------------------------------------------------- layout


@dataclass
class Unit:
    """One piece revealed in order: a character, or a whole equation."""

    box: tuple[int, int, int, int]
    weight: float
    # This piece's own ink, the size of box, for tracing pen strokes. None for spaces.
    mask: Image.Image | None = None


@dataclass
class StepBoard:
    index: int
    layer: Image.Image
    units: list[Unit]

    @property
    def total(self) -> float:
        return sum(unit.weight for unit in self.units) or 1.0


def chalk_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [os.getenv("CHALK_FONT", "")] + list(_FONT_CANDIDATES) + [_matplotlib_font()]
    for path in candidates:
        if path and Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


def _matplotlib_font() -> str:
    try:
        import matplotlib

        return str(Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf")
    except ImportError:
        return ""


def to_mathtext(equation: str) -> str:
    """Plain-text equation to matplotlib mathtext: powers, subscripts, products, simple fractions."""
    text = equation.strip()
    text = re.sub(r"\^\(([^()]+)\)", r"^{\1}", text)
    text = re.sub(r"\^([A-Za-z0-9.]+)", r"^{\1}", text)
    text = re.sub(r"_([A-Za-z0-9]+)", r"_{\1}", text)
    text = re.sub(r"\(([^()]+)\)\s*/\s*\(([^()]+)\)", r"\\frac{\1}{\2}", text)
    text = re.sub(r"([A-Za-z0-9.{}^_]+)\s*/\s*([A-Za-z0-9.{}^_]+)", r"\\frac{\1}{\2}", text)
    text = re.sub(r"\((\\frac\{[^{}]+\}\{[^{}]+\})\)", r"\1", text)
    text = text.replace("*", r" \cdot ")
    return f"${text}$"


def render_equation(equation: str, size: int, color: tuple[int, int, int] = CHALK) -> Image.Image | None:
    """Typeset equation as a transparent image. None when matplotlib cannot parse it."""
    try:
        import io

        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import rc_context
        from matplotlib.font_manager import FontProperties
        from matplotlib.mathtext import math_to_image
    except ImportError:
        return None
    buffer = io.BytesIO()
    hex_color = "#{:02x}{:02x}{:02x}".format(*color)
    try:
        with rc_context({"mathtext.fontset": "cm", "savefig.transparent": True}):
            math_to_image(to_mathtext(equation), buffer, prop=FontProperties(size=size), dpi=72, format="png", color=hex_color)
    except (ValueError, RuntimeError):
        return None
    buffer.seek(0)
    image = Image.open(buffer).convert("RGBA")
    box = image.getbbox()
    return image.crop(box) if box else None


def split_equations(text: str) -> tuple[str, list[str]]:
    """The step's words without its equations, and the equations to typeset."""
    equations = find_equations(text or "")
    words = text or ""
    for equation in equations:
        words = words.replace(equation, " ")
    words = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s+", " ", words)).strip(" ,;:-")
    words = re.sub(r"\b(is|equals|as|and|so|then|where)\s*[:,]?$", "", words, flags=re.IGNORECASE).strip(" ,;:-")
    return words[:1].upper() + words[1:], equations


def column_bounds(tracks: list[HandTrack | None]) -> tuple[int, int]:
    """Left and right edge of the writing column: beside the avatar's body, on its pointing side."""
    bodies = [track.body for track in tracks if track and track.body]
    points = [point for point in (track.point() for track in tracks if track) if point]
    if bodies:
        body_left = min(body[0] for body in bodies) * WIDTH
        body_right = max(body[2] for body in bodies) * WIDTH
    elif points:
        hand = median(point[0] for point in points) * WIDTH
        body_left, body_right = hand - 60, hand + 60
    else:
        return MARGIN, MARGIN + MAX_COLUMN
    left_room = (MARGIN, int(body_left - BODY_GAP))
    right_room = (int(body_right + BODY_GAP), WIDTH - MARGIN)
    center = (body_left + body_right) / 2
    if points:
        hand = median(point[0] for point in points) * WIDTH
        preferred = left_room if hand <= center else right_room
    else:
        preferred = left_room if left_room[1] - left_room[0] >= right_room[1] - right_room[0] else right_room
    other = right_room if preferred is left_room else left_room
    chosen = preferred if preferred[1] - preferred[0] >= MIN_COLUMN else other
    if chosen[1] - chosen[0] < MIN_COLUMN:
        chosen = max(left_room, right_room, key=lambda room: room[1] - room[0])
    left, right = chosen
    if right - left > MAX_COLUMN:
        # Hug the body: the column sits next to the avatar, not at the far edge.
        if chosen is left_room:
            left = right - MAX_COLUMN
        else:
            right = left + MAX_COLUMN
    return max(MARGIN, left), min(WIDTH - MARGIN, right)


def layout_steps(
    steps: list[dict],
    bounds: tuple[int, int],
    *,
    seed: int = 7,
    top: int = TOP,
    bottom: int = HEIGHT - MARGIN,
    short_heading: bool = False,
) -> list[StepBoard]:
    """Chalk layers for every step, stacked in one column, shrinking the text until it fits.

    top and bottom limit the column vertically (the arm's reach). short_heading writes
    "1." instead of "Step 1", which is quicker to write by hand.
    """
    scale = 1.0
    while True:
        boards, end = _layout_at(steps, bounds, scale, seed, top, short_heading)
        if end <= bottom or scale < 0.4:
            break
        scale *= 0.88
    if (bounds[0] + bounds[1]) / 2 < WIDTH / 2:
        # Column left of the avatar: slide the block right so it ends beside the body.
        widest = max((unit.box[2] for board in boards for unit in board.units), default=bounds[1])
        shift = max(0, bounds[1] - widest)
        if shift:
            boards = [_shifted(board, shift) for board in boards]
    return boards


def _shifted(board: StepBoard, dx: int) -> StepBoard:
    layer = Image.new("RGBA", board.layer.size, (0, 0, 0, 0))
    layer.alpha_composite(board.layer.crop((0, 0, WIDTH - dx, HEIGHT)), (dx, 0))
    units = [Unit((x0 + dx, y0, x1 + dx, y1), unit.weight, unit.mask) for unit in board.units for x0, y0, x1, y1 in [unit.box]]
    return StepBoard(board.index, layer, units)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and draw.textlength(trial, font=font) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


def _layout_at(
    steps: list[dict], bounds: tuple[int, int], scale: float, seed: int, top: int, short_heading: bool
) -> tuple[list[StepBoard], int]:
    left, right = bounds
    width = right - left
    heading_font = chalk_font(max(18, int(46 * scale)))
    body_font = chalk_font(max(18, int(58 * scale)))
    equation_size = max(18, int(86 * scale))
    rng = random.Random(seed)
    boards = []
    for step in steps:
        layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        units: list[Unit] = []
        words, equations = split_equations(step.get("text") or "")
        number = step.get("index", len(boards) + 1)
        if short_heading:
            # "1. Momentum" on one line: quicker to write, and it leaves more room.
            wrapped = _wrap(draw, words, body_font, width - int(draw.textlength(f"{number}. ", font=body_font)))
            wrapped = [f"{number}. {wrapped[0]}" if wrapped else f"{number}."] + wrapped[1:]
            lines = [(line, body_font, CHALK) for line in wrapped]
        else:
            lines = [(f"Step {number}", heading_font, HEADING_CHALK)]
            lines += [(line, body_font, CHALK) for line in _wrap(draw, words, body_font, width)]
        for text, font, color in lines:
            line_height = _line_height(font)
            _write_line(draw, units, text, font, color, (left, top), line_height, rng)
            top += line_height + int(10 * scale)
        for equation in equations:
            image = render_equation(equation, equation_size)
            if image is None:
                line_height = _line_height(body_font)
                _write_line(draw, units, equation, body_font, CHALK, (left + 30, top), line_height, rng)
                top += line_height + int(10 * scale)
                continue
            if image.width > width - 30:
                ratio = (width - 30) / image.width
                image = image.resize((max(1, int(image.width * ratio)), max(1, int(image.height * ratio))))
            x = left + 30
            layer.alpha_composite(image, (x, top + 6))
            ink = Image.new("L", (image.width, image.height + 12), 0)
            ink.paste(image.getchannel("A"), (0, 6))
            units.append(Unit((x, top, x + image.width, top + image.height + 12), image.width * 0.8, ink))
            top += image.height + int(22 * scale)
        boards.append(StepBoard(step.get("index", len(boards) + 1), _chalky(layer, seed + len(boards)), units))
        top += int(STEP_GAP * scale)
    return boards, top


def _line_height(font) -> int:
    ascent, descent = font.getmetrics() if hasattr(font, "getmetrics") else (font.size, 0)
    return ascent + descent


def _write_line(draw, units: list[Unit], text: str, font, color, origin: tuple[int, int], line_height: int, rng: random.Random) -> None:
    """Draw a line with a slight hand-written wobble and record one unit per character."""
    x0, y0 = origin
    offset = 0.0
    for index, char in enumerate(text):
        advance = draw.textlength(text[: index + 1], font=font) - draw.textlength(text[:index], font=font)
        x = x0 + offset
        box = (int(x), y0 - 6, int(x + advance) + 2, y0 + line_height + 6)
        mask = None
        if char.strip():
            wobble = rng.uniform(-1.5, 1.5)
            draw.text((x, y0 + wobble), char, font=font, fill=color + (255,))
            weight = max(advance, 4.0)
            # Wide enough for glyphs that overhang their advance (italics, chalk flourishes).
            pad = int(advance * 0.5) + 6
            box = (box[0] - pad, box[1], box[2] + pad, box[3])
            mask = Image.new("L", (box[2] - box[0], box[3] - box[1]), 0)
            ImageDraw.Draw(mask).text((x - box[0], y0 + wobble - box[1]), char, font=font, fill=255)
        else:
            weight = advance * 0.4
        units.append(Unit(box, weight, mask))
        offset += advance


def _chalky(layer: Image.Image, seed: int) -> Image.Image:
    """Grainy, slightly soft strokes, like chalk on slate."""
    alpha = layer.getchannel("A").filter(ImageFilter.GaussianBlur(0.7))
    grain = Image.effect_noise(layer.size, 70).point(lambda value: 120 + value * 135 // 255)
    alpha = Image.composite(grain, Image.new("L", layer.size, 0), alpha)
    alpha = Image.eval(alpha, lambda value: min(255, int(value * 1.15)))
    softened = layer.copy()
    softened.putalpha(alpha)
    return softened


def blank_board(seed: int = 3) -> Image.Image:
    """Slate green with faint eraser smudges and a wooden frame."""
    rng = random.Random(seed)
    board = Image.new("RGBA", (WIDTH, HEIGHT), BOARD_COLOR + (255,))
    smudge = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(smudge)
    for _ in range(14):
        x, y = rng.randint(0, WIDTH), rng.randint(0, HEIGHT)
        w, h = rng.randint(160, 520), rng.randint(60, 200)
        draw.ellipse((x - w, y - h, x + w, y + h), fill=(255, 255, 255, rng.randint(4, 10)))
    board.alpha_composite(smudge.filter(ImageFilter.GaussianBlur(40)))
    noise = Image.effect_noise((WIDTH, HEIGHT), 18).point(lambda value: max(0, value - 128) // 6)
    board.alpha_composite(Image.merge("RGBA", (noise, noise, noise, noise)))
    ImageDraw.Draw(board).rectangle((20, 20, WIDTH - 20, HEIGHT - 20), outline=FRAME_COLOR + (255,), width=12)
    return board


# ---------------------------------------------------------------- rendering


@dataclass
class _Reveal:
    """Tracks how much of each unit is on the board so only new chalk is drawn each frame."""

    board: StepBoard
    shown: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.shown = [0] * len(self.board.units)

    def advance(self, frame: Image.Image, base: Image.Image, share: float) -> tuple[int, int] | None:
        """Draw chalk up to this share of the step. Returns the writing point, or None when idle."""
        target = share * self.board.total
        done = 0.0
        head = None
        for index, unit in enumerate(self.board.units):
            x0, y0, x1, y1 = unit.box
            fraction = max(0.0, min(1.0, (target - done) / unit.weight)) if unit.weight else (1.0 if target >= done else 0.0)
            done += unit.weight
            width = int(round((x1 - x0) * fraction))
            if width > self.shown[index]:
                region = (x0, y0, x0 + width, y1)
                patch = base.crop(region)
                patch.alpha_composite(self.board.layer.crop(region))
                frame.paste(patch, region[:2])
                self.shown[index] = width
                head = (x0 + width, (y0 + y1) // 2)
            if target <= done:
                break
        return head


def _dust(frame: Image.Image, head: tuple[int, int], rng: random.Random) -> Image.Image:
    dusty = frame.copy()
    draw = ImageDraw.Draw(dusty)
    for _ in range(6):
        x = head[0] + rng.uniform(-6, 10)
        y = head[1] + rng.uniform(-18, 22)
        r = rng.uniform(0.8, 2.2)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=CHALK + (rng.randint(90, 200),))
    return dusty


def probe(video: Path) -> tuple[str, float]:
    """Frame rate (as ffmpeg writes it) and duration in seconds."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate:format=duration", "-of", "json", str(video)],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        info = json.loads(result.stdout or "{}")
        rate = info["streams"][0]["r_frame_rate"]
        duration = float(info["format"]["duration"])
    except (KeyError, IndexError, ValueError, json.JSONDecodeError) as exc:
        raise CompositeError(f"Could not read the plate {video.name}.") from exc
    if Fraction(rate) <= 0:
        rate = "25/1"
    return rate, duration


def render_step(plate: Path, base: Image.Image, board: StepBoard, track: HandTrack | None, dest: Path) -> float:
    """Key the plate over a board that fills in with chalk. Returns seconds spent writing."""
    rate, duration = probe(plate)
    fps = float(Fraction(rate))
    frames = int(duration * fps) + 2
    progress = writing_schedule(track, duration)
    rng = random.Random(board.index)
    reveal = _Reveal(board)
    current = base.copy()
    writing_frames = 0
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            [
                "ffmpeg", "-y",
                "-i", str(plate),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", rate, "-i", "pipe:0",
                "-filter_complex",
                "[0:v]scale=1920:1080,chromakey=0x00FF00:0.16:0.08[fg];[1:v]format=yuv444p[bg];[bg][fg]overlay=0:0:shortest=1[v]",
                "-map", "[v]", "-map", "0:a?",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
                str(dest),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=errors,
        )
        try:
            for index in range(frames):
                head = reveal.advance(current, base, progress(index / fps))
                shown = current
                if head is not None:
                    writing_frames += 1
                    shown = _dust(current, head, rng)
                process.stdin.write(shown.convert("RGB").tobytes())
        except BrokenPipeError:
            pass
        finally:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            process.wait()
        if process.returncode != 0 or not dest.is_file():
            errors.seek(0)
            detail = errors.read().decode("utf-8", errors="replace")[-500:]
            raise CompositeError(detail or "ffmpeg could not write the chalk lesson.")
    return round(writing_frames / fps, 2)


def finished_board(base: Image.Image, board: StepBoard) -> Image.Image:
    done = base.copy()
    done.alpha_composite(board.layer)
    return done


def assemble_chalk_lesson(
    plates: list[Path],
    steps: list[dict],
    dest: Path,
    *,
    work: Path | None = None,
    track_at: Callable[[Path, Path], HandTrack | None] = track_hand,
) -> dict:
    """Key each plate over a blackboard that the lesson is written on, step by step."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise CompositeError("ffmpeg and ffprobe are required to write the chalk lesson.")
    folder = work or dest.parent / f"{dest.stem}-build"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = list(zip(plates, steps))
    tracks = [track_at(plate, folder) for plate, _ in pairs]
    boards = layout_steps([step for _, step in pairs], column_bounds(tracks))
    base = blank_board()
    clips: list[Path] = []
    placed: list[dict] = []
    for index, ((plate, step), board, track) in enumerate(zip(pairs, boards, tracks)):
        clip = folder / f"chalk-{index}.mp4"
        seconds = render_step(plate, base, board, track, clip)
        clips.append(clip)
        placed.append(
            {
                "index": step.get("index", index + 1),
                "fingertip": track.point() if track else None,
                "writing_seconds": seconds,
                "paced_by_hand": bool(track and sum(track.raised()) * track.sample_seconds >= MIN_WRITING_SECONDS),
            }
        )
        base = finished_board(base, board)
    _join(clips, dest)
    return {"placed": placed}


def preview_board(steps: list[dict]) -> bytes:
    """The finished board as a PNG, for checking the layout without a render."""
    import io

    board = blank_board()
    for layer in layout_steps(steps, column_bounds([])):
        board.alpha_composite(layer.layer)
    buffer = io.BytesIO()
    board.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


__all__ = [
    "HandTrack",
    "assemble_chalk_lesson",
    "column_bounds",
    "layout_steps",
    "preview_board",
    "render_equation",
    "split_equations",
    "to_mathtext",
    "track_hand",
    "writing_schedule",
]
