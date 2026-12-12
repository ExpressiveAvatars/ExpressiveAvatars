"""The classroom board: slate surface, wooden frame, chalk tray, and chalk-style text.

The old blackboard was a flat green rectangle with the default font. This one has a worn slate
surface with faint eraser smudges, a wooden frame and a tray, and handwriting drawn with a chalk
grain. Text is built as small sprites so the renderer can write it on a line at a time, in step
with the avatar's speech.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from expressive_avatars.scene.props import FONT_FILE

CHALK_WHITE = (243, 243, 236)
CHALK_YELLOW = (247, 221, 122)

# Share of the clip (0 to 1) in which the writing happens. Speech starts right away, so the
# title appears first and the lines follow while the avatar is still talking.
TITLE_WINDOW = (0.04, 0.16)
LINES_WINDOW = (0.15, 0.62)


@dataclass
class TextSprite:
    rgba: np.ndarray  # (h, w, 4) uint8
    x: int
    y: int
    start: float  # fraction of the clip when this sprite starts to appear
    end: float  # fraction of the clip when it is fully written


@lru_cache(maxsize=2)
def grain_field(width: int, height: int) -> np.ndarray:
    """Full-frame chalk-dust noise in [0, 1]. Fixed seed, so text does not shimmer between frames."""
    rng = np.random.default_rng(11)
    fine = rng.random((height, width), dtype=np.float32)
    coarse = np.asarray(
        Image.fromarray((rng.random((max(2, height // 5), max(2, width // 5))) * 255).astype(np.uint8)).resize(
            (width, height), Image.BILINEAR
        ),
        np.float32,
    ) / 255.0
    return np.clip(0.6 * fine + 0.4 * coarse, 0, 1)


@lru_cache(maxsize=24)
def _font(size: int):
    try:
        return ImageFont.truetype(str(FONT_FILE), size)
    except OSError:
        return ImageFont.load_default(size=size)


# ---- the board itself -----------------------------------------------------------------------


def make_board(width: int, height: int, seed: int = 3) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return the board as an (h, w, 3) uint8 array and its writable area (x0, y0, x1, y1)."""
    rng = np.random.default_rng(seed)
    frame = max(14, int(height * 0.03))
    tray = max(18, int(height * 0.05))
    ix0, iy0, ix1, iy1 = frame, frame, width - frame, height - frame - tray

    # Slate: lighter at the top left, darker toward the bottom right, with mottled tone.
    yy, xx = np.ogrid[0:height, 0:width]
    light = 1.12 - 0.30 * ((xx.astype(np.float32) / width) * 0.55 + (yy.astype(np.float32) / height) * 0.45)
    base = np.array([24, 52, 45], np.float32)
    board = base[None, None, :] * light[..., None]
    mottle = np.asarray(
        Image.fromarray((rng.random((height // 24 + 2, width // 24 + 2)) * 255).astype(np.uint8)).resize(
            (width, height), Image.BICUBIC
        ),
        np.float32,
    )
    board += ((mottle - 127.5) / 127.5 * 5.0)[..., None]
    board += rng.normal(0, 2.0, (height, width, 1)).astype(np.float32)

    # Eraser smudges: wide, faint, mostly horizontal streaks.
    smudge = Image.new("L", (width, height), 0)
    sd = ImageDraw.Draw(smudge)
    for _ in range(46):
        cx, cy = rng.uniform(ix0, ix1), rng.uniform(iy0, iy1)
        length = rng.uniform(0.10, 0.34) * width
        tilt = rng.uniform(-0.12, 0.12)
        sd.line(
            (cx - length / 2, cy - length / 2 * tilt, cx + length / 2, cy + length / 2 * tilt),
            fill=int(rng.uniform(5, 15)),
            width=int(rng.uniform(0.02, 0.06) * height),
        )
    smudge = np.asarray(smudge.filter(ImageFilter.GaussianBlur(height * 0.012)), np.float32)
    board += (smudge[..., None] / 255.0) * np.array([190, 205, 198], np.float32) * 1.6

    out = np.clip(board, 0, 255).astype(np.uint8)
    image = Image.fromarray(out, "RGB")
    _draw_frame(image, frame, tray, rng)
    return np.asarray(image).copy(), (ix0, iy0, ix1, iy1)


def _draw_frame(image: Image.Image, frame: int, tray: int, rng: np.random.Generator) -> None:
    width, height = image.size
    draw = ImageDraw.Draw(image)
    wood = Image.new("RGB", (width, height), (118, 80, 48))
    wd = ImageDraw.Draw(wood)
    for _ in range(420):  # long grain lines
        y = int(rng.uniform(0, height))
        shade = int(rng.uniform(-16, 12))
        wd.line((0, y, width, y + int(rng.uniform(-6, 6))), fill=(118 + shade, 80 + shade, 48 + shade), width=int(rng.uniform(1, 3)))
    mask = Image.new("L", (width, height), 255)
    md = ImageDraw.Draw(mask)
    md.rectangle((frame, frame, width - frame, height - frame - tray), fill=0)
    image.paste(wood, (0, 0), mask)
    # Bevel: a dark line inside the frame and a light line on its outer edge.
    draw.rectangle((frame - 2, frame - 2, width - frame + 1, height - frame - tray + 1), outline=(52, 34, 20), width=3)
    draw.rectangle((0, 0, width - 1, height - 1), outline=(168, 124, 84), width=3)
    # Chalk tray: a shelf under the board with a shadow line, chalk sticks, and an eraser.
    ty0 = height - frame - tray
    draw.rectangle((frame // 2, ty0, width - frame // 2, height - frame // 2), fill=(96, 64, 38))
    draw.line((frame // 2, ty0 + 2, width - frame // 2, ty0 + 2), fill=(40, 26, 16), width=4)
    for i, (x, color) in enumerate(((0.12, CHALK_WHITE), (0.14, CHALK_YELLOW), (0.165, CHALK_WHITE))):
        cx = int(width * x)
        cy = ty0 + int(tray * 0.45) + i * 2
        draw.rounded_rectangle((cx, cy, cx + int(width * 0.028), cy + max(5, tray // 5)), radius=3, fill=color)
    ex = int(width * 0.78)
    draw.rounded_rectangle((ex, ty0 + int(tray * 0.2), ex + int(width * 0.07), ty0 + int(tray * 0.8)), radius=4, fill=(52, 52, 56))
    draw.rounded_rectangle((ex, ty0 + int(tray * 0.5), ex + int(width * 0.07), ty0 + int(tray * 0.8)), radius=4, fill=(176, 158, 120))


# ---- text -----------------------------------------------------------------------------------


@dataclass
class TextBlock:
    scale: float
    width: int
    height: int
    title_size: int
    body_size: int
    wrapped: list[list[str]]  # wrapped sub-lines for each board line
    fits: bool


def measure_text_block(
    title: str, lines: list[str], max_w: int, max_h: int, frame_height: int
) -> TextBlock:
    """Find the largest font scale at which the title and lines fit in max_w by max_h."""
    probe = ImageDraw.Draw(Image.new("L", (4, 4)))
    result = None
    for scale in (1.0, 0.9, 0.8, 0.7, 0.62, 0.55, 0.48):
        title_size = max(18, int(frame_height * 0.078 * scale))
        body_size = max(16, int(frame_height * 0.062 * scale))
        body_font = _font(body_size)
        wrapped = [_wrap(line, body_font, probe, max_w) for line in lines]
        title_w = probe.textlength(title, font=_font(title_size))
        body_w = max((probe.textlength(sub, font=body_font) for group in wrapped for sub in group), default=0)
        count = sum(len(group) for group in wrapped)
        height = int(title_size * 1.5 + count * body_size * 1.28 + (len(lines) - 1) * body_size * 0.22)
        width = int(max(title_w, body_w)) + 12
        result = TextBlock(scale, width, height, title_size, body_size, wrapped, width <= max_w and height <= max_h)
        if result.fits:
            return result
    return result  # smallest size, flagged as not fitting


def _wrap(text: str, font, draw: ImageDraw.ImageDraw, max_w: int) -> list[str]:
    words = text.split()
    rows: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if current and draw.textlength(trial, font=font) > max_w:
            rows.append(current)
            current = word
        else:
            current = trial
    if current:
        rows.append(current)
    return rows or [""]


def render_text_block(
    block: TextBlock,
    title: str,
    highlight: int,
    x: int,
    y: int,
    frame_width: int,
    frame_height: int,
) -> list[TextSprite]:
    """Draw the title and each line as chalk sprites at (x, y), with write-on timing."""
    grain = grain_field(frame_width, frame_height)
    sprites: list[TextSprite] = []
    title_font = _font(block.title_size)
    probe = ImageDraw.Draw(Image.new("L", (4, 4)))
    title_w = int(probe.textlength(title, font=title_font)) + 8
    sprites.append(
        _chalk_sprite(
            title, title_font, CHALK_YELLOW, x, y, grain, TITLE_WINDOW[0], TITLE_WINDOW[1],
            underline=True, min_width=title_w,
        )
    )
    body_font = _font(block.body_size)
    top = y + int(block.title_size * 1.5)
    total = max(1, sum(len(sub) for group in block.wrapped for sub in group))
    span = LINES_WINDOW[1] - LINES_WINDOW[0]
    spent = 0
    for index, group in enumerate(block.wrapped):
        color = CHALK_YELLOW if index == highlight else CHALK_WHITE
        for sub in group:
            start = LINES_WINDOW[0] + span * spent / total
            spent += len(sub)
            end = LINES_WINDOW[0] + span * spent / total
            sprites.append(_chalk_sprite(sub, body_font, color, x, top, grain, start, max(end, start + 0.04)))
            top += int(block.body_size * 1.28)
        top += int(block.body_size * 0.22)
    return sprites


def _chalk_sprite(
    text: str,
    font,
    color: tuple[int, int, int],
    x: int,
    y: int,
    grain: np.ndarray,
    start: float,
    end: float,
    *,
    underline: bool = False,
    min_width: int = 0,
) -> TextSprite:
    probe = ImageDraw.Draw(Image.new("L", (4, 4)))
    left, top, right, bottom = probe.textbbox((0, 0), text, font=font)
    pad = 6
    width = max(right + pad * 2, min_width + pad * 2)
    height = bottom + pad * 2 + (10 if underline else 0)
    mask = Image.new("L", (width, height), 0)
    d = ImageDraw.Draw(mask)
    d.text((pad, pad), text, font=font, fill=255)
    if underline:  # a slightly wavy chalk underline
        uy = bottom + pad + 6
        points = [(pad + i * 8, uy + math.sin(i * 0.7) * 1.5) for i in range(max(2, (width - pad * 2) // 8))]
        d.line(points, fill=255, width=max(2, font.size // 16))
    soft = mask.filter(ImageFilter.GaussianBlur(0.7))
    halo = mask.filter(ImageFilter.GaussianBlur(3.5))
    alpha = np.asarray(soft, np.float32) / 255.0
    dust = np.asarray(halo, np.float32) / 255.0 * 0.16
    gy, gx = max(0, y), max(0, x)
    patch = grain[gy : gy + height, gx : gx + width]
    if patch.shape != alpha.shape:  # near the frame edge: pad with plain noise
        padded = np.full(alpha.shape, 0.7, np.float32)
        padded[: patch.shape[0], : patch.shape[1]] = patch
        patch = padded
    chalky = alpha * (0.60 + 0.40 * patch) * (patch > 0.07) + dust * patch
    rgba = np.zeros((height, width, 4), np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = np.clip(chalky * 255, 0, 255).astype(np.uint8)
    return TextSprite(rgba, x - pad, y - pad, start, end)


# ---- chalk lines (the pointer between the text and the fingertip) ---------------------------


def chalk_path(
    points: list[tuple[float, float]],
    progress: float,
    frame_width: int,
    frame_height: int,
    *,
    width_px: int = 5,
) -> tuple[np.ndarray, int, int] | None:
    """A chalk line along `points`, drawn up to `progress` (0 to 1). Returns (rgba, x, y)."""
    if progress <= 0 or len(points) < 2:
        return None
    lengths = [math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)]
    target = sum(lengths) * min(1.0, progress)
    drawn = [points[0]]
    covered = 0.0
    for i, seg in enumerate(lengths):
        if covered + seg <= target:
            drawn.append(points[i + 1])
            covered += seg
        else:
            frac = (target - covered) / seg if seg else 0
            a, b = points[i], points[i + 1]
            drawn.append((a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac))
            break
    pad = 24
    xs, ys = [p[0] for p in drawn], [p[1] for p in drawn]
    x0, y0 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
    x1, y1 = min(frame_width, int(max(xs)) + pad), min(frame_height, int(max(ys)) + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(mask)
    local = [(px - x0, py - y0) for px, py in drawn]
    d.line(local, fill=255, width=width_px, joint="curve")
    if progress >= 0.98 and len(local) >= 2:  # arrowhead once the line has arrived
        (ax, ay), (bx, by) = local[-2], local[-1]
        angle = math.atan2(by - ay, bx - ax)
        for side in (-1, 1):
            tip = (bx - math.cos(angle + side * 0.5) * 22, by - math.sin(angle + side * 0.5) * 22)
            d.line((bx, by, tip[0], tip[1]), fill=255, width=width_px)
    grain = grain_field(frame_width, frame_height)[y0:y1, x0:x1]
    alpha = np.asarray(mask.filter(ImageFilter.GaussianBlur(0.7)), np.float32) / 255.0
    alpha = alpha * (0.62 + 0.38 * grain) * (grain > 0.08)
    rgba = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    rgba[..., :3] = CHALK_WHITE
    rgba[..., 3] = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    return rgba, x0, y0
