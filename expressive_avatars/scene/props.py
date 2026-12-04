"""Props that can sit beside the avatar: drawn in code, so there are no image files to license.

Each prop is a function of time. `render_prop(kind, width, t)` returns an RGBA array, so the
Newton's cradle actually swings and the ball actually bounces while the avatar talks. Shapes
are drawn at 2x and scaled down, which keeps the edges smooth.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ASSETS = Path(__file__).resolve().parent / "assets"
FONT_FILE = ASSETS / "PatrickHand-Regular.ttf"

_SS = 2  # supersampling factor

# Width divided by height for each prop. The layout step uses these to reserve space.
PROP_ASPECT = {
    "newtons_cradle": 1.25,
    "wrench": 1.3,
    "ball": 1.0,
    "book": 1.5,
    "vector_arrow": 2.4,
}

# Seconds the prop takes to settle into its motion after it appears.
CRADLE_PERIOD = 1.7
CRADLE_SWING_DEG = 19.0


def prop_size(kind: str, width: int) -> tuple[int, int]:
    return width, max(1, int(round(width / PROP_ASPECT[kind])))


def render_prop(kind: str, width: int, t: float = 0.0, label: str = "") -> np.ndarray:
    """RGBA uint8 array for `kind` at `width` pixels wide, `t` seconds after it appeared."""
    if kind not in PROP_ASPECT:
        raise ValueError(f"Unknown prop kind: {kind}")
    w, h = prop_size(kind, width)
    t = max(0.0, t)
    if kind == "newtons_cradle":
        image = _cradle(w, h, t)
    elif kind == "wrench":
        image = _wrench(w, h, t)
    elif kind == "ball":
        image = _ball(w, h, t)
    elif kind == "book":
        image = _book(w, h)
    else:
        image = _vector_arrow(w, h, t, label)
    return np.asarray(image.resize((w, h), Image.LANCZOS))


# ---- shared helpers -------------------------------------------------------------------------


def _canvas(w: int, h: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGBA", (w * _SS, h * _SS), (0, 0, 0, 0))
    return image, ImageDraw.Draw(image)


@lru_cache(maxsize=8)
def _font(size: int):
    try:
        return ImageFont.truetype(str(FONT_FILE), size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=16)
def _grain(h: int, w: int) -> np.ndarray:
    """Fixed chalk-dust noise in [0, 1], the same every frame so it does not shimmer."""
    rng = np.random.default_rng(7)
    fine = rng.random((h, w))
    coarse = np.asarray(
        Image.fromarray((rng.random((max(2, h // 6), max(2, w // 6))) * 255).astype(np.uint8)).resize(
            (w, h), Image.BILINEAR
        )
    ) / 255.0
    return np.clip(0.55 * fine + 0.45 * coarse, 0, 1)


@lru_cache(maxsize=32)
def _metal_ball(radius: int, tint: tuple[int, int, int]) -> Image.Image:
    """A shaded sphere: bright highlight up and left, dark rim, soft edge."""
    size = radius * 2 + 4
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2
    dist = np.hypot(xx - cx, yy - cy)
    hx, hy = cx - radius * 0.35, cy - radius * 0.38
    shade = np.clip(np.hypot(xx - hx, yy - hy) / (radius * 1.55), 0, 1) ** 0.85
    light = np.array([245, 247, 250], np.float32)
    dark = np.array(tint, np.float32)
    rgb = light * (1 - shade[..., None]) + dark * shade[..., None]
    rim = np.clip((dist - radius * 0.82) / (radius * 0.18), 0, 1)[..., None]
    rgb = rgb * (1 - 0.45 * rim)
    alpha = np.clip(radius + 0.5 - dist, 0, 1)
    out = np.dstack([rgb, alpha * 255]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


def _steel(mask: Image.Image, light=(228, 232, 238), dark=(104, 112, 124)) -> Image.Image:
    """Fill a mask with brushed-steel shading: light on top, dark underneath, darker rim."""
    w, h = mask.size
    gradient = np.linspace(0, 1, h, dtype=np.float32)[:, None] ** 1.2
    rgb = np.array(light, np.float32) * (1 - gradient[..., None]) + np.array(dark, np.float32) * gradient[..., None]
    rgb = np.broadcast_to(rgb, (h, w, 3)).copy()
    inner = np.asarray(mask.filter(ImageFilter.MinFilter(7)), np.float32) / 255.0
    rgb = rgb * (0.55 + 0.45 * inner[..., None])
    out = np.dstack([rgb, np.asarray(mask, np.float32)]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")


# ---- Newton's cradle ------------------------------------------------------------------------


def cradle_angles(t: float) -> tuple[float, float]:
    """(left ball angle, right ball angle) in degrees. Negative swings left.

    One ball swings out, hits the row, and the ball at the other end swings out. That is
    conservation of momentum, and it is the demonstration the lesson prompt asks for.
    """
    phase = 2 * math.pi * (t / CRADLE_PERIOD)
    swing = CRADLE_SWING_DEG * math.exp(-t / 14.0)
    left = -swing * max(0.0, math.cos(phase))
    right = swing * max(0.0, -math.cos(phase))
    return left, right


def _cradle(w: int, h: int, t: float) -> Image.Image:
    image, draw = _canvas(w, h)
    W, H = image.size
    frame_dark, frame_light = (88, 64, 46, 255), (140, 106, 76, 255)
    bar_y, bar_h = int(H * 0.07), int(H * 0.04)
    base_y = int(H * 0.93)
    # Wooden frame: two posts, a top bar, a base.
    for x in (int(W * 0.06), int(W * 0.94)):
        draw.rounded_rectangle((x - W * 0.012, bar_y, x + W * 0.012, base_y), radius=6, fill=frame_dark)
    draw.rounded_rectangle((W * 0.04, bar_y, W * 0.96, bar_y + bar_h), radius=8, fill=frame_light)
    draw.rounded_rectangle((W * 0.03, base_y, W * 0.97, base_y + H * 0.045), radius=8, fill=frame_dark)

    radius = int(W * 0.064)
    string_len = H * 0.58
    pivot_y = bar_y + bar_h
    left_angle, right_angle = cradle_angles(t)
    centers = []
    for i in range(5):
        px = W * 0.5 + (i - 2) * radius * 2
        angle = left_angle if i == 0 else right_angle if i == 4 else 0.0
        theta = math.radians(angle)
        bx = px + string_len * math.sin(theta)
        by = pivot_y + string_len * math.cos(theta)
        centers.append((px, pivot_y, bx, by))
    # Strings first, then balls, so the strings pass behind each ball.
    for px, py, bx, by in centers:
        draw.line((px, py, bx, by), fill=(205, 208, 214, 255), width=max(2, int(W * 0.004)))
    sprite = _metal_ball(radius, (96, 104, 118))
    for _px, _py, bx, by in centers:
        image.alpha_composite(sprite, (int(bx - sprite.width / 2), int(by - sprite.height / 2)))
    return image


# ---- Wrench ---------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _wrench_sprite(length: int) -> Image.Image:
    """An open-end wrench lying flat, steel shaded. Rotated per frame by the caller."""
    handle_h = int(length * 0.14)
    head_r = int(length * 0.15)
    pad = head_r + 4
    mask = Image.new("L", (length + pad * 2, head_r * 2 + 8), 0)
    d = ImageDraw.Draw(mask)
    cy = mask.height // 2
    x0, x1 = pad, pad + length
    d.rounded_rectangle((x0, cy - handle_h // 2, x1, cy + handle_h // 2), radius=handle_h // 2, fill=255)
    d.ellipse((x1 - head_r, cy - head_r, x1 + head_r, cy + head_r), fill=255)  # open-end head
    d.rectangle((x1 - head_r * 0.2, cy - head_r * 0.42, x1 + head_r * 1.2, cy + head_r * 0.42), fill=0)  # jaw
    d.ellipse((x0 - head_r * 0.85, cy - head_r * 0.85, x0 + head_r * 0.85, cy + head_r * 0.85), fill=255)  # ring head
    d.regular_polygon((x0, cy, head_r * 0.42), 6, rotation=0, fill=0)
    return _steel(mask)


def _wrench(w: int, h: int, t: float) -> Image.Image:
    image, _ = _canvas(w, h)
    W, H = image.size
    sprite = _wrench_sprite(int(W * 0.66))
    angle = 28 + 5 * math.sin(2 * math.pi * t / 2.6)  # a slow sway so it does not look pasted on
    rotated = sprite.rotate(angle, resample=Image.BICUBIC, expand=True)
    image.alpha_composite(rotated, ((W - rotated.width) // 2, (H - rotated.height) // 2))
    return image


# ---- Ball -----------------------------------------------------------------------------------


def _ball(w: int, h: int, t: float) -> Image.Image:
    image, draw = _canvas(w, h)
    W, H = image.size
    radius = int(W * 0.2)
    floor = int(H * 0.88)
    bounce = abs(math.sin(math.pi * t / 0.9))
    height = bounce * H * 0.42
    cy = floor - radius - height
    shadow = Image.new("RGBA", image.size, (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow)
    spread = 1.0 - 0.35 * bounce
    sd.ellipse(
        (W / 2 - radius * spread, floor - radius * 0.18, W / 2 + radius * spread, floor + radius * 0.18),
        fill=(0, 0, 0, 120),
    )
    image.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(6)))
    sprite = _metal_ball(radius, (150, 38, 34))
    image.alpha_composite(sprite, (int(W / 2 - sprite.width / 2), int(cy - sprite.height / 2)))
    return image


# ---- Book -----------------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _book_image(w: int, h: int) -> Image.Image:
    image, draw = _canvas(w, h)
    W, H = image.size
    cover = (92, 54, 40, 255)
    page = (244, 238, 222, 255)
    page_edge = (210, 200, 178, 255)
    draw.polygon([(W * 0.04, H * 0.30), (W * 0.5, H * 0.40), (W * 0.5, H * 0.92), (W * 0.04, H * 0.82)], fill=cover)
    draw.polygon([(W * 0.96, H * 0.30), (W * 0.5, H * 0.40), (W * 0.5, H * 0.92), (W * 0.96, H * 0.82)], fill=cover)
    draw.polygon([(W * 0.07, H * 0.24), (W * 0.5, H * 0.34), (W * 0.5, H * 0.84), (W * 0.07, H * 0.74)], fill=page)
    draw.polygon([(W * 0.93, H * 0.24), (W * 0.5, H * 0.34), (W * 0.5, H * 0.84), (W * 0.93, H * 0.74)], fill=page)
    draw.line((W * 0.5, H * 0.34, W * 0.5, H * 0.84), fill=page_edge, width=int(W * 0.006))
    ink = (120, 110, 96, 255)
    for row in range(6):
        # Text lines follow the slope of each page's top edge.
        drop = row * 0.075
        draw.line((W * 0.12, H * (0.31 + drop), W * 0.45, H * (0.385 + drop)), fill=ink, width=int(W * 0.004))
        draw.line((W * 0.55, H * (0.385 + drop), W * 0.88, H * (0.31 + drop)), fill=ink, width=int(W * 0.004))
    return image


def _book(w: int, h: int) -> Image.Image:
    return _book_image(w, h).copy()


# ---- Vector arrow (a chalk drawing, so it gets the chalk grain) ------------------------------


def _vector_arrow(w: int, h: int, t: float, label: str) -> Image.Image:
    W, H = w * _SS, h * _SS
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    grow = min(1.0, t / 0.8)
    eased = 1 - (1 - grow) ** 3
    y = int(H * 0.62)
    x0 = int(W * 0.06)
    x1 = int(x0 + (W * 0.88) * max(eased, 0.001))
    thick = max(4, int(H * 0.07))
    d.line((x0, y, x1, y), fill=255, width=thick)
    head = int(H * 0.26)
    if eased > 0.15:
        d.polygon([(x1 + head * 0.6, y), (x1 - head * 0.5, y - head * 0.62), (x1 - head * 0.5, y + head * 0.62)], fill=255)
    if label:
        d.text((x0 + 4, int(H * 0.04)), label, font=_font(int(H * 0.40)), fill=255)
    alpha = np.asarray(mask, np.float32) / 255.0
    grain = _grain(H, W)
    alpha = alpha * (0.62 + 0.38 * grain) * (grain > 0.10)
    chalk = np.zeros((H, W, 4), np.uint8)
    chalk[..., :3] = (242, 242, 234)
    chalk[..., 3] = (alpha * 255).astype(np.uint8)
    return Image.fromarray(chalk, "RGBA").filter(ImageFilter.GaussianBlur(0.6))
