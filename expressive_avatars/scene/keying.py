"""Green-screen keying with spill removal, plus the shadow and edge light that seat the avatar.

The old composite used ffmpeg's `chromakey` filter, which leaves a green fringe on hair and
fingers and gives hard edges. Here the matte comes from how much green exceeds red and blue.
Pixels on the edge are unmixed (the green background is subtracted back out) and any green
left in the avatar's colors is clamped. A soft shadow and a little board-colored light on the
avatar's edge then make it look like it is standing in front of the board.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

# Green dominance (g minus the larger of r and b) of a clean plate background. A plate that
# comes in lower than this is not a green screen, and `background_is_green` says so.
BACKGROUND_DOMINANCE = 0.92
_GREEN = np.array([0.0, 1.0, 0.0], np.float32)


@dataclass
class KeyedFrame:
    rgb: np.ndarray  # (h, w, 3) float32 in [0, 255], green spill removed
    alpha: np.ndarray  # (h, w) float32 in [0, 1]
    spill: float  # mean green dominance on the edge band before cleanup, for the quality report


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def background_is_green(frame: np.ndarray, patch: int = 10) -> bool:
    """True when the four corners look like a green screen. A plate with no green gets flagged."""
    h, w, _ = frame.shape
    corners = (
        frame[:patch, :patch],
        frame[:patch, w - patch :],
        frame[h - patch :, :patch],
        frame[h - patch :, w - patch :],
    )
    greens = 0
    for corner in corners:
        f = corner.reshape(-1, 3).astype(np.float32).mean(axis=0) / 255.0
        if f[1] - max(f[0], f[2]) > 0.5:
            greens += 1
    return greens >= 2  # the avatar may reach one or two corners, never all four


def key_green(frame: np.ndarray) -> KeyedFrame:
    """Matte and despill one RGB uint8 frame."""
    f = frame.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    dominance = g - np.maximum(r, b)

    # How much of each pixel is background, then how much is avatar.
    # Slightly tighter thresholds cut green fringe on hair and shoulders.
    raw = np.clip(1.0 - dominance / BACKGROUND_DOMINANCE, 0.0, 1.0)
    alpha = smoothstep(0.14, 0.88, raw)

    # Edge pixels are part green screen. Subtract the green back out to recover the avatar color.
    mixed = (raw < 0.98)[..., None]
    unmixed = (f - (1.0 - raw)[..., None] * _GREEN) / np.maximum(raw, 0.05)[..., None]
    fg = np.where(mixed, np.clip(unmixed, 0.0, 1.0), f)
    # Whatever green is left (hair, glasses, white clothes) is capped at the red/blue level.
    cap = np.maximum(fg[..., 0], fg[..., 2]) + 0.008
    fg[..., 1] = np.minimum(fg[..., 1], cap)
    # Second despill pass on near-edge pixels that still read green.
    edgeish = (alpha > 0.05) & (alpha < 0.98)
    spill_left = fg[..., 1] - np.maximum(fg[..., 0], fg[..., 2])
    fg[..., 1] = np.where(edgeish & (spill_left > 0.02), np.maximum(fg[..., 0], fg[..., 2]) + 0.01, fg[..., 1])

    # Pull the matte in and feather it so no bright rim is left around the avatar.
    matte = Image.fromarray((alpha * 255.0).astype(np.uint8), "L")
    matte = matte.filter(ImageFilter.MinFilter(5)).filter(ImageFilter.GaussianBlur(1.0))
    alpha = np.asarray(matte, np.float32) / 255.0

    edge = (alpha > 0.05) & (alpha < 0.95)
    spill = float(np.clip(dominance[edge], 0, 1).mean()) if edge.any() else 0.0
    return KeyedFrame(fg * 255.0, alpha, spill)


def _small(alpha: np.ndarray, scale: int) -> Image.Image:
    h, w = alpha.shape
    image = Image.fromarray((alpha * 255.0).astype(np.uint8), "L")
    return image.resize((max(1, w // scale), max(1, h // scale)), Image.BOX)


def blurred_alpha(alpha: np.ndarray, radius: float, scale: int = 4) -> np.ndarray:
    """The matte blurred by `radius` pixels, computed at 1/scale size and scaled back up."""
    h, w = alpha.shape
    small = _small(alpha, scale).filter(ImageFilter.GaussianBlur(radius / scale))
    return np.asarray(small.resize((w, h), Image.BILINEAR), np.float32) / 255.0


def shadow_map(alpha: np.ndarray, dx: int, dy: int, blur: float, scale: int = 4) -> np.ndarray:
    """A soft shadow of the avatar, moved by (dx, dy) pixels. Values in [0, 1]."""
    h, w = alpha.shape
    small = _small(alpha, scale).filter(ImageFilter.GaussianBlur(blur / scale))
    arr = np.asarray(small, np.float32) / 255.0
    sx, sy = int(round(dx / scale)), int(round(dy / scale))
    shifted = np.zeros_like(arr)
    src_y = slice(max(0, -sy), arr.shape[0] - max(0, sy))
    dst_y = slice(max(0, sy), arr.shape[0] - max(0, -sy))
    src_x = slice(max(0, -sx), arr.shape[1] - max(0, sx))
    dst_x = slice(max(0, sx), arr.shape[1] - max(0, -sx))
    shifted[dst_y, dst_x] = arr[src_y, src_x]
    return np.asarray(Image.fromarray((shifted * 255).astype(np.uint8), "L").resize((w, h), Image.BILINEAR), np.float32) / 255.0


def light_wrap(fg_rgb: np.ndarray, alpha: np.ndarray, soft_alpha: np.ndarray, board_blur: np.ndarray, amount: float) -> np.ndarray:
    """Tint the avatar's inner edge with the surrounding board color.

    `soft_alpha` is the matte blurred a few pixels. Where it is lower than the matte itself we
    are near an edge, so those pixels take a share of the board's color.
    """
    edge = np.clip(alpha - soft_alpha, 0.0, 1.0) * 2.0
    weight = (np.clip(edge, 0.0, 1.0) * amount)[..., None]
    return fg_rgb * (1.0 - weight) + board_blur * weight
