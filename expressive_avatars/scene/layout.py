"""Decide where the board text, the props, and the pointer line go, given where the avatar is.

HeyGen places the avatar wherever its photo framing puts it, so the board cannot be laid out
ahead of time. This module measures where the avatar actually stands in the rendered plate,
finds the free board space on each side, and puts the text on the side the avatar is pointing
toward. Props go on the other side, or under the text when that side is too narrow. Everything
here is plain geometry, so it is tested without rendering any video.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from expressive_avatars.scene.board import TextBlock
from expressive_avatars.scene.props import PROP_ASPECT

Rect = tuple[int, int, int, int]  # x, y, width, height


@dataclass
class Footprint:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2

    def as_rect(self) -> Rect:
        return (self.x0, self.y0, self.x1 - self.x0, self.y1 - self.y0)


@dataclass
class Layout:
    side: str
    text_x: int
    text_y: int
    block: TextBlock
    prop_rects: list[Rect] = field(default_factory=list)
    connector: list[tuple[float, float]] | None = None
    overlap: float = 0.0
    warnings: list[str] = field(default_factory=list)


def avatar_footprint(
    alphas: list[np.ndarray], frame_width: int, frame_height: int, presence: float = 0.15
) -> Footprint | None:
    """Bounding box of everywhere the avatar stands in at least `presence` of the sampled frames.

    A raised arm that only appears for a moment is ignored. One that stays up is included, so
    the text never lands under it.
    """
    if not alphas:
        return None
    stack = np.stack([a > 0.5 for a in alphas]).mean(axis=0) >= presence
    if stack.sum() < 4:
        return None
    cols = np.where(stack.sum(axis=0) >= 2)[0]
    rows = np.where(stack.sum(axis=1) >= 2)[0]
    if cols.size == 0 or rows.size == 0:
        return None
    sh, sw = stack.shape
    return Footprint(
        int(cols[0] / sw * frame_width),
        int(rows[0] / sh * frame_height),
        int((cols[-1] + 1) / sw * frame_width),
        int((rows[-1] + 1) / sh * frame_height),
    )


def _overlap(rect: Rect, footprint: Footprint) -> float:
    x, y, w, h = rect
    ix = max(0, min(x + w, footprint.x1) - max(x, footprint.x0))
    iy = max(0, min(y + h, footprint.y1) - max(y, footprint.y0))
    return (ix * iy) / float(max(1, w * h))


def plan_layout(
    frame_width: int,
    frame_height: int,
    interior: tuple[int, int, int, int],
    footprint: Footprint | None,
    fingertip: tuple[float, float] | None,
    measure: Callable[[int, int], TextBlock],
    prop_kinds: list[str],
    prop_scales: list[float],
    prop_slots: list[str],
    connector: bool = False,
) -> Layout:
    """Place the text block and props. `fingertip` is in 0..1 frame coordinates."""
    W, H = frame_width, frame_height
    ix0, iy0, ix1, iy1 = interior
    pad = int(W * 0.025)
    gap = int(W * 0.03)
    warnings: list[str] = []
    if footprint is None:
        footprint = Footprint(int(W * 0.34), int(H * 0.10), int(W * 0.66), H)
        warnings.append("No avatar was found in the plate, so the board assumes a centered avatar.")

    tip = (fingertip[0] * W, fingertip[1] * H) if fingertip else None
    # Inflate the avatar box so chalk never sits under arms or hair.
    clear = max(gap, int(W * 0.045))
    safe = Footprint(
        max(ix0, footprint.x0 - clear),
        max(iy0, footprint.y0 - clear // 2),
        min(ix1, footprint.x1 + clear),
        min(iy1, footprint.y1 + clear // 2),
    )
    footprint = safe
    strips = {
        "left": (ix0 + pad, footprint.x0 - gap),
        "right": (footprint.x1 + gap, ix1 - pad),
    }
    width_of = {side: max(0, b - a) for side, (a, b) in strips.items()}
    # Prefer the roomier side. Only follow the fingertip when that side is wide enough.
    roomier = "left" if width_of["left"] >= width_of["right"] else "right"
    min_text_w = int(W * 0.18)
    if tip is not None:
        tip_side = "left" if tip[0] < footprint.center_x else "right"
        side = tip_side if width_of[tip_side] >= min_text_w else roomier
    else:
        side = roomier
    other = "right" if side == "left" else "left"

    # Honor a forced slot from the scene plan for the first prop only.
    if prop_slots and prop_slots[0] in ("left", "right") and prop_kinds:
        forced_other = prop_slots[0]
        if forced_other == side and width_of[side] >= 2 * int(W * 0.17):
            other = side  # explicitly share the strip with the text

    min_prop_w = int(W * 0.17)
    stack_props = bool(prop_kinds) and (other == side or width_of[other] < min_prop_w)

    text_strip = strips[side]
    text_w = width_of[side]
    if text_w < min_text_w:
        # No room beside the avatar. Use the strip anyway, but never wider than 40% of the board.
        warnings.append("The free board space on the pointing side is narrow, so the text may touch the avatar.")
        text_w = int(W * 0.30)
        text_strip = (ix0 + pad, ix0 + pad + text_w) if side == "left" else (ix1 - pad - text_w, ix1 - pad)

    board_h = iy1 - iy0 - 2 * pad
    text_max_h = int(board_h * (0.52 if stack_props else 0.92))
    block = measure(text_w, text_max_h)
    if not block.fits:
        warnings.append("The text is long for this space, so it was set in a smaller size.")

    # Keep titles high on the board so the avatar torso does not cover them.
    desired_center = tip[1] if tip is not None else (iy0 + iy1) * 0.32
    text_y = int(desired_center - block.height / 2)
    top_limit = iy0 + pad
    # Leave the lower third of the board clear of the avatar's chest/hips.
    bottom_limit = min(iy0 + pad + board_h - block.height, int(H * 0.48) - block.height)
    text_y = max(top_limit, min(text_y, max(top_limit, bottom_limit)))
    if stack_props:
        text_y = top_limit + int(board_h * 0.04)  # keep the top clear for the props below
    text_x = int(text_strip[0] + max(0, (text_strip[1] - text_strip[0] - block.width) / 2))
    # Nudge text farther from the avatar edge when the strip is wide enough.
    away = int(W * 0.012)
    if side == "left" and text_x + block.width + away < footprint.x0 - gap:
        text_x = max(text_strip[0], text_x - away)
    elif side == "right" and text_x - away > footprint.x1 + gap:
        text_x = min(text_strip[1] - block.width, text_x + away)

    layout = Layout(side, text_x, text_y, block, warnings=warnings)

    # ---- props ---------------------------------------------------------------------------
    if prop_kinds:
        if stack_props:
            region = (text_strip[0], text_y + block.height + gap // 2, text_strip[1], iy0 + pad + board_h)
        else:
            region = (strips[other][0], iy0 + pad, strips[other][1], iy0 + pad + board_h)
        rx0, ry0, rx1, ry1 = region
        region_w, region_h = rx1 - rx0, ry1 - ry0
        if region_w < int(W * 0.10) or region_h < int(H * 0.14):
            warnings.append("There was no room for the props, so they were left out.")
        else:
            count = len(prop_kinds)
            slot_h = (region_h - (count - 1) * gap // 2) / count
            max_w = min(region_w, int(W * 0.30))
            y_cursor = ry0
            heights = []
            sizes = []
            for kind, scale in zip(prop_kinds, prop_scales):
                width = min(max_w, int(slot_h * PROP_ASPECT[kind])) * scale
                width = int(min(width, region_w))
                sizes.append((width, int(width / PROP_ASPECT[kind])))
                heights.append(sizes[-1][1])
            total = sum(heights) + (count - 1) * (gap // 2)
            y_cursor = ry0 + max(0, (region_h - total) // 2)
            if not stack_props:
                y_cursor = max(ry0, min(ry0 + region_h - total, int(H * 0.52 - total / 2)))
            for (width, height) in sizes:
                x = rx0 + (region_w - width) // 2
                layout.prop_rects.append((x, int(y_cursor), width, height))
                y_cursor += height + gap // 2

    # ---- pointer line from the text to the fingertip -------------------------------------
    if connector and tip is not None:
        edge_x = text_x + block.width + 14 if side == "left" else text_x - 14
        # Leave from the edge that faces the avatar, level with the fingertip where the block allows,
        # so the line never crosses the text it points away from.
        start_y = min(max(tip[1], text_y + block.height * 0.15), text_y + block.height * 0.85)
        start = (float(edge_x), float(start_y))
        direction = (start[0] - tip[0], start[1] - tip[1])
        length = math.hypot(*direction)
        if length > 20:
            stop = 40.0  # stop short of the finger so the line does not cross the hand
            end = (tip[0] + direction[0] / length * stop, tip[1] + direction[1] / length * stop)
            # A fingertip in front of the chest sits inside the silhouette. The line is drawn on the
            # board behind the avatar, so end it at the silhouette edge, aimed at the hand.
            limit = footprint.x0 - 12 if side == "left" else footprint.x1 + 12
            outside = end[0] > limit if side == "left" else end[0] < limit
            if outside and abs(tip[0] - start[0]) > 1:
                u = (limit - start[0]) / (tip[0] - start[0])
                end = (limit, start[1] + u * (tip[1] - start[1]))
            if math.dist(start, end) > 90:
                mid = ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2 - H * 0.05)
                layout.connector = [_bezier(start, mid, end, i / 24) for i in range(25)]

    # ---- how much of what we placed sits on the avatar ------------------------------------
    rects = [(text_x, text_y, block.width, block.height)] + list(layout.prop_rects)
    layout.overlap = round(max(_overlap(rect, footprint) for rect in rects), 4)
    if layout.overlap > 0.02:
        warnings.append("Part of the board content sits behind the avatar.")
    return layout


def _bezier(a, b, c, t):
    u = 1 - t
    return (u * u * a[0] + 2 * u * t * b[0] + t * t * c[0], u * u * a[1] + 2 * u * t * b[1] + t * t * c[1])
