"""Turn rendered letters into pen strokes, and play them back over time.

Any font works: each character's ink is thinned to a one-pixel skeleton, and the
skeleton is walked like a pen would, continuing straight through joins and lifting
only when a line ends. Strokes within a character start nearest the pen's last
position, and characters are written in reading order.

A WritingPlan turns those strokes into a timeline: pen travels (lifted) and pen
draws (down), scaled to fit the time the step has. Reveal draws the strokes so far
into a mask, so the chalk appears exactly under the pen.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

_NEIGHBORS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)]


def skeleton(mask: np.ndarray) -> np.ndarray:
    """One-pixel-wide centerline of a boolean or 0-255 ink mask."""
    import cv2

    ink = (np.asarray(mask) > 96).astype(np.uint8) * 255
    if not ink.any():
        return np.zeros(ink.shape, dtype=bool)
    return cv2.ximgproc.thinning(ink) > 0


def stroke_width(mask: np.ndarray) -> float:
    """Typical width of the ink's lines, in pixels."""
    import cv2

    ink = (np.asarray(mask) > 96).astype(np.uint8)
    if not ink.any():
        return 2.0
    distance = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    centers = distance[skeleton(mask)]
    return float(max(2.0, 2.0 * np.median(centers))) if centers.size else 2.0


def trace(
    mask: np.ndarray, start: tuple[float, float] | None = None, min_points: int = 2, min_length: float = 4.0
) -> list[list[tuple[int, int]]]:
    """Pen strokes as lists of (x, y), in writing order. Fragments shorter than min_length are
    skipped: the finished character is filled in from its ink anyway."""
    bone = skeleton(mask)
    remaining = {(int(x), int(y)) for y, x in zip(*np.nonzero(bone))}
    strokes: list[list[tuple[int, int]]] = []
    pen = start
    while remaining:
        begin = _next_start(remaining, pen)
        stroke = [begin]
        remaining.discard(begin)
        direction = None
        current = begin
        while True:
            options = [(current[0] + dx, current[1] + dy) for dx, dy in _NEIGHBORS if (current[0] + dx, current[1] + dy) in remaining]
            if not options:
                break
            nxt = min(options, key=lambda point: _turn_cost(current, point, direction))
            direction = (nxt[0] - current[0], nxt[1] - current[1])
            remaining.discard(nxt)
            # Skeleton pixels touching this step are part of the same line, not a branch.
            for dx, dy in _NEIGHBORS:
                side = (current[0] + dx, current[1] + dy)
                if side in remaining and max(abs(side[0] - nxt[0]), abs(side[1] - nxt[1])) <= 1 and _is_spur(side, remaining):
                    remaining.discard(side)
            stroke.append(nxt)
            current = nxt
        if len(stroke) >= min_points and (_length(stroke) >= min_length or not strokes):
            strokes.append(_simplify(stroke))
        pen = stroke[-1]
    if not strokes:
        # A dot (or ink too small to thin): one tap at its center.
        ys, xs = np.nonzero(np.asarray(mask) > 96)
        if xs.size:
            cx, cy = int(xs.mean()), int(ys.mean())
            strokes.append([(cx, cy - 1), (cx, cy + 1)])
    return strokes


def _degree(point: tuple[int, int], pool: set) -> int:
    return sum((point[0] + dx, point[1] + dy) in pool for dx, dy in _NEIGHBORS)


def _is_spur(point: tuple[int, int], pool: set) -> bool:
    return _degree(point, pool) == 0


def _next_start(remaining: set, pen: tuple[float, float] | None) -> tuple[int, int]:
    """Prefer line ends. First stroke of a letter: top-left. Later: nearest the pen."""
    ends = [point for point in remaining if _degree(point, remaining) <= 1]
    pool = ends or list(remaining)
    if pen is None:
        return min(pool, key=lambda point: point[0] + point[1] * 0.6)
    return min(pool, key=lambda point: (point[0] - pen[0]) ** 2 + (point[1] - pen[1]) ** 2)


def _turn_cost(current, point, direction) -> float:
    step = (point[0] - current[0], point[1] - current[1])
    diagonal = 0.01 if step[0] and step[1] else 0.0
    if direction is None:
        return diagonal
    dot = step[0] * direction[0] + step[1] * direction[1]
    norm = math.hypot(*step) * math.hypot(*direction)
    return (1 - dot / norm) + diagonal


def _simplify(stroke: list[tuple[int, int]], every: int = 2) -> list[tuple[int, int]]:
    if len(stroke) <= 3:
        return stroke
    return stroke[::every] + ([stroke[-1]] if (len(stroke) - 1) % every else [])


def _length(points) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


# ---------------------------------------------------------------- timeline


@dataclass
class Segment:
    """Pen motion from start to end time: drawing along points, or travelling lifted."""

    start: float
    end: float
    points: list[tuple[float, float]]
    drawing: bool
    unit: int = -1
    cumulative: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        total = 0.0
        self.cumulative = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            total += math.dist(a, b)
            self.cumulative.append(total)

    @property
    def length(self) -> float:
        return self.cumulative[-1]

    def at(self, t: float) -> tuple[tuple[float, float], int]:
        """Pen position at t, and how many points of this segment are fully passed."""
        if self.end <= self.start or t >= self.end:
            return self.points[-1], len(self.points)
        share = max(0.0, (t - self.start) / (self.end - self.start))
        if not self.drawing:
            share = _ease(share)
        target = share * self.length
        index = max(1, bisect_right(self.cumulative, target))
        if index >= len(self.points):
            return self.points[-1], len(self.points)
        a, b = self.points[index - 1], self.points[index]
        piece = self.cumulative[index] - self.cumulative[index - 1]
        local = 0.0 if piece == 0 else (target - self.cumulative[index - 1]) / piece
        return (a[0] + (b[0] - a[0]) * local, a[1] + (b[1] - a[1]) * local), index


def _ease(share: float) -> float:
    return share * share * (3 - 2 * share)


# Relative speeds: the pen travels faster lifted than drawing, and every lift takes a moment.
TRAVEL_SPEEDUP = 2.5
LIFT_SECONDS = 0.04


@dataclass
class WritingPlan:
    """Every pen motion for one step, positioned in time."""

    segments: list[Segment]
    unit_ends: dict[int, float]

    @property
    def start(self) -> float:
        return self.segments[0].start if self.segments else 0.0

    @property
    def end(self) -> float:
        return self.segments[-1].end if self.segments else 0.0

    def pen(self, t: float) -> tuple[tuple[float, float], bool]:
        """Pen tip position at t and whether it is touching the board."""
        if not self.segments:
            return (0.0, 0.0), False
        starts = [segment.start for segment in self.segments]
        index = max(0, bisect_right(starts, t) - 1)
        segment = self.segments[index]
        point, _ = segment.at(t)
        return point, segment.drawing and segment.start <= t < segment.end


def plan_strokes(units: list[tuple[tuple[int, int], list[list[tuple[int, int]]]]], begin: float, end: float, start_pen=None) -> WritingPlan:
    """Lay units' strokes on a timeline from begin to end.

    units: (board offset, strokes in local coordinates) per unit, in writing order.
    """
    pieces: list[tuple[list[tuple[float, float]], bool, int]] = []
    pen = start_pen
    for number, (offset, strokes) in enumerate(units):
        for stroke in strokes:
            points = [(x + offset[0], y + offset[1]) for x, y in stroke]
            if pen is not None and math.dist(pen, points[0]) > 1.5:
                pieces.append(([pen, points[0]], False, number))
            pieces.append((points, True, number))
            pen = points[-1]
    if not pieces:
        return WritingPlan([], {})
    draw_length = sum(_length(points) for points, drawing, _ in pieces if drawing)
    travel_length = sum(_length(points) for points, drawing, _ in pieces if not drawing)
    lifts = sum(1 for _, drawing, _ in pieces if not drawing)
    effort = draw_length + travel_length / TRAVEL_SPEEDUP
    available = max(0.05, end - begin - lifts * LIFT_SECONDS)
    seconds_per_pixel = available / max(effort, 1.0)
    segments = []
    unit_ends: dict[int, float] = {}
    clock = begin
    for points, drawing, number in pieces:
        length = _length(points)
        duration = length * seconds_per_pixel * (1 if drawing else 1 / TRAVEL_SPEEDUP)
        if not drawing:
            duration += LIFT_SECONDS
        segments.append(Segment(clock, clock + duration, points, drawing, number))
        clock += duration
        if drawing:
            unit_ends[number] = clock
    return WritingPlan(segments, unit_ends)


class Reveal:
    """Chalk under the pen: strokes drawn so far, as a full-frame 0-255 mask."""

    def __init__(self, plan: WritingPlan, shape: tuple[int, int], width: float, units: list[tuple[tuple[int, int], np.ndarray | None]]):
        self.plan = plan
        self.mask = np.zeros(shape, dtype=np.uint8)
        self.width = max(2, int(round(width * 1.6)))
        self.units = units
        self.drawn = [0] * len(plan.segments)
        self.finished: set[int] = set()

    def advance(self, t: float) -> tuple[int, int, int, int] | None:
        """Draw everything the pen has covered by t. Returns the changed box, or None."""
        import cv2

        box = None
        for index, segment in enumerate(self.plan.segments):
            if segment.start > t:
                break
            if not segment.drawing:
                continue
            point, passed = segment.at(t)
            points = segment.points[:passed] + ([point] if passed < len(segment.points) else [])
            if len(points) - 1 <= self.drawn[index] and passed < len(segment.points):
                continue
            fresh = points[max(0, self.drawn[index] - 1):]
            if len(fresh) >= 2:
                polyline = np.array([[round(x), round(y)] for x, y in fresh], dtype=np.int32)
                cv2.polylines(self.mask, [polyline], False, 255, self.width, lineType=cv2.LINE_AA)
                box = _union(box, _bounds(polyline, self.width))
            elif len(fresh) == 1:
                x, y = round(fresh[0][0]), round(fresh[0][1])
                cv2.circle(self.mask, (x, y), self.width // 2, 255, -1)
                box = _union(box, (x - self.width, y - self.width, x + self.width, y + self.width))
            self.drawn[index] = len(points) - 1
        # A finished character shows all of its ink, including thick blobs the pen line missed.
        for number, ends in self.plan.unit_ends.items():
            if number in self.finished or ends > t:
                continue
            self.finished.add(number)
            offset, ink = self.units[number]
            if ink is None:
                continue
            h, w = ink.shape
            x0, y0 = offset
            region = self.mask[y0 : y0 + h, x0 : x0 + w]
            np.maximum(region, ink[: region.shape[0], : region.shape[1]], out=region)
            box = _union(box, (x0, y0, x0 + w, y0 + h))
        return box


def _bounds(points: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    return (int(points[:, 0].min()) - pad, int(points[:, 1].min()) - pad, int(points[:, 0].max()) + pad, int(points[:, 1].max()) + pad)


def _union(a, b):
    if a is None:
        return b
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
