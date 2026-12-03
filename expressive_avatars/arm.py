"""A writing arm for the avatar, built from the avatar's own arm.

HeyGen's photo avatar cannot write, so on the board side we take its arm over:

1. Body pose is tracked on the plate (shoulder, elbow, wrist, index finger, hip).
2. The board-side arm is cut out of a plate frame as three pieces (upper arm,
   forearm, hand), so the sleeve and skin are the avatar's own pixels and lighting.
3. That arm is erased from every frame: off the body it becomes green screen, so
   the board shows through.
4. The pieces are re-assembled each frame with two-bone inverse kinematics so a
   stick of chalk at the fingertips follows the pen. Before and after writing the
   arm rests where the original arm was, so the swap is not visible.

Without pose landmarks (no hand model, or a figure the tracker cannot read), the
pieces are drawn in the colors sampled from the plate instead.
"""

from __future__ import annotations

import math
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_POSE_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
# MediaPipe pose indices, as (arm on the image's left, arm on the image's right).
# The avatar faces the camera, so the image's left is the avatar's own right.
LANDMARKS = {"shoulder": (12, 11), "elbow": (14, 13), "wrist": (16, 15), "index": (20, 19), "hip": (24, 23), "mouth": (9, 10)}
CHALK_COLOR = (246, 244, 236)
CHALK_LENGTH = 0.32  # of the hand's length
CHALK_THICKNESS = 0.16
# The original shoulder (this many arm radii around the joint) is kept, so the drawn
# arm grows out of the avatar's real shoulder instead of floating beside it.
KEEP_SHOULDER = 1.15


def pose_model() -> Path:
    dest = Path(__file__).resolve().parents[1] / ".cache" / "pose_landmarker_full.task"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_POSE_URL, dest)
    return dest


def pose_landmarker():
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(pose_model())),
        running_mode=RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.4,
    )
    return PoseLandmarker.create_from_options(options)


def landmarks_from(result) -> dict[int, tuple[float, float]] | None:
    if not result.pose_landmarks:
        return None
    wanted = {index for pair in LANDMARKS.values() for index in pair}
    # (x, y, visibility): visibility is low for a joint hidden behind the body.
    return {
        index: (point.x, point.y, float(getattr(point, "visibility", 1.0) or 0.0))
        for index, point in enumerate(result.pose_landmarks[0])
        if index in wanted
    }


def visible(pose: dict, index: int) -> float:
    point = pose.get(index)
    if point is None:
        return 0.0
    return point[2] if len(point) > 2 else 1.0


# Below this visibility the board-side elbow or wrist counts as hidden behind the body.
HIDDEN_BELOW = 0.5


# ---------------------------------------------------------------- geometry


def _v(point) -> np.ndarray:
    return np.asarray(point, dtype=np.float64)


def solve_elbow(shoulder, target, upper: float, lower: float, bend: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Two-bone IK. Returns the elbow and where the lower bone actually ends (target, or as close as it reaches).

    bend picks the elbow's side: +1 bends so the elbow hangs below the shoulder-to-target line.
    """
    s, t = _v(shoulder), _v(target)
    offset = t - s
    distance = float(np.linalg.norm(offset))
    reach = upper + lower
    if distance < 1e-6:
        offset, distance = np.array([0.0, 1.0]), 1e-6
    clamped = min(max(distance, abs(upper - lower) + 1e-3), reach - 1e-3)
    direction = offset / distance
    end = s + direction * clamped
    cos_a = (upper**2 + clamped**2 - lower**2) / (2 * upper * clamped)
    angle = math.acos(max(-1.0, min(1.0, cos_a)))
    base = math.atan2(direction[1], direction[0])
    options = [s + upper * np.array([math.cos(base + sign * angle), math.sin(base + sign * angle)]) for sign in (1, -1)]
    # Lower elbow on screen for bend=+1.
    options.sort(key=lambda elbow: -elbow[1] * bend)
    return options[0], end


@dataclass
class Piece:
    """One cut-out arm segment: an RGBA image laid along its bone, with a margin of radius."""

    image: np.ndarray  # H x W x 4, uint8; the bone runs along the middle row from x=radius to x=radius+length
    length: float
    radius: float


@dataclass
class ArmRig:
    side: str  # "left" or "right": which side of the image the board (and this arm) is on
    shoulder: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    tip: np.ndarray  # end of the hand at rest
    radius: float
    pieces: dict[str, Piece] = field(default_factory=dict)
    sleeve: tuple[int, int, int] = (70, 80, 95)
    cut: bool = False  # True when the pieces are the avatar's own pixels
    # True when the board-side arm is hidden behind the body (the avatar is turned): the
    # drawn arm is the other arm mirrored, and it is composited behind the body.
    behind: bool = False
    skin: tuple[int, int, int] = (200, 160, 130)

    @property
    def upper(self) -> float:
        return float(np.linalg.norm(self.elbow - self.shoulder))

    @property
    def fore(self) -> float:
        return float(np.linalg.norm(self.wrist - self.elbow))

    @property
    def hand(self) -> float:
        return float(np.linalg.norm(self.tip - self.wrist))

    @property
    def chalk(self) -> float:
        return self.hand * CHALK_LENGTH

    @property
    def reach(self) -> float:
        return self.upper + self.fore + self.hand + self.chalk

    def rest_target(self, shoulder: np.ndarray) -> np.ndarray:
        """Chalk tip position when the arm hangs where the original arm was."""
        direction = self.tip - self.wrist
        direction = direction / (np.linalg.norm(direction) or 1.0)
        return shoulder + (self.tip - self.shoulder) + direction * self.chalk

    def pose_for(self, shoulder: np.ndarray, target: np.ndarray) -> dict[str, np.ndarray]:
        """Joint positions with the chalk tip at target (or as near as the arm reaches)."""
        lower = self.fore + self.hand + self.chalk
        elbow, end = solve_elbow(shoulder, target, self.upper, lower)
        direction = (end - elbow) / (np.linalg.norm(end - elbow) or 1.0)
        wrist = elbow + direction * self.fore
        tip = wrist + direction * self.hand
        return {"shoulder": shoulder, "elbow": elbow, "wrist": wrist, "tip": tip, "chalk": end}


def rig_from_pose(pose: dict[int, tuple[float, float]], side: str, frame: np.ndarray, alpha: np.ndarray) -> ArmRig:
    """Measure the board-side arm and cut its three pieces out of a keyed plate frame."""
    height, width = frame.shape[:2]
    pick = 0 if side == "left" else 1

    def point(name: str) -> np.ndarray:
        x, y = pose[LANDMARKS[name][pick]][:2]
        return np.array([x * width, y * height])

    hidden = min(visible(pose, LANDMARKS["elbow"][pick]), visible(pose, LANDMARKS["wrist"][pick])) < HIDDEN_BELOW
    other_arm = all(LANDMARKS[name][1 - pick] in pose for name in ("shoulder", "elbow", "wrist", "index"))
    if hidden and other_arm:
        return _mirrored_rig(pose, side, frame, alpha)
    shoulder, elbow, wrist, index = (point(name) for name in ("shoulder", "elbow", "wrist", "index"))
    other = np.array([pose[LANDMARKS["shoulder"][1 - pick]][0] * width, pose[LANDMARKS["shoulder"][1 - pick]][1] * height])
    shoulder_span = float(np.linalg.norm(shoulder - other)) or width * 0.15
    radius = measure_radius(alpha, shoulder, elbow, away_from=other, fallback=shoulder_span * 0.15)
    radius = float(np.clip(radius, shoulder_span * 0.07, shoulder_span * 0.22))
    # The pose index landmark is the knuckle; the fingers reach further.
    tip = wrist + (index - wrist) * 1.6
    rig = ArmRig(side, shoulder, elbow, wrist, tip, radius, cut=True)
    rgba = np.dstack([frame, (alpha * 255).astype(np.uint8)])
    rig.pieces = {
        "upper": cut_piece(rgba, shoulder, elbow, radius),
        "fore": cut_piece(rgba, elbow, wrist, radius * 0.82),
        "hand": cut_piece(rgba, wrist, tip, radius * 0.9),
    }
    rig.sleeve = _mean_color(rig.pieces["upper"])
    rig.skin = _mean_color(rig.pieces["hand"])
    return rig


def _mirrored_rig(pose: dict, side: str, frame: np.ndarray, alpha: np.ndarray) -> ArmRig:
    """The board-side arm is hidden: borrow the visible arm, mirrored, and hang it from behind the body's edge."""
    height, width = frame.shape[:2]
    pick = 1 if side == "left" else 0  # the visible arm

    def point(name: str, which: int) -> np.ndarray:
        x, y = pose[LANDMARKS[name][which]][:2]
        return np.array([x * width, y * height])

    shoulder_o, elbow_o, wrist_o, index_o = (point(name, pick) for name in ("shoulder", "elbow", "wrist", "index"))
    near = point("shoulder", 1 - pick)
    span = float(np.linalg.norm(shoulder_o - near)) or width * 0.15
    radius = measure_radius(alpha, shoulder_o, elbow_o, away_from=near, fallback=span * 0.15)
    radius = float(np.clip(radius, span * 0.07, span * 0.22))
    tip_o = wrist_o + (index_o - wrist_o) * 1.6
    rgba = np.dstack([frame, (alpha * 255).astype(np.uint8)])
    # Mirroring the image left-right flips each piece across its bone.
    pieces = {
        "upper": cut_piece(rgba, shoulder_o, elbow_o, radius),
        "fore": cut_piece(rgba, elbow_o, wrist_o, radius * 0.82),
        "hand": cut_piece(rgba, wrist_o, tip_o, radius * 0.9),
    }
    _drop_held_object(pieces["hand"])
    for piece in pieces.values():
        piece.image = np.ascontiguousarray(piece.image[::-1])
    # The hidden shoulder sits just inside the body's edge, at shoulder height.
    y = int(np.clip((near[1] + shoulder_o[1]) / 2 + radius * 0.4, 0, height - 1))
    row = np.nonzero(alpha[y] > 0.5)[0]
    if row.size:
        edge = row[0] if side == "left" else row[-1]
        x = edge + (radius * 1.1 if side == "left" else -radius * 1.1)
    else:
        x = near[0]
    shoulder = np.array([float(x), float(y)])

    def mirrored(p: np.ndarray) -> np.ndarray:
        offset = p - shoulder_o
        return shoulder + np.array([-offset[0], offset[1]])

    rig = ArmRig(side, shoulder, mirrored(elbow_o), mirrored(wrist_o), mirrored(tip_o), radius, cut=True, behind=True)
    rig.pieces = pieces
    rig.sleeve = _mean_color(pieces["upper"])
    rig.skin = _mean_color(pieces["hand"])
    return rig


def _drop_held_object(piece: Piece) -> None:
    """Clear near-black, unsaturated pixels from a hand piece: whatever the hand was holding (a bag handle)."""
    rgb = piece.image[..., :3].astype(np.int16)
    darkest = rgb.max(axis=2)
    spread = darkest - rgb.min(axis=2)
    held = (darkest < 60) & (spread < 22)
    piece.image[..., 3] = np.where(held, 0, piece.image[..., 3]).astype(np.uint8)


def measure_radius(alpha: np.ndarray, a: np.ndarray, b: np.ndarray, away_from: np.ndarray, fallback: float) -> float:
    """Half the arm's thickness: from the bone to the arm's outer edge, halfway down the bone.

    Only the outer side is measured; the inner side usually runs into the torso.
    """
    height, width = alpha.shape
    middle = (a + b) / 2
    d = (b - a) / (np.linalg.norm(b - a) or 1.0)
    normal = np.array([-d[1], d[0]])
    if normal @ (middle - away_from) < 0:
        normal = -normal
    found = []
    for share in (0.4, 0.5, 0.6):
        start = a + (b - a) * share
        for step in range(1, int(fallback * 3)):
            x, y = (start + normal * step).astype(int)
            if not (0 <= x < width and 0 <= y < height) or alpha[y, x] < 0.5:
                found.append(step)
                break
    return float(np.median(found)) + 1.0 if found else fallback


def rig_from_body(body: tuple[float, float, float, float], side: str, frame: np.ndarray | None = None) -> ArmRig:
    """A rig guessed from the silhouette alone, drawn in sampled colors."""
    left, top, right, bottom = body
    w, h = (frame.shape[1], frame.shape[0]) if frame is not None else (1920, 1080)
    body_w = (right - left) * w
    body_h = (bottom - top) * h
    inset = body_w * 0.14
    x = left * w + inset if side == "left" else right * w - inset
    shoulder = np.array([x, top * h + body_h * 0.36])
    upper = body_h * 0.26
    elbow = shoulder + np.array([0.0, upper])
    wrist = elbow + np.array([0.0, upper * 0.95])
    tip = wrist + np.array([0.0, upper * 0.45])
    rig = ArmRig(side, shoulder, elbow, wrist, tip, max(6.0, body_w * 0.07))
    if frame is not None:
        rig.sleeve = _sample(frame, shoulder + np.array([(1 if side == "left" else -1) * inset * 1.4, upper * 0.6]))
        rig.skin = _sample(frame, np.array([(left + right) / 2 * w, top * h + body_h * 0.12]))
    rig.pieces = {
        "upper": drawn_piece(rig.upper, rig.radius, rig.sleeve),
        "fore": drawn_piece(rig.fore, rig.radius * 0.82, rig.sleeve),
        "hand": drawn_piece(rig.hand, rig.radius * 0.9, rig.skin, hand=True),
    }
    return rig


def _sample(frame: np.ndarray, point: np.ndarray) -> tuple[int, int, int]:
    x, y = int(point[0]), int(point[1])
    patch = frame[max(0, y - 6) : y + 6, max(0, x - 6) : x + 6].reshape(-1, 3)
    if patch.size == 0:
        return (120, 120, 120)
    return tuple(int(v) for v in np.median(patch, axis=0))


def _mean_color(piece: Piece) -> tuple[int, int, int]:
    alpha = piece.image[..., 3] > 128
    if not alpha.any():
        return (120, 120, 120)
    return tuple(int(v) for v in np.median(piece.image[..., :3][alpha], axis=0))


def _frame_to_piece(a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    d = b - a
    d = d / (np.linalg.norm(d) or 1.0)
    n = np.array([-d[1], d[0]])
    return np.array([[d[0], d[1], -d @ a + radius], [n[0], n[1], -n @ a + radius]], dtype=np.float64)


def _piece_to_frame(a: np.ndarray, b: np.ndarray, radius: float) -> np.ndarray:
    d = b - a
    d = d / (np.linalg.norm(d) or 1.0)
    n = np.array([-d[1], d[0]])
    origin = a - radius * d - radius * n
    return np.array([[d[0], n[0], origin[0]], [d[1], n[1], origin[1]]], dtype=np.float64)


def _capsule(length: float, radius: float) -> np.ndarray:
    """Soft-edged capsule mask in piece coordinates."""
    w, h = int(math.ceil(length + 2 * radius)), int(math.ceil(2 * radius))
    xs = np.arange(w)[None, :] + 0.5
    ys = np.arange(h)[:, None] + 0.5
    along = np.clip(xs - radius, 0, length)
    distance = np.hypot(xs - radius - along, ys - radius)
    return np.clip(radius - distance + 0.5, 0, 1)


def cut_piece(rgba: np.ndarray, a: np.ndarray, b: np.ndarray, radius: float) -> Piece:
    import cv2

    length = float(np.linalg.norm(b - a))
    size = (int(math.ceil(length + 2 * radius)), int(math.ceil(2 * radius)))
    image = cv2.warpAffine(rgba, _frame_to_piece(a, b, radius), size, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    image[..., 3] = (image[..., 3].astype(np.float32) * _capsule(length, radius)).astype(np.uint8)
    return Piece(image, length, radius)


def drawn_piece(length: float, radius: float, color: tuple[int, int, int], hand: bool = False) -> Piece:
    """A shaded capsule standing in for a sleeve or hand, lit from above."""
    mask = _capsule(length, radius)
    h, w = mask.shape
    across = (np.arange(h)[:, None] + 0.5 - radius) / radius
    shade = 1.0 - 0.28 * np.clip(across, -1, 1) ** 2 - 0.08 * across
    if hand:
        # Taper towards the fingers.
        along = (np.arange(w)[None, :] - radius) / max(length, 1.0)
        mask = mask * (np.abs(across) <= 1.0 - 0.35 * np.clip(along, 0, 1))
    rgb = np.clip(np.asarray(color, dtype=np.float32)[None, None, :] * shade[..., None], 0, 255)
    rgb = np.broadcast_to(rgb, (h, w, 3))
    return Piece(np.dstack([rgb, mask * 255]).astype(np.uint8), length, radius)


# ---------------------------------------------------------------- per frame


def erase_mask(rig: ArmRig, shoulder: np.ndarray, shape: tuple[int, int], torso_side_x: float | None = None) -> np.ndarray:
    """Where the original arm was this frame, minus the torso. 1.0 = remove."""
    import cv2

    offset = shoulder - rig.shoulder
    points = [rig.shoulder + offset, rig.elbow + offset, rig.wrist + offset, rig.tip + offset]
    mask = np.zeros(shape, dtype=np.uint8)
    polyline = np.array([[round(p[0]), round(p[1])] for p in points], dtype=np.int32)
    cv2.polylines(mask, [polyline], False, 255, int(rig.radius * 2.6), lineType=cv2.LINE_AA)
    for p in points:
        cv2.circle(mask, (round(p[0]), round(p[1])), int(rig.radius * 1.3), 255, -1)
    keep = np.zeros(shape, dtype=np.uint8)
    cv2.circle(keep, (round(points[0][0]), round(points[0][1])), int(rig.radius * KEEP_SHOULDER), 255, -1)
    mask[keep > 0] = 0
    if torso_side_x is not None:
        # Keep everything on the body's side of the arm.
        edge = int(round(torso_side_x + offset[0]))
        if rig.side == "left":
            mask[:, max(0, edge) :] = 0
        else:
            mask[:, : max(0, edge)] = 0
    return cv2.GaussianBlur(mask, (0, 0), 1.5).astype(np.float32) / 255.0


def render_arm(rig: ArmRig, joints: dict[str, np.ndarray], shape: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]] | None:
    """The arm and its chalk as a float32 RGBA patch (0-1) and the patch's top-left corner."""
    import cv2

    height, width = shape
    pad = rig.radius * 2.5 + rig.hand
    xs = [joints[name][0] for name in ("shoulder", "elbow", "wrist", "tip", "chalk")]
    ys = [joints[name][1] for name in ("shoulder", "elbow", "wrist", "tip", "chalk")]
    x0, y0 = max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad))
    x1, y1 = min(width, int(max(xs) + pad)), min(height, int(max(ys) + pad))
    if x1 <= x0 or y1 <= y0:
        return None
    canvas = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.float32)
    corner = np.array([x0, y0], dtype=np.float64)
    for name, start, end in (("upper", "shoulder", "elbow"), ("fore", "elbow", "wrist"), ("hand", "wrist", "tip")):
        piece = rig.pieces[name]
        matrix = _piece_to_frame(joints[start] - corner, joints[end] - corner, piece.radius)
        warped = cv2.warpAffine(piece.image, matrix, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
        _over(canvas, warped.astype(np.float32) / 255.0)
    _draw_chalk(canvas, joints["tip"] - corner, joints["chalk"] - corner, rig.hand * CHALK_THICKNESS)
    return canvas, (x0, y0)


def _over(canvas: np.ndarray, layer: np.ndarray) -> None:
    alpha = layer[..., 3:4]
    canvas[..., :3] = layer[..., :3] * alpha + canvas[..., :3] * (1 - alpha)
    canvas[..., 3:4] = alpha + canvas[..., 3:4] * (1 - alpha)


def _draw_chalk(canvas: np.ndarray, start: np.ndarray, end: np.ndarray, thickness: float) -> None:
    import cv2

    stick = np.zeros(canvas.shape[:2], dtype=np.uint8)
    a = (round(start[0]), round(start[1]))
    b = (round(end[0]), round(end[1]))
    cv2.line(stick, a, b, 255, max(2, int(thickness)), lineType=cv2.LINE_AA)
    alpha = stick.astype(np.float32)[..., None] / 255.0
    color = np.asarray(CHALK_COLOR, dtype=np.float32) / 255.0
    canvas[..., :3] = color * alpha + canvas[..., :3] * (1 - alpha)
    canvas[..., 3:4] = alpha + canvas[..., 3:4] * (1 - alpha)
