"""The avatar writes each step on the board with its own arm.

For every plate:

- the board-side arm is cut out of the footage and erased from it (arm.py),
- each character's ink is traced into pen strokes and laid on a timeline (strokes.py),
- every frame, the arm is posed so the chalk tip sits on the pen, chalk appears only
  where the pen has been, and the result is keyed over the board and encoded.

The arm rests where the original arm was before and after writing, rises to the
first stroke, writes, and lowers again. The avatar is asked to keep its arms still
(ARM_MOTION), so HeyGen's gestures do not fight the drawn arm.
"""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from expressive_avatars.arm import LANDMARKS, ArmRig, erase_mask, render_arm, rig_from_body, rig_from_pose
from expressive_avatars.chalk import (
    CHALK,
    HEIGHT,
    MARGIN,
    WIDTH,
    HandTrack,
    StepBoard,
    blank_board,
    layout_steps,
    probe,
    track_hand,
)
from expressive_avatars.composite import CompositeError, _join
from expressive_avatars.strokes import Reveal, plan_strokes, stroke_width, trace

# Motion prompt for every plate when the arm is drawn: HeyGen keeps the arms down.
ARM_MOTION = (
    "Keep both arms relaxed and still at your sides the whole time. "
    "Do not gesture, point, or raise your hands. Keep your shoulders steady and face the camera."
)

WRITE_LEAD = 0.25
RAISE_SECONDS = 0.55
LOWER_SECONDS = 0.5
FINISH_SHARE = 0.94
MIN_WRITING = 0.8
# How far past the shoulder, towards the body, the original arm is still erased (in arm radii).
ERASE_INSET = 1.0
# How far from the shoulder the column may reach, as a share of the arm's full reach.
REACH_OUT = 0.85
REACH_UP = 0.5
REACH_DOWN = 0.5
SHADOW = 0.28
DEFAULT_BODY = (0.36, 0.12, 0.64, 1.0)


def key_plate(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Despilled float RGB and a 0-1 alpha from a green-screen frame."""
    rgb = frame.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    other = np.maximum(r, b)
    greenness = g - other
    alpha = np.clip((70.0 - greenness) / 50.0, 0.0, 1.0)
    rgb[..., 1] = np.minimum(g, other + 8.0)
    return rgb, alpha


def choose_side(tracks: list[HandTrack | None], setting: str | None = None) -> str:
    """WRITING_SIDE (left, right or auto). auto writes on the side of the frame with more open board.

    left is the default: the sample avatar, Dante, holds a bag in the hand on the right of the frame.
    """
    setting = (setting if setting is not None else os.getenv("WRITING_SIDE", "left")).strip().lower()
    if setting in {"left", "right"}:
        return setting
    bodies = [track.body for track in tracks if track and track.body]
    if not bodies:
        return "left"
    center = float(np.median([(body[0] + body[2]) / 2 for body in bodies]))
    return "left" if center >= 0.5 else "right"


def first_frame(plate: Path, seconds: float = 0.0) -> np.ndarray:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(plate), "-frames:v", "1", "-vf", f"scale={WIDTH}:{HEIGHT}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or len(result.stdout) < WIDTH * HEIGHT * 3:
        raise CompositeError(f"Could not read the first frame of {plate.name}.")
    return np.frombuffer(result.stdout[: WIDTH * HEIGHT * 3], dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)


@dataclass
class StillBody:
    """One calm frame of the avatar below the collar, with the board-side arm removed.

    HeyGen gestures even when asked not to. Every frame keeps HeyGen's live head and
    neck (and so its lip sync), and takes everything below the seam from this frame,
    moved to follow the body's sway. The drawn arm is then the only arm that moves.
    """

    rgb: np.ndarray
    alpha: np.ndarray
    mid: np.ndarray  # shoulder midpoint in this frame
    seam: float  # y where the live head blends into the still body
    feather: float
    time: float
    pose: dict | None = None


# Seam height above the shoulder line, as a share of shoulder width, and the blend's half-height.
SEAM_ABOVE = 0.26
SEAM_FEATHER = 0.11


def calm_time(track: HandTrack | None) -> float:
    """The sampled moment with both wrists lowest: the arms at rest."""
    if track is None or not track.found_poses():
        return 0.0
    best, score = 0.0, -1.0
    for time, pose in track.found_poses():
        wrists = [pose[index][1] for index in LANDMARKS["wrist"] if index in pose]
        if len(wrists) == 2 and sum(wrists) > score + 0.01:
            best, score = time, sum(wrists)
    return best


def _midpoint(pose: dict[int, tuple[float, float]]) -> np.ndarray:
    a, b = (np.array(pose[index][:2]) * (WIDTH, HEIGHT) for index in LANDMARKS["shoulder"])
    return (a + b) / 2


def make_still(frame: np.ndarray, pose: dict[int, tuple[float, float]], rig: ArmRig, time: float) -> StillBody:
    """Key the calm frame and remove the board-side arm: cleared where it hangs off the body, filled in where it crosses it."""
    import cv2

    rgb, alpha = key_plate(frame)
    pick = 0 if rig.side == "left" else 1
    other = np.array(pose[LANDMARKS["shoulder"][1 - pick]][:2]) * (WIDTH, HEIGHT)
    hip = np.array(pose.get(LANDMARKS["hip"][pick], (rig.shoulder[0] / WIDTH, 1.0))[:2]) * (WIDTH, HEIGHT)
    mid = _midpoint(pose)
    span = float(np.linalg.norm(other - rig.shoulder))
    if rig.behind:
        # The board-side arm is already hidden behind the body: nothing to remove.
        return StillBody(rgb, alpha, mid, float(mid[1] - SEAM_ABOVE * span), max(6.0, SEAM_FEATHER * span), time, pose)
    arm = erase_mask(rig, rig.shoulder, (HEIGHT, WIDTH)) > 0.5
    # The body's edge under the arm: from just inside the shoulder down to the hip.
    inward = (other - rig.shoulder) / (np.linalg.norm(other - rig.shoulder) or 1.0)
    a = rig.shoulder + inward * rig.radius * 0.35
    b = hip
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH]
    cross = (b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0])
    other_side = (b[0] - a[0]) * (other[1] - a[1]) - (b[1] - a[1]) * (other[0] - a[0])
    outside = arm & (np.sign(cross) != np.sign(other_side))
    inside = arm & ~outside & (alpha > 0.5)
    soft = cv2.GaussianBlur(outside.astype(np.float32), (0, 0), 1.5)
    alpha = alpha * (1 - soft)
    if inside.any():
        filled = cv2.inpaint(np.clip(rgb, 0, 255).astype(np.uint8), inside.astype(np.uint8) * 255, 9, cv2.INPAINT_TELEA)
        rgb = np.where(inside[..., None], filled.astype(np.float32), rgb)
    return StillBody(rgb, alpha, mid, float(mid[1] - SEAM_ABOVE * span), max(6.0, SEAM_FEATHER * span), time, pose)


def _mid_at(track: HandTrack | None, t: float, fallback: np.ndarray) -> np.ndarray:
    if track is None:
        return fallback
    points = [track.landmark_at(index, t) for index in LANDMARKS["shoulder"]]
    if None in points:
        return fallback
    return (np.array(points[0]) + np.array(points[1])) / 2 * (WIDTH, HEIGHT)


# Where the live frame differs from the calm frame by more than this (0-255), it is a gesture.
GESTURE_DIFFERENCE = 30.0
GESTURE_GROW = 26


def gesture_zone(
    track: HandTrack | None, still: StillBody, t: float, radius: float, always: str | None = None
) -> np.ndarray | None:
    """Quarter-size mask around both forearms and hands at time t, where they have moved from the calm pose.

    Only these areas may be replaced, so the collar, neck and the rest of the torso always stay live.
    """
    import cv2

    if track is None:
        return None
    small = np.zeros((HEIGHT // 4, WIDTH // 4), dtype=np.uint8)
    calm = still.pose
    drawn = False
    for side, (elbow, wrist, index) in (("left", (14, 16, 20)), ("right", (13, 15, 19))):
        points = [track.landmark_at(i, t) for i in (elbow, wrist, index)]
        if None in points:
            continue
        e, w, k = (np.array(p[:2]) * (WIDTH, HEIGHT) for p in points)
        # always: the board-side arm whose writing is drawn; its real forearm and hand never show.
        if side != always and calm and wrist in calm:
            rest = np.array(calm[wrist][:2]) * (WIDTH, HEIGHT)
            if np.linalg.norm(w - rest) < radius * 0.8:
                continue
        tip = w + (k - w) * 1.8
        line = np.array([e, w, tip]) / 4
        cv2.polylines(small, [np.round(line).astype(np.int32)], False, 1, max(2, int(radius * 3.4 / 4)))
        cv2.circle(small, tuple(np.round(tip / 4).astype(int)), max(2, int(radius * 2.2 / 4)), 1, -1)
        drawn = True
    return small if drawn else None


def blend_still(
    live_rgb: np.ndarray, live_alpha: np.ndarray, still: StillBody, shift: np.ndarray, zone: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The live frame, except where a gesture changed it below the collar: there, the calm frame (moved by shift).

    zone (quarter size) limits the replacement to the moving forearms and hands, so small
    movements of the torso stay live and there is no visible seam.
    """
    import cv2

    if abs(shift[0]) > 0.4 or abs(shift[1]) > 0.4:
        matrix = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], dtype=np.float64)
        body_rgb = cv2.warpAffine(still.rgb, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        body_alpha = cv2.warpAffine(still.alpha, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderValue=0)
    else:
        body_rgb, body_alpha = still.rgb, still.alpha
    small = (WIDTH // 4, HEIGHT // 4)
    live_small = cv2.resize(np.dstack([live_rgb * live_alpha[..., None], live_alpha * 255]), small, interpolation=cv2.INTER_AREA)
    body_small = cv2.resize(np.dstack([body_rgb * body_alpha[..., None], body_alpha * 255]), small, interpolation=cv2.INTER_AREA)
    difference = cv2.GaussianBlur(np.abs(live_small - body_small).max(axis=2), (0, 0), 1.5)
    gesture = (difference > GESTURE_DIFFERENCE).astype(np.uint8)
    if zone is None:
        return live_rgb, live_alpha
    gesture &= zone
    grow = max(1, GESTURE_GROW // 4)
    gesture = cv2.dilate(gesture, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    weight = cv2.GaussianBlur(gesture.astype(np.float32), (0, 0), 2.0)
    weight = cv2.resize(weight, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    # Never above the collar: the head and neck are always live.
    seam = still.seam + shift[1]
    rows = np.arange(HEIGHT, dtype=np.float32)
    below = np.clip((rows - seam + still.feather) / (2 * still.feather), 0, 1)[:, None]
    weight = np.clip(weight, 0, 1) * below
    return (
        live_rgb * (1 - weight[..., None]) + body_rgb * weight[..., None],
        live_alpha * (1 - weight) + body_alpha * weight,
    )


def build_rig(track: HandTrack | None, plate: Path, side: str) -> ArmRig:
    """Cut the arm from the plate's calmest frame when the pose is known, otherwise draw one from the silhouette."""
    rig, _ = build_rig_and_still(track, plate, side)
    return rig


def build_rig_and_still(
    track: HandTrack | None, plate: Path, side: str, rig: ArmRig | None = None
) -> tuple[ArmRig, StillBody | None]:
    """The arm rig and still body for one plate. Pass rig to reuse one arm across a lesson's plates."""
    time = calm_time(track)
    frame = first_frame(plate, time)
    pose = next((pose for when, pose in track.found_poses() if when == time), None) if track else None
    pick = 0 if side == "left" else 1
    needed = {LANDMARKS[name][pick] for name in ("shoulder", "elbow", "wrist", "index")} | {LANDMARKS["shoulder"][1 - pick]}
    if pose and needed <= set(pose):
        if rig is None:
            _, alpha = key_plate(frame)
            rig = rig_from_pose(pose, side, frame, alpha)
        return rig, make_still(frame, pose, rig, time)
    if rig is not None:
        return rig, None
    body = track.body if track and track.body else DEFAULT_BODY
    return rig_from_body(body, side, frame), None


def one_arm(built: list[tuple[ArmRig, StillBody | None]]) -> tuple[ArmRig, StillBody | None]:
    """The arm (and, for a hidden arm, the still body) for the whole lesson.

    Every plate shows the same avatar and framing, so if the board-side arm is hidden in
    any plate it is treated as hidden in all of them, and that plate's calm frame, where
    the real arm cannot be seen, stands in for the body in every plate.
    """
    for rig, still in built:
        if rig.behind:
            return rig, still
    for rig, still in built:
        if rig.cut:
            return rig, None
    return built[0][0], None


def writing_region(rig: ArmRig, body: tuple[float, float, float, float] | None) -> tuple[int, int, int, int]:
    """Left, right, top, bottom of the part of the board the chalk can reach, beside the body."""
    reach = rig.reach
    sx, sy = rig.shoulder
    clear = rig.radius * 1.6 + 30
    if rig.side == "left":
        right = int(min(sx - clear, (body[0] * WIDTH if body else sx) - 20))
        left = int(max(MARGIN, sx - REACH_OUT * reach))
        if right - left < 280:
            left = max(MARGIN, right - 280)
    else:
        left = int(max(sx + clear, (body[2] * WIDTH if body else sx) + 20))
        right = int(min(WIDTH - MARGIN, sx + REACH_OUT * reach))
        if right - left < 280:
            right = min(WIDTH - MARGIN, left + 280)
    top = int(max(70, sy - REACH_UP * reach))
    bottom = int(min(HEIGHT - 70, sy + REACH_DOWN * reach))
    return left, right, top, bottom


def _ease(share: float) -> float:
    share = max(0.0, min(1.0, share))
    return share * share * (3 - 2 * share)


def _shoulder_at(track: HandTrack | None, rig: ArmRig, t: float) -> np.ndarray:
    if track is None:
        return rig.shoulder
    point = track.landmark_at(LANDMARKS["shoulder"][0 if rig.side == "left" else 1], t)
    if point is None:
        return rig.shoulder
    return np.array([point[0] * WIDTH, point[1] * HEIGHT])


def render_written_step(
    plate: Path,
    base: np.ndarray,
    board: StepBoard,
    track: HandTrack | None,
    rig: ArmRig,
    dest: Path,
    still: StillBody | None = None,
) -> dict:
    """Encode one step: the avatar writes board's text with the drawn arm. base is the board so far."""
    rate, duration = probe(plate)
    fps = float(Fraction(rate))

    # Timeline: rest, raise to the first stroke, write, lower back to rest.
    lead, rise, lower = WRITE_LEAD, RAISE_SECONDS, LOWER_SECONDS
    finish = duration * FINISH_SHARE
    if finish - lead - rise - lower < MIN_WRITING:
        squeeze = max(0.2, (finish - MIN_WRITING) / (lead + rise + lower))
        lead, rise, lower = lead * squeeze, rise * squeeze, lower * squeeze
    write_from, write_to = lead + rise, max(lead + rise + 0.2, finish - lower)

    writable = [unit for unit in board.units if unit.mask is not None]
    masks = [np.asarray(unit.mask) for unit in writable]
    strokes = [trace(mask) for mask in masks]
    plan = plan_strokes([((unit.box[0], unit.box[1]), lines) for unit, lines in zip(writable, strokes)], write_from, write_to)
    widths = [stroke_width(mask) for mask in masks[:12]]
    reveal = Reveal(plan, (HEIGHT, WIDTH), float(np.median(widths)) if widths else 4.0,
                    [((unit.box[0], unit.box[1]), mask) for unit, mask in zip(writable, masks)])

    layer = np.asarray(board.layer, dtype=np.float32)
    layer_rgb, layer_alpha = layer[..., :3], layer[..., 3] / 255.0
    current = base.copy()
    first = np.array(plan.segments[0].points[0]) if plan.segments else None
    last = np.array(plan.segments[-1].points[-1]) if plan.segments else None
    torso_x = rig.shoulder[0] + (ERASE_INSET * rig.radius if rig.side == "left" else -ERASE_INSET * rig.radius)
    rng = random.Random(board.index)
    unreachable = 0
    frame_bytes = WIDTH * HEIGHT * 3

    with tempfile.TemporaryFile() as decode_errors, tempfile.TemporaryFile() as encode_errors:
        decoder = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", str(plate), "-vf", f"scale={WIDTH}:{HEIGHT}",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE,
            stderr=decode_errors,
        )
        encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", rate, "-i", "-",
             "-i", str(plate), "-map", "0:v", "-map", "1:a?",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-c:a", "aac", "-shortest", str(dest)],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=encode_errors,
        )
        index = 0
        try:
            while True:
                raw = decoder.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                t = index / fps
                index += 1
                frame = np.frombuffer(raw, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)

                # Chalk under the pen.
                box = reveal.advance(t)
                if box is not None:
                    x0, y0 = max(0, box[0]), max(0, box[1])
                    x1, y1 = min(WIDTH, box[2]), min(HEIGHT, box[3])
                    if x1 > x0 and y1 > y0:
                        a = (layer_alpha[y0:y1, x0:x1] * (reveal.mask[y0:y1, x0:x1] / 255.0))[..., None]
                        current[y0:y1, x0:x1] = base[y0:y1, x0:x1] * (1 - a) + layer_rgb[y0:y1, x0:x1] * a

                # The avatar, with its own board-side arm removed.
                rgb, alpha = key_plate(frame)
                if still is not None:
                    shift = _mid_at(track, t, still.mid) - still.mid
                    always = rig.side if rig.behind else None
                    rgb, alpha = blend_still(rgb, alpha, still, shift, gesture_zone(track, still, t, rig.radius, always))
                    shoulder = rig.shoulder + shift
                else:
                    shoulder = _shoulder_at(track, rig, t)
                    alpha *= 1.0 - erase_mask(rig, shoulder, (HEIGHT, WIDTH), torso_x)

                # The drawn arm, chalk on the pen.
                rest = rig.rest_target(shoulder)
                pen_down = False
                if first is None or t < lead:
                    target = rest
                elif t < write_from:
                    target = rest + (first - rest) * _ease((t - lead) / max(rise, 1e-3))
                elif t <= plan.end:
                    point, pen_down = plan.pen(t)
                    target = np.array(point)
                else:
                    target = last + (rest - last) * _ease((t - plan.end) / max(lower, 1e-3))
                joints = rig.pose_for(shoulder, target)
                if pen_down and np.linalg.norm(joints["chalk"] - target) > 3:
                    unreachable += 1
                drawn = render_arm(rig, joints, (HEIGHT, WIDTH))
                board_now = current
                if drawn is not None and rig.behind:
                    # The far arm: drawn on the board, behind the avatar.
                    board_now = current.copy()
                    _composite_arm(board_now, np.zeros_like(alpha), *drawn)
                out = board_now * (1 - alpha[..., None]) + rgb * alpha[..., None]
                if drawn is not None and not rig.behind:
                    _composite_arm(out, alpha, *drawn)
                if pen_down:
                    _dust(out, joints["chalk"], rng)

                encoder.stdin.write(np.clip(out, 0, 255).astype(np.uint8).tobytes())
        except BrokenPipeError:
            pass
        finally:
            decoder.stdout.close()
            decoder.wait()
            try:
                encoder.stdin.close()
            except BrokenPipeError:
                pass
            encoder.wait()
        if encoder.returncode != 0 or not dest.is_file() or index == 0:
            encode_errors.seek(0)
            decode_errors.seek(0)
            detail = (encode_errors.read() + decode_errors.read()).decode("utf-8", errors="replace")[-500:]
            raise CompositeError(detail or "ffmpeg could not write the lesson step.")
    return {
        "writing_seconds": round(plan.end - plan.start, 2) if plan.segments else 0.0,
        "strokes": sum(1 for segment in plan.segments if segment.drawing),
        "arm": "cut from the plate" if rig.cut else "drawn from sampled colors",
        "still_body": still is not None,
        "arm_behind_body": rig.behind,
        "unreachable_frames": unreachable,
    }


def _composite_arm(out: np.ndarray, avatar_alpha: np.ndarray, patch: np.ndarray, corner: tuple[int, int]) -> None:
    import cv2

    x0, y0 = corner
    h, w = patch.shape[:2]
    region = out[y0 : y0 + h, x0 : x0 + w]
    arm_alpha = patch[..., 3]
    # Soft shadow on the board (not on the avatar), down and away from the light.
    shadow = cv2.GaussianBlur(arm_alpha, (0, 0), 9)
    shifted = np.zeros_like(shadow)
    dx, dy = 12, 16
    shifted[dy:, dx:] = shadow[: h - dy, : w - dx] if h > dy and w > dx else 0
    board_only = 1 - avatar_alpha[y0 : y0 + h, x0 : x0 + w]
    region *= (1 - SHADOW * shifted * board_only)[..., None]
    a = arm_alpha[..., None]
    region[:] = patch[..., :3] * 255.0 * a + region * (1 - a)


def _dust(out: np.ndarray, point: np.ndarray, rng: random.Random) -> None:
    color = np.asarray(CHALK, dtype=np.float32)
    for _ in range(5):
        x = int(point[0] + rng.uniform(-8, 8))
        y = int(point[1] + rng.uniform(-4, 14))
        if 0 <= x < WIDTH - 2 and 0 <= y < HEIGHT - 2:
            strength = rng.uniform(0.25, 0.6)
            out[y : y + 2, x : x + 2] = out[y : y + 2, x : x + 2] * (1 - strength) + color * strength


def assemble_written_lesson(
    plates: list[Path],
    steps: list[dict],
    dest: Path,
    *,
    work: Path | None = None,
    track_at: Callable[[Path, Path], HandTrack | None] = track_hand,
) -> dict:
    """Key each plate over a board that the avatar writes the lesson on, step by step."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise CompositeError("ffmpeg and ffprobe are required to write the lesson.")
    folder = work or dest.parent / f"{dest.stem}-build"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = list(zip(plates, steps))
    tracks = [track_at(plate, folder) for plate, _ in pairs]
    side = choose_side(tracks)
    first_pass = [build_rig_and_still(track, plate, side) for (plate, _), track in zip(pairs, tracks)]
    arm, shared_still = one_arm(first_pass)
    if shared_still is not None:
        built = [(arm, shared_still) for _ in first_pass]
    else:
        built = [
            build_rig_and_still(track, plate, side, arm) if rig is not arm else (rig, still)
            for ((plate, _), track), (rig, still) in zip(zip(pairs, tracks), first_pass)
        ]
    rigs = [rig for rig, _ in built]
    body = next((track.body for track in tracks if track and track.body), None)
    left, right, top, bottom = writing_region(rigs[0], body)
    boards = layout_steps([step for _, step in pairs], (left, right), top=top, bottom=bottom, short_heading=True)
    base = np.asarray(blank_board().convert("RGB"), dtype=np.float32)
    clips: list[Path] = []
    placed: list[dict] = []
    for index, ((plate, step), board, track, rig) in enumerate(zip(pairs, boards, tracks, rigs)):
        clip = folder / f"written-{index}.mp4"
        report = render_written_step(plate, base, board, track, rig, clip, built[index][1])
        clips.append(clip)
        placed.append({"index": step.get("index", index + 1), **report})
        layer = np.asarray(board.layer, dtype=np.float32)
        a = layer[..., 3:4] / 255.0
        base = base * (1 - a) + layer[..., :3] * a
    _join(clips, dest)
    return {"placed": placed, "side": side, "region": [left, right, top, bottom]}


def assembler_for(mode: str):
    """The compositor for a CHALK_WRITING mode: arm (default), reveal, or off (the MVP's static board)."""
    from expressive_avatars.chalk import assemble_chalk_lesson
    from expressive_avatars.composite import assemble_lesson

    return {"arm": assemble_written_lesson, "reveal": assemble_chalk_lesson}.get(mode, assemble_lesson)


def stage_steps(steps: list[dict], mode: str) -> list[dict]:
    """In arm mode every plate asks HeyGen to keep the arms still, so the drawn arm can take over."""
    if mode == "arm":
        for step in steps:
            step["motion"] = ARM_MOTION
    return steps


def save_board(base: np.ndarray, path: Path) -> None:
    Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(path)
