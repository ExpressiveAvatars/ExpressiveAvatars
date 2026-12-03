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

import random
import shutil
import subprocess
import tempfile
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
REACH_OUT = 0.8
REACH_UP = 0.62
REACH_DOWN = 0.55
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


def choose_side(tracks: list[HandTrack | None]) -> str:
    """Write on the side of the frame with more open board."""
    bodies = [track.body for track in tracks if track and track.body]
    if not bodies:
        return "left"
    center = float(np.median([(body[0] + body[2]) / 2 for body in bodies]))
    return "left" if center >= 0.5 else "right"


def first_frame(plate: Path) -> np.ndarray:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(plate), "-frames:v", "1", "-vf", f"scale={WIDTH}:{HEIGHT}",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or len(result.stdout) < WIDTH * HEIGHT * 3:
        raise CompositeError(f"Could not read the first frame of {plate.name}.")
    return np.frombuffer(result.stdout[: WIDTH * HEIGHT * 3], dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)


def build_rig(track: HandTrack | None, plate: Path, side: str) -> ArmRig:
    """Cut the arm from the plate when the pose is known, otherwise draw one from the silhouette."""
    frame = first_frame(plate)
    pose = track.median_pose() if track else None
    pick = 0 if side == "left" else 1
    needed = {LANDMARKS[name][pick] for name in ("shoulder", "elbow", "wrist", "index")} | {LANDMARKS["shoulder"][1 - pick]}
    if pose and needed <= set(pose):
        _, alpha = key_plate(frame)
        return rig_from_pose(pose, side, frame, alpha)
    body = track.body if track and track.body else DEFAULT_BODY
    return rig_from_body(body, side, frame)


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
    cut_arm = rig.pieces["upper"].image[..., 3].mean() > 0 and bool(track and track.median_pose())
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
                shoulder = _shoulder_at(track, rig, t)
                rgb, alpha = key_plate(frame)
                alpha *= 1.0 - erase_mask(rig, shoulder, (HEIGHT, WIDTH), torso_x)
                out = current * (1 - alpha[..., None]) + rgb * alpha[..., None]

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
                if drawn is not None:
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
        "arm": "cut from the plate" if cut_arm else "drawn from sampled colors",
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
    rigs = [build_rig(track, plate, side) for (plate, _), track in zip(pairs, tracks)]
    body = next((track.body for track in tracks if track and track.body), None)
    left, right, top, bottom = writing_region(rigs[0], body)
    boards = layout_steps([step for _, step in pairs], (left, right), top=top, bottom=bottom, short_heading=True)
    base = np.asarray(blank_board().convert("RGB"), dtype=np.float32)
    clips: list[Path] = []
    placed: list[dict] = []
    for index, ((plate, step), board, track, rig) in enumerate(zip(pairs, boards, tracks, rigs)):
        clip = folder / f"written-{index}.mp4"
        report = render_written_step(plate, base, board, track, rig, clip)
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
