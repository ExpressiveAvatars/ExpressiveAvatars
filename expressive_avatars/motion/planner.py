"""Plan a continuous body-pose track from the lesson timeline and board layout.

Outputs OpenPose/DWPose-style skeletons (18 body joints) per frame:
- idle breathing and weight shifts
- beat gestures on stressed words
- IK arm reaches to board-line pixel targets
- minimum-jerk interpolation between poses
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

# OpenPose BODY_18 joint indices used here.
NOSE, NECK = 0, 1
R_SHOULDER, R_ELBOW, R_WRIST = 2, 3, 4
L_SHOULDER, L_ELBOW, L_WRIST = 5, 6, 7
R_HIP, R_KNEE, R_ANKLE = 8, 9, 10
L_HIP, L_KNEE, L_ANKLE = 11, 12, 13
R_EYE, L_EYE, R_EAR, L_EAR = 14, 15, 16, 17
N_JOINTS = 18


@dataclass
class PoseTrack:
    fps: float
    width: int
    height: int
    # joints[frame][joint] = (x, y, confidence) in pixel coordinates
    joints: list[np.ndarray] = field(default_factory=list)

    @property
    def frame_count(self) -> int:
        return len(self.joints)

    def tip_for_frame(self, index: int, pointing_left: bool = True) -> tuple[float, float] | None:
        if index < 0 or index >= len(self.joints):
            return None
        wrist = L_WRIST if pointing_left else R_WRIST
        x, y, c = self.joints[index][wrist]
        if c < 0.1:
            return None
        return (float(x) / self.width, float(y) / self.height)

    def to_dict(self) -> dict:
        return {
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "joints": [frame.tolist() for frame in self.joints],
        }


def rest_pose(width: int, height: int, *, pointing_left: bool = True) -> np.ndarray:
    """Neutral standing pose centered in frame. Units are pixels."""
    cx, cy = width * 0.52, height * 0.42
    scale = height / 1080.0
    pose = np.zeros((N_JOINTS, 3), dtype=np.float32)
    pose[:, 2] = 1.0

    def setj(i, x, y):
        pose[i, 0] = x
        pose[i, 1] = y

    setj(NOSE, cx, cy - 110 * scale)
    setj(NECK, cx, cy - 40 * scale)
    setj(R_SHOULDER, cx + 70 * scale, cy - 30 * scale)
    setj(L_SHOULDER, cx - 70 * scale, cy - 30 * scale)
    setj(R_ELBOW, cx + 95 * scale, cy + 90 * scale)
    setj(L_ELBOW, cx - 95 * scale, cy + 90 * scale)
    setj(R_WRIST, cx + 85 * scale, cy + 200 * scale)
    setj(L_WRIST, cx - 85 * scale, cy + 200 * scale)
    setj(R_HIP, cx + 40 * scale, cy + 160 * scale)
    setj(L_HIP, cx - 40 * scale, cy + 160 * scale)
    setj(R_KNEE, cx + 45 * scale, cy + 340 * scale)
    setj(L_KNEE, cx - 45 * scale, cy + 340 * scale)
    setj(R_ANKLE, cx + 45 * scale, cy + 500 * scale)
    setj(L_ANKLE, cx - 45 * scale, cy + 500 * scale)
    setj(R_EYE, cx + 18 * scale, cy - 125 * scale)
    setj(L_EYE, cx - 18 * scale, cy - 125 * scale)
    setj(R_EAR, cx + 38 * scale, cy - 115 * scale)
    setj(L_EAR, cx - 38 * scale, cy - 115 * scale)
    return pose


def minimum_jerk(t: float) -> float:
    """Smoothstep with zero velocity/acceleration at ends. t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    return t * t * t * (t * (t * 6 - 15) + 10)


def two_bone_ik(
    shoulder: tuple[float, float],
    target: tuple[float, float],
    upper: float,
    lower: float,
    *,
    bend_sign: float = 1.0,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Return (elbow, wrist) for a 2-bone arm reaching toward target."""
    sx, sy = shoulder
    tx, ty = target
    dx, dy = tx - sx, ty - sy
    dist = math.hypot(dx, dy)
    reach = max(1e-3, upper + lower)
    dist = min(dist, reach * 0.995)
    # Law of cosines for elbow angle.
    cos_elbow = (upper * upper + lower * lower - dist * dist) / (2 * upper * lower)
    cos_elbow = max(-1.0, min(1.0, cos_elbow))
    # Angle at shoulder from law of cosines.
    cos_shoulder = (upper * upper + dist * dist - lower * lower) / (2 * upper * dist)
    cos_shoulder = max(-1.0, min(1.0, cos_shoulder))
    base = math.atan2(dy, dx)
    ang = base - bend_sign * math.acos(cos_shoulder)
    elbow = (sx + upper * math.cos(ang), sy + upper * math.sin(ang))
    # Wrist sits on the line from elbow toward the clamped target.
    wrist = (sx + dist * math.cos(base), sy + dist * math.sin(base))
    return elbow, wrist


def plan_motion(
    timeline,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: float = 25.0,
    targets: dict[int, tuple[float, float]] | None = None,
    pointing_left: bool = True,
) -> PoseTrack:
    """Build a PoseTrack covering `timeline.duration` seconds.

    `targets` maps step_index -> normalized (x, y) board-line center to point at.
    """
    duration = max(float(getattr(timeline, "duration", 0.0) or 0.0), 1.0 / fps)
    n = max(1, int(round(duration * fps)))
    base = rest_pose(width, height, pointing_left=pointing_left)
    track = PoseTrack(fps=fps, width=width, height=height, joints=[])

    shoulder_i = L_SHOULDER if pointing_left else R_SHOULDER
    elbow_i = L_ELBOW if pointing_left else R_ELBOW
    wrist_i = L_WRIST if pointing_left else R_WRIST
    upper = 0.12 * height
    lower = 0.13 * height
    bend = 1.0 if pointing_left else -1.0

    # Precompute point windows: (start, hold_end, step_index)
    windows = []
    for event in timeline.events_of("point"):
        hold = float(event.payload.get("hold") or 1.0)
        windows.append((event.t, event.t + hold, event.step_index))

    stress_times = [e.t for e in timeline.events_of("stress")]

    for i in range(n):
        t = i / fps
        pose = base.copy()
        # Idle breathing / weight shift.
        breath = math.sin(2 * math.pi * 0.25 * t) * (0.006 * height)
        pose[NECK, 1] += breath
        pose[NOSE, 1] += breath
        pose[R_SHOULDER, 1] += breath * 0.5
        pose[L_SHOULDER, 1] += breath * 0.5
        sway = math.sin(2 * math.pi * 0.15 * t) * (0.004 * width)
        pose[:, 0] += sway

        # Beat gesture: small wrist flick on stressed words.
        for st in stress_times:
            if abs(t - st) < 0.18:
                flick = (1.0 - abs(t - st) / 0.18) * (0.012 * height)
                pose[wrist_i, 1] -= flick
                pose[elbow_i, 1] -= flick * 0.4

        # Pointing reach with IK + minimum-jerk blend.
        for start, hold_end, step_index in windows:
            rise = 0.35
            fall = 0.45
            if t < start or t > hold_end + fall:
                continue
            target_n = (targets or {}).get(step_index)
            if target_n is None:
                # Default: point toward the left/right board area.
                target_n = (0.28 if pointing_left else 0.72, 0.38)
            target = (target_n[0] * width, target_n[1] * height)
            shoulder = (float(pose[shoulder_i, 0]), float(pose[shoulder_i, 1]))
            elbow, wrist = two_bone_ik(shoulder, target, upper, lower, bend_sign=bend)
            if t < start + rise:
                alpha = minimum_jerk((t - start) / rise)
            elif t <= hold_end:
                alpha = 1.0
            else:
                alpha = 1.0 - minimum_jerk((t - hold_end) / fall)
            pose[elbow_i, 0] = (1 - alpha) * pose[elbow_i, 0] + alpha * elbow[0]
            pose[elbow_i, 1] = (1 - alpha) * pose[elbow_i, 1] + alpha * elbow[1]
            pose[wrist_i, 0] = (1 - alpha) * pose[wrist_i, 0] + alpha * wrist[0]
            pose[wrist_i, 1] = (1 - alpha) * pose[wrist_i, 1] + alpha * wrist[1]
            break

        track.joints.append(pose)
    return track


# Skeleton edges for preview drawing (OpenPose BODY_18).
_EDGES = (
    (NOSE, NECK),
    (NECK, R_SHOULDER), (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (NECK, L_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (NECK, R_HIP), (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
    (NECK, L_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
)

# DWPose / OpenPose BODY_18 limb colors (ControlNet-compatible RGB).
_DWPOSE_LIMBS = (
    (NECK, R_SHOULDER, (255, 0, 0)),
    (R_SHOULDER, R_ELBOW, (255, 85, 0)),
    (R_ELBOW, R_WRIST, (255, 170, 0)),
    (NECK, L_SHOULDER, (255, 255, 0)),
    (L_SHOULDER, L_ELBOW, (170, 255, 0)),
    (L_ELBOW, L_WRIST, (85, 255, 0)),
    (NECK, R_HIP, (0, 255, 0)),
    (R_HIP, R_KNEE, (0, 255, 85)),
    (R_KNEE, R_ANKLE, (0, 255, 170)),
    (NECK, L_HIP, (0, 255, 255)),
    (L_HIP, L_KNEE, (0, 170, 255)),
    (L_KNEE, L_ANKLE, (0, 85, 255)),
    (NECK, NOSE, (0, 0, 255)),
    (NOSE, R_EYE, (85, 0, 255)),
    (R_EYE, R_EAR, (170, 0, 255)),
    (NOSE, L_EYE, (255, 0, 255)),
    (L_EYE, L_EAR, (255, 0, 170)),
)
_DWPOSE_JOINT_COLORS = (
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
    (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255), (170, 0, 255),
    (255, 0, 255), (255, 0, 170), (255, 0, 85),
)


def skeleton_image(pose: np.ndarray, width: int, height: int) -> np.ndarray:
    """RGB uint8 image of one skeleton on black, for draft preview overlays."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height), (12, 14, 18))
    draw = ImageDraw.Draw(image)
    for a, b in _EDGES:
        if pose[a, 2] < 0.1 or pose[b, 2] < 0.1:
            continue
        draw.line((pose[a, 0], pose[a, 1], pose[b, 0], pose[b, 1]), fill=(90, 200, 255), width=4)
    for i in range(N_JOINTS):
        if pose[i, 2] < 0.1:
            continue
        r = 5
        draw.ellipse((pose[i, 0] - r, pose[i, 1] - r, pose[i, 0] + r, pose[i, 1] + r), fill=(255, 220, 90))
    return np.asarray(image, dtype=np.uint8)


def dwpose_image(pose: np.ndarray, width: int, height: int) -> np.ndarray:
    """RGB uint8 DWPose-style pose map for MimicMotion pose guidance."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(image)
    stroke = max(3, int(round(0.004 * height)))
    for a, b, color in _DWPOSE_LIMBS:
        if pose[a, 2] < 0.1 or pose[b, 2] < 0.1:
            continue
        draw.line((pose[a, 0], pose[a, 1], pose[b, 0], pose[b, 1]), fill=color, width=stroke)
    radius = max(3, stroke)
    for i in range(N_JOINTS):
        if pose[i, 2] < 0.1:
            continue
        color = _DWPOSE_JOINT_COLORS[i % len(_DWPOSE_JOINT_COLORS)]
        x, y = float(pose[i, 0]), float(pose[i, 1])
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    return np.asarray(image, dtype=np.uint8)


def export_pose_video(track: PoseTrack, dest, *, style: str = "dwpose") -> "Path":
    """Write a pose-guidance MP4 from a PoseTrack for MimicMotion.

    `style="dwpose"` draws ControlNet-compatible colored skeletons (preferred for
    the RunPod worker's precomputed-pose path). `style="preview"` uses the cyan
    draft overlay.
    """
    import shutil
    import subprocess
    from pathlib import Path

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to export a MimicMotion pose video.")
    painter = dwpose_image if style == "dwpose" else skeleton_image
    process = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{track.width}x{track.height}", "-r", str(track.fps), "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for pose in track.joints:
            frame = painter(pose, track.width, track.height)
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
        process.wait()
    if process.returncode != 0 or not dest.is_file():
        raise RuntimeError("ffmpeg could not write the MimicMotion pose video.")
    return dest


def export_appearance_still(dest, *, width: int = 576, height: int = 1024) -> "Path":
    """Write a green-screen standing still used when no reference photo is configured."""
    from pathlib import Path

    from PIL import Image, ImageDraw

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pose = rest_pose(width, height)
    image = Image.new("RGB", (width, height), (0, 255, 0))
    draw = ImageDraw.Draw(image)

    def pt(i: int) -> tuple[float, float]:
        return (float(pose[i, 0]), float(pose[i, 1]))

    neck, nose = pt(NECK), pt(NOSE)
    l_sh, r_sh = pt(L_SHOULDER), pt(R_SHOULDER)
    l_hip, r_hip = pt(L_HIP), pt(R_HIP)
    draw.polygon([l_sh, r_sh, r_hip, l_hip], fill=(52, 92, 140))
    head_r = max(18, int(0.035 * height))
    draw.ellipse(
        (nose[0] - head_r, nose[1] - head_r * 1.2, nose[0] + head_r, nose[1] + head_r * 0.9),
        fill=(220, 180, 150),
    )
    for a, b, c in ((R_SHOULDER, R_ELBOW, R_WRIST), (L_SHOULDER, L_ELBOW, L_WRIST)):
        draw.line([pt(a), pt(b)], fill=(52, 92, 140), width=max(10, int(0.02 * height)))
        draw.line([pt(b), pt(c)], fill=(52, 92, 140), width=max(10, int(0.02 * height)))
    for a, b, c in ((R_HIP, R_KNEE, R_ANKLE), (L_HIP, L_KNEE, L_ANKLE)):
        draw.line([pt(a), pt(b)], fill=(36, 48, 64), width=max(12, int(0.022 * height)))
        draw.line([pt(b), pt(c)], fill=(36, 48, 64), width=max(12, int(0.022 * height)))
    image.save(dest)
    return dest

