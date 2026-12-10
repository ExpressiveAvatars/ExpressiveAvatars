"""A stand-in avatar on a green screen, so the scene pipeline can run without HeyGen credits.

The figure is a plain illustration with a pointing arm and a moving mouth. `aim` stands in for
the expressive point from the motions prototype: the arm reaches out toward the upper, middle,
or lower part of the board. With no aim the arm is raised beside the head, as in the first
scene prototype. It is drawn
at 2x and scaled down so its edges blend with the green, and encoded with H.264 like a real
plate, which gives the keyer the same soft edges and color noise it will see from HeyGen.
It is only for tests and the offline demo. It is not an avatar and is never sent anywhere.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

GREEN = (0, 255, 0)
SKIN = (222, 170, 138)
HAIR = (54, 38, 30)
SHIRT = (40, 66, 118)


# Elbow, wrist, and fingertip heights (1080p pixels) for an arm extended toward the board.
_REACH = {
    "upper": (520, 410, 350),
    "middle": (640, 610, 600),
    "lower": (760, 800, 840),
}


def draw_frame(
    width: int, height: int, t: float, side: str = "left", aim: str | None = None
) -> tuple[Image.Image, tuple[float, float]]:
    """One frame, plus the fingertip position in 0..1 coordinates. `side` is the pointing arm."""
    ss = 2
    W, H = width * ss, height * ss
    image = Image.new("RGB", (W, H), GREEN)
    d = ImageDraw.Draw(image)
    s = -1 if side == "left" else 1  # which way the pointing arm reaches
    u = height / 1080.0  # one "unit" is a pixel of a 1080p frame; ss then scales it to the drawing canvas
    bob = math.sin(2 * math.pi * 0.7 * t)
    cx = W / 2 + 4 * u * ss * math.sin(2 * math.pi * 0.35 * t)

    def pt(dx: float, y: float) -> tuple[float, float]:
        return (cx + dx * u * ss, y * u * ss)

    # Body and the arm that hangs at the side.
    d.rounded_rectangle((*pt(-225, 560), *pt(225, 1400)), radius=100 * u * ss, fill=SHIRT)
    d.line((*pt(-s * 205, 600), *pt(-s * 245, 960)), fill=SHIRT, width=int(74 * u * ss))
    d.ellipse((*pt(min(-s * 270, -s * 220), 940), *pt(max(-s * 270, -s * 220), 1000)), fill=SKIN)
    # Neck, head, hair.
    d.rectangle((*pt(-42, 430), *pt(42, 580)), fill=SKIN)
    d.ellipse((*pt(-92, 175), *pt(92, 440)), fill=SKIN)
    d.pieslice((*pt(-98, 160), *pt(98, 380)), 180, 360, fill=HAIR)
    d.rectangle((*pt(-98, 255), *pt(-86, 330)), fill=HAIR)
    d.rectangle((*pt(86, 255), *pt(98, 330)), fill=HAIR)
    # Face: eyes and a mouth that opens and closes as if speaking.
    for ex in (-34, 34):
        d.ellipse((*pt(ex - 7, 300), *pt(ex + 7, 316)), fill=(36, 28, 26))
        d.line((*pt(ex - 16, 282), *pt(ex + 16, 280)), fill=HAIR, width=int(5 * u * ss))
    mouth = 4 + 12 * (0.5 + 0.5 * math.sin(2 * math.pi * 3.1 * t))
    d.ellipse((*pt(-20, 372 - mouth / 2), *pt(20, 372 + mouth / 2)), fill=(120, 52, 52))
    # Pointing arm: shoulder to elbow to wrist, then a raised index finger.
    sway = 6 * bob
    shoulder = pt(s * 200, 610)
    if aim in _REACH:
        ey, wy, fy = _REACH[aim]
        elbow = pt(s * 360, ey + sway / 2)
        wrist = pt(s * 500, wy + sway)
        finger = pt(s * 575, fy + sway + (fy - wy) * 0.1)
    else:
        elbow = pt(s * 300, 780)
        wrist = pt(s * 322, 560 + sway)
        finger = pt(s * 342, 470 + sway)
    width_arm = int(70 * u * ss)
    d.line((*shoulder, *elbow), fill=SHIRT, width=width_arm)
    d.line((*elbow, *wrist), fill=SHIRT, width=width_arm)
    d.ellipse((elbow[0] - width_arm / 2, elbow[1] - width_arm / 2, elbow[0] + width_arm / 2, elbow[1] + width_arm / 2), fill=SHIRT)
    d.ellipse((wrist[0] - 34 * u * ss, wrist[1] - 34 * u * ss, wrist[0] + 34 * u * ss, wrist[1] + 34 * u * ss), fill=SKIN)
    d.line((*wrist, *finger), fill=SKIN, width=int(22 * u * ss))
    d.ellipse((finger[0] - 11 * u * ss, finger[1] - 11 * u * ss, finger[0] + 11 * u * ss, finger[1] + 11 * u * ss), fill=SKIN)
    tip = (finger[0] / ss / width, (finger[1] - 8 * u * ss) / ss / height)
    return image.resize((width, height), Image.LANCZOS), tip


def make_plate(
    dest: Path,
    *,
    seconds: float = 6.0,
    width: int = 1920,
    height: int = 1080,
    fps: int = 25,
    side: str = "left",
    aim: str | None = None,
) -> tuple[float, float]:
    """Write a green-screen mp4 with silent audio. Returns the fingertip in 0..1 coordinates."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to build a demo plate.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
            "-map", "0:v", "-map", "1:a", "-shortest",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", str(dest),
        ],
        stdin=subprocess.PIPE,
    )
    tip = (0.5, 0.5)
    try:
        for i in range(int(seconds * fps)):
            frame, point = draw_frame(width, height, i / fps, side, aim)
            if i == 0:
                tip = point
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
        process.wait()
    if process.returncode != 0:
        raise RuntimeError("ffmpeg could not write the demo plate.")
    return tip
