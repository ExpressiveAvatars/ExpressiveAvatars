#!/usr/bin/env python3
"""Try chalk writing without a new HeyGen render.

With plates you already downloaded (one per step, in order):

    python scripts/preview_chalk.py outputs/<plate-1>.mp4 outputs/<plate-2>.mp4 outputs/<plate-3>.mp4

With no plates, --demo builds stand-in green-screen plates (a simple figure with its
arms at its sides, swaying slightly) so the board, the arm and the keying can be
checked for free. --mode reveal uses the earlier pointing-hand reveal instead.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

from expressive_avatars.chalk import HandTrack, assemble_chalk_lesson, track_hand  # noqa: E402
from expressive_avatars.composite import CompositeError  # noqa: E402
from expressive_avatars.scripting import lesson_steps  # noqa: E402
from expressive_avatars.writing import assemble_written_lesson  # noqa: E402

DEMO_PROMPT = (
    "Point to step 1 on the blackboard: momentum is p = mv. "
    "Then point to step 2: force changes momentum, F = m*a. "
    "Then point to step 3: the cradle keeps moving."
)
W, H = 1920, 1080
FPS = 25
DEMO_SECONDS = 4.5
# Stand-in figure, in pixels, before sway.
CENTER_X = 1180
SHOULDER_Y = 470
SHOULDER_HALF = 175
UPPER = 230
FORE = 215
HAND = 95
ARM_R = 34
SKIN = (214, 170, 140)
SHIRT = (64, 92, 132)


def _sway(t: float) -> float:
    return 6 * math.sin(t * 1.7)


def _pose(t: float) -> dict[int, tuple[float, float]]:
    """Landmarks the stand-in figure would have, normalized, as MediaPipe numbers them."""
    dx = _sway(t)
    points = {}
    for side, (shoulder, elbow, wrist, index, hip) in (
        (-1, (12, 14, 16, 20, 24)),
        (1, (11, 13, 15, 19, 23)),
    ):
        x = CENTER_X + dx + side * SHOULDER_HALF
        out = side * 14  # arms hang slightly away from the body
        points[shoulder] = (x, SHOULDER_Y)
        points[elbow] = (x + out, SHOULDER_Y + UPPER)
        points[wrist] = (x + out * 1.6, SHOULDER_Y + UPPER + FORE)
        points[index] = (x + out * 1.8, SHOULDER_Y + UPPER + FORE + HAND / 1.6)
        points[hip] = (x - side * 25, H + 80)
    return {key: (x / W, y / H) for key, (x, y) in points.items()}


def _figure(t: float) -> Image.Image:
    image = Image.new("RGB", (W, H), (0, 255, 0))
    draw = ImageDraw.Draw(image)
    pose = {key: (x * W, y * H) for key, (x, y) in _pose(t).items()}
    cx = CENTER_X + _sway(t)
    # Torso and neck.
    draw.rounded_rectangle((cx - SHOULDER_HALF - 20, SHOULDER_Y - 40, cx + SHOULDER_HALF + 20, H + 40), 70, fill=SHIRT)
    draw.rectangle((cx - 38, SHOULDER_Y - 110, cx + 38, SHOULDER_Y - 30), fill=SKIN)
    draw.polygon([(cx - 60, SHOULDER_Y - 40), (cx + 60, SHOULDER_Y - 40), (cx, SHOULDER_Y + 40)], fill=(236, 236, 230))
    # Head.
    draw.ellipse((cx - 85, SHOULDER_Y - 330, cx + 85, SHOULDER_Y - 95), fill=SKIN)
    draw.ellipse((cx - 92, SHOULDER_Y - 345, cx + 92, SHOULDER_Y - 235), fill=(60, 42, 30))
    for eye in (-36, 36):
        draw.ellipse((cx + eye - 9, SHOULDER_Y - 225, cx + eye + 9, SHOULDER_Y - 210), fill=(40, 30, 25))
    mouth = 6 + 6 * abs(math.sin(t * 9))
    draw.ellipse((cx - 24, SHOULDER_Y - 165, cx + 24, SHOULDER_Y - 165 + mouth), fill=(120, 50, 50))
    # Arms: sleeve to the wrist, then the hand.
    for shoulder, elbow, wrist, index in ((12, 14, 16, 20), (11, 13, 15, 19)):
        a, b, c = pose[shoulder], pose[elbow], pose[wrist]
        tip = (c[0] + (pose[index][0] - c[0]) * 1.6, c[1] + (pose[index][1] - c[1]) * 1.6)
        for p, q, r in ((a, b, ARM_R), (b, c, ARM_R * 0.85)):
            draw.line([p, q], fill=tuple(int(v * 0.92) for v in SHIRT), width=int(2 * r))
            draw.ellipse((q[0] - r, q[1] - r, q[0] + r, q[1] + r), fill=tuple(int(v * 0.92) for v in SHIRT))
        draw.ellipse((a[0] - ARM_R, a[1] - ARM_R, a[0] + ARM_R, a[1] + ARM_R), fill=SHIRT)
        draw.line([c, tip], fill=SKIN, width=int(ARM_R * 1.4))
        draw.ellipse((tip[0] - ARM_R * 0.7, tip[1] - ARM_R * 0.7, tip[0] + ARM_R * 0.7, tip[1] + ARM_R * 0.7), fill=SKIN)
    return image.filter(ImageFilter.GaussianBlur(0.8))


def _demo_plate(dest: Path, seconds: float = DEMO_SECONDS) -> None:
    encoder = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(dest)],
        stdin=subprocess.PIPE,
    )
    for index in range(int(seconds * FPS)):
        encoder.stdin.write(_figure(index / FPS).tobytes())
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise CompositeError("Could not build the demo plate.")


def _demo_track(_plate: Path, _work: Path) -> HandTrack:
    """What the trackers report for a demo plate: the figure's pose and silhouette."""
    samples = [index / 8 for index in range(int(DEMO_SECONDS * 8))]
    body = ((CENTER_X - SHOULDER_HALF - 60) / W, (SHOULDER_Y - 345) / H, (CENTER_X + SHOULDER_HALF + 60) / W, 1.0)
    return HandTrack(samples=[(t, None) for t in samples], body=body, poses=[(t, _pose(t)) for t in samples])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plates", nargs="*", type=Path, help="Green-screen plates, one per step, in order")
    parser.add_argument("--prompt", default=DEMO_PROMPT, help="Lesson text with 'step 1/2/3' markers")
    parser.add_argument("--out", type=Path, default=Path("outputs/chalk-preview.mp4"))
    parser.add_argument("--demo", action="store_true", help="Build stand-in plates instead of using real ones")
    parser.add_argument("--mode", choices=("arm", "reveal"), default="arm", help="arm: the avatar writes. reveal: text appears as it points")
    args = parser.parse_args()

    steps, _clipped = lesson_steps(args.prompt, max_seconds=0)
    if not steps:
        print("The prompt has no text to write.", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    work = args.out.parent / f"{args.out.stem}-build"
    work.mkdir(parents=True, exist_ok=True)

    if args.demo:
        plates = []
        for index in range(len(steps)):
            plate = work / f"demo-plate-{index + 1}.mp4"
            _demo_plate(plate)
            plates.append(plate)
        tracker = _demo_track
    elif args.plates:
        plates = args.plates
        tracker = track_hand
    else:
        parser.error("give plate files, or --demo")
    if len(plates) < len(steps):
        print(f"Using the first {len(plates)} of {len(steps)} steps, one per plate.")
    assemble = assemble_written_lesson if args.mode == "arm" else assemble_chalk_lesson
    try:
        result = assemble(plates, steps, args.out, work=work, track_at=tracker)
    except CompositeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for placed in result["placed"]:
        details = ", ".join(f"{key}={value}" for key, value in placed.items() if key != "index")
        print(f"Step {placed['index']}: {details}")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
