#!/usr/bin/env python3
"""Try chalk writing without a new HeyGen render.

With plates you already downloaded (one per step, in order):

    python scripts/preview_chalk.py outputs/<plate-1>.mp4 outputs/<plate-2>.mp4 outputs/<plate-3>.mp4

With no plates, --demo builds stand-in green-screen plates (a gray figure whose hand
rises and falls) so the board, timing and keying can be checked for free.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.chalk import HandTrack, assemble_chalk_lesson, track_hand  # noqa: E402
from expressive_avatars.composite import CompositeError  # noqa: E402
from expressive_avatars.scripting import lesson_steps  # noqa: E402

DEMO_PROMPT = (
    "Point to step 1 on the blackboard: momentum is p = mv. "
    "Then point to step 2: force changes momentum, F = m*a. "
    "Then point to step 3: the cradle keeps moving, KE = (1/2)*m*v^2."
)
# Stand-in figure in normalized frame coordinates: body box, and the hand when raised.
_BODY = (0.40, 0.18, 0.66, 1.0)
_HAND_UP = (0.43, 0.42)
_HAND_DOWN = (0.43, 0.82)
# Seconds per plate, and when the stand-in hand is up within it.
_DEMO_SECONDS = 4.0
_RAISES = ((0.4, 1.9), (2.4, 3.4))


def _demo_plate(dest: Path, seconds: float = _DEMO_SECONDS) -> None:
    """A green plate with a gray figure and a hand that rises during _RAISES, plus a tone."""
    w, h = 1920, 1080
    left, top, right, bottom = (int(_BODY[0] * w), int(_BODY[1] * h), int(_BODY[2] * w), int(_BODY[3] * h))
    up = "+".join(f"between(t,{start},{end})" for start, end in _RAISES)
    hand_x = int(_HAND_UP[0] * w) - 30
    head = 150
    drawing = ",".join(
        [
            f"drawbox=x={left}:y={top + head * 2}:w={right - left}:h={bottom - top - head * 2}:color=0x5a6472:t=fill",
            f"drawbox=x={(left + right) // 2 - head // 2 - 10}:y={top}:w={head + 20}:h={head * 2 - 20}:color=0xc89f80:t=fill",
            f"drawbox=x={hand_x}:y={int(_HAND_UP[1] * h) - 30}:w=60:h=60:color=0xd8b090:t=fill:enable='{up}'",
            f"drawbox=x={hand_x}:y={int(_HAND_DOWN[1] * h) - 30}:w=60:h=60:color=0xd8b090:t=fill:enable='not({up})'",
        ]
    )
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=0x00FF00:s={w}x{h}:r=25:d={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}",
            "-vf", drawing,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(dest),
        ],
        check=True,
        capture_output=True,
    )


def _demo_track(_plate: Path, _work: Path) -> HandTrack:
    """What the hand tracker would report for a demo plate."""
    samples = []
    for index in range(int(_DEMO_SECONDS * 8)):
        t = index / 8
        up = any(start <= t < end for start, end in _RAISES)
        samples.append((t, _HAND_UP if up else _HAND_DOWN))
    return HandTrack(samples=samples, body=_BODY)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("plates", nargs="*", type=Path, help="Green-screen plates, one per step, in order")
    parser.add_argument("--prompt", default=DEMO_PROMPT, help="Lesson text with 'step 1/2/3' markers")
    parser.add_argument("--out", type=Path, default=Path("outputs/chalk-preview.mp4"))
    parser.add_argument("--demo", action="store_true", help="Build stand-in plates instead of using real ones")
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
    try:
        result = assemble_chalk_lesson(plates, steps, args.out, work=work, track_at=tracker)
    except CompositeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for placed in result["placed"]:
        pace = "following the hand" if placed["paced_by_hand"] else "at an even pace"
        print(f"Step {placed['index']}: wrote for {placed['writing_seconds']}s, {pace}")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
