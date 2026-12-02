#!/usr/bin/env python3
"""Re-composite already-downloaded green plates as a walking lesson. No HeyGen call."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.composite import assemble_lesson
from expressive_avatars.staging import walk_paths

SAMPLE_LINES = [
    "momentum is mass times velocity",
    "force changes momentum",
    "the cradle keeps moving",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plates", nargs="+", type=Path, help="Green-screen plate mp4s from outputs/, one per step")
    parser.add_argument(
        "--text",
        action="append",
        help="Board line for each step, in order. Repeat once per plate. Defaults to the sample lesson",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/walk-demo.mp4"))
    args = parser.parse_args()

    lines = args.text or SAMPLE_LINES
    if len(lines) < len(args.plates):
        parser.error(f"Give a --text line for each of the {len(args.plates)} plates.")
    steps = [
        {"index": index + 1, "text": text, "board": f"Step {index + 1}: {text}", "path": path}
        for index, (text, path) in enumerate(zip(lines, walk_paths(len(args.plates))))
    ]
    result = assemble_lesson(args.plates, steps, args.out)
    print(f"Saved {args.out}")
    for placed in result["placed"]:
        print(
            f"  step {placed['index']}: rendered hand {placed['rendered_pointing'] or 'centered'}"
            f"{', mirrored' if placed['mirrored'] else ''} -> points {placed['pointing'] or 'centered'}"
            f"{' (raised)' if placed['raised'] else ''}, stands at x={placed['path']['rest'][0]}, "
            f"walk {placed['walk_seconds']}s, avatar {placed['avatar']}, text {placed['text_box']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
