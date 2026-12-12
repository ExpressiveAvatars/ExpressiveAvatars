#!/usr/bin/env python3
"""Run the scene integration on a stand-in avatar. No HeyGen call, no credits spent.

It builds a green-screen plate with a simple illustrated figure for each lesson step, asks the
scene director for a plan (a Claude call when ANTHROPIC_API_KEY is set, offline rules when not),
and composites everything with the same code the real pipeline uses. Use it to see the board,
the props, and the keying before paying for a real render.

    python scripts/scene_demo.py
    python scripts/scene_demo.py --prompt "Step 1: ... Step 2: ..." --side right --width 1280

By default the stand-in reaches toward the upper, middle, then lower board, like the expressive
motion prompts sent to HeyGen. Pass --pose raised for the arm raised beside the head.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.config import Settings
from expressive_avatars.scene.director import SceneDirector
from expressive_avatars.scene.render import integrate_lesson
from expressive_avatars.scene.synthetic import make_plate
from expressive_avatars.scripting import SAMPLE_PROMPT, lesson_steps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default=SAMPLE_PROMPT, help="Lesson text with up to three 'step N' parts")
    parser.add_argument("--seconds", type=float, default=4.0, help="Length of each stand-in plate")
    parser.add_argument("--width", type=int, default=1920, help="Frame width. 1280 renders faster")
    parser.add_argument("--side", choices=("left", "right"), default="left", help="Which arm points")
    parser.add_argument("--pose", choices=("reach", "raised"), default="reach", help="Stand-in arm pose")
    parser.add_argument("--out", type=Path, help="Output folder. Defaults to OUTPUT_DIR/scene_demo")
    parser.add_argument("--plate", type=Path, nargs="+", help="Real green-screen plates from HeyGen, one per step. Skips the stand-in avatar")
    parser.add_argument("--offline", action="store_true", help="Skip the Claude call even if a key is set")
    args = parser.parse_args()

    settings = Settings.from_env()
    out = args.out or settings.output_dir / "scene_demo"
    out.mkdir(parents=True, exist_ok=True)
    height = args.width * 9 // 16

    steps, _ = lesson_steps(args.prompt, settings.max_seconds)
    if not steps:
        print("The prompt has no lesson text.", file=sys.stderr)
        return 1

    director = SceneDirector("" if args.offline else settings.anthropic_api_key, settings.anthropic_model)
    plan = director.plan(steps, prompt=args.prompt)
    print(f"Scene plan from: {plan['source']}" + (f" ({plan['model']})" if plan["model"] else ""))
    for note in plan["notes"]:
        print(f"  note: {note}")
    for item in plan["steps"]:
        props = ", ".join(prop["kind"] for prop in item["props"]) or "no props"
        print(f"  step {item['index']}: {item['title']} | {' / '.join(item['lines'])} | {props}")
    (out / "scene_plan.json").write_text(json.dumps(plan, indent=2) + "\n")

    plates, tips = [], {}
    if args.plate:
        from expressive_avatars.composite import detect_fingertip

        if len(args.plate) < len(steps):
            print(f"Pass {len(steps)} plates, one per step.", file=sys.stderr)
            return 1
        plates = list(args.plate[: len(steps)])
    aims = ["upper", "middle", "lower"] if len(steps) >= 3 else ["upper", "middle"][: len(steps)]
    for position, step in enumerate([] if args.plate else steps):
        plate = out / f"plate-{step['index']}.mp4"
        aim = aims[min(position, len(aims) - 1)] if args.pose == "reach" else None
        tips[plate] = make_plate(plate, seconds=args.seconds, width=args.width, height=height, side=args.side, aim=aim)
        plates.append(plate)

    lesson = out / "lesson_scene.mp4"
    result = integrate_lesson(
        plates, steps, lesson, scene=plan, work=out / "build",
        fingertip_at=(detect_fingertip if args.plate else (lambda path, _work: tips[path])),
    )
    (out / "quality.json").write_text(json.dumps(result["quality"], indent=2) + "\n")
    for report in result["quality"]:
        flag = "NEEDS A LOOK" if report["flagged"] else "ok"
        print(f"  step {report['index']}: {flag}, text on the {report['side']}, overlap {report['overlap']}, {report['render_seconds']}s")
        for warning in report["warnings"]:
            print(f"    - {warning}")

    sheet = out / "stills.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-i", str(lesson),
            "-vf", "select='not(mod(n,40))',scale=640:-1,tile=3x2", "-frames:v", "1", str(sheet),
        ],
        check=False,
    )
    print(f"Saved {lesson}")
    if sheet.is_file():
        print(f"Saved {sheet}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
