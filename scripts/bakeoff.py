#!/usr/bin/env python3
"""Phase 2 bakeoff: score pose-conditioned backends with Phase 0 quality checks.

Runs the synthetic backend by default (free). Pass --backends to include others
when their adapters / API keys are configured.

Example:
  python scripts/bakeoff.py
  python scripts/bakeoff.py --backends synthetic,wan --seconds 3
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from expressive_avatars.motion import plan_motion
from expressive_avatars.quality import evaluate_video
from expressive_avatars.renderers.pose_video import BAKEOFF_BACKENDS, PoseVideoRenderer
from expressive_avatars.renderers.base import RenderRequest
from expressive_avatars.scripting import SAMPLE_PROMPT, lesson_steps
from expressive_avatars.timeline import build_timeline
from expressive_avatars.tts import synthesize


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pose-renderer bakeoff")
    parser.add_argument("--backends", default="synthetic", help="Comma-separated backend names")
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--json", type=Path, help="Write results JSON")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    args = parser.parse_args(argv)

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    for name in backends:
        if name not in BAKEOFF_BACKENDS:
            print(f"Unknown backend {name!r}. Choose from {BAKEOFF_BACKENDS}", file=sys.stderr)
            return 1

    steps, _ = lesson_steps(SAMPLE_PROMPT, max(1, int(args.seconds * 2)))
    timeline = build_timeline(steps, duration=args.seconds)
    targets = {s["index"]: (0.28, 0.38) for s in steps}
    pose = plan_motion(timeline, width=args.width, height=args.height, fps=12.0, targets=targets)

    results = []
    with tempfile.TemporaryDirectory(prefix="ea-bakeoff-") as tmp:
        tmp_path = Path(tmp)
        speech = synthesize(timeline.script_text, tmp_path / "speech.wav", backend="silent")
        for name in backends:
            work = tmp_path / name
            work.mkdir()
            renderer = PoseVideoRenderer(backend=name)
            result = renderer.render(
                RenderRequest(
                    script_text=timeline.script_text,
                    audio_path=speech.path,
                    timeline=timeline,
                    pose_track=pose,
                    work_dir=work,
                )
            )
            report = evaluate_video(result.plate).to_dict()
            entry = {"backend": name, "plate": str(result.plate), "quality": report}
            results.append(entry)
            print(
                f"{name}: cuts={report['cut_spikes']} "
                f"lip={report['lip_sync_score']}({report['lip_sync_method']}) "
                f"flagged={report['flagged']}"
            )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"results": results}, indent=2) + "\n")
        print(f"Wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
