#!/usr/bin/env python3
"""Run Phase 0 quality checks over a fixed lesson set or given MP4 paths.

Examples:
  python scripts/eval.py
  python scripts/eval.py outputs/lesson.mp4 outputs/other.mp4
  python scripts/eval.py --synthetic   # build short synthetic plates and score them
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

from expressive_avatars.quality import evaluate_video, evaluate_lesson_outputs
from expressive_avatars.scripting import SAMPLE_PROMPT, lesson_steps


# Fixed reference lessons used when no paths are passed.
REFERENCE_LESSONS = [
    {
        "id": "momentum-cradle",
        "prompt": SAMPLE_PROMPT,
        "glob": "outputs/**/*momentum*.mp4",
    },
    {
        "id": "sample-latest",
        "prompt": SAMPLE_PROMPT,
        "glob": "outputs/*.mp4",
    },
]


def _collect_videos(paths: list[str], limit: int = 10) -> list[Path]:
    found: list[Path] = []
    for raw in paths:
        path = Path(raw)
        if path.is_file() and path.suffix.lower() == ".mp4":
            found.append(path)
    if found:
        return found[:limit]
    # Prefer finished lesson files in outputs/, skip per-plate and build clips.
    outputs = ROOT / "outputs"
    candidates = sorted(
        [
            p for p in outputs.glob("*.mp4")
            if "-build" not in str(p) and p.parent.name != "old"
        ],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[:limit]


def _run_synthetic(workdir: Path) -> list[Path]:
    from expressive_avatars.scene.synthetic import make_plate

    steps, _ = lesson_steps(SAMPLE_PROMPT, 10)
    paths = []
    for i, step in enumerate(steps):
        dest = workdir / f"synthetic-{i}.mp4"
        make_plate(dest, seconds=2.0, width=640, height=360)
        paths.append(dest)
    # Also a joined-looking single take.
    single = workdir / "synthetic-continuous.mp4"
    make_plate(single, seconds=4.0, width=640, height=360)
    paths.append(single)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 0 quality evaluation")
    parser.add_argument("videos", nargs="*", help="MP4 paths to score")
    parser.add_argument("--synthetic", action="store_true", help="Score short synthetic plates")
    parser.add_argument("--json", type=Path, help="Write full report JSON here")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)

    if args.synthetic:
        with tempfile.TemporaryDirectory(prefix="ea-eval-") as tmp:
            videos = _run_synthetic(Path(tmp))
            reports = evaluate_lesson_outputs(videos)
    else:
        videos = _collect_videos(args.videos, limit=args.limit)
        if not videos:
            print("No videos found. Pass MP4 paths or use --synthetic.", file=sys.stderr)
            return 1
        reports = evaluate_lesson_outputs(videos)

    flagged = sum(1 for r in reports if r.get("flagged"))
    print(f"Scored {len(reports)} video(s); {flagged} flagged.")
    for report in reports:
        path = Path(report["path"]).name
        print(
            f"  {path}: offset={report['av_offset_ms']}ms "
            f"cuts={report['cut_spikes']} "
            f"lip={report['lip_sync_score']}({report['lip_sync_method']}) "
            f"point_px={report['pointing_mean_px']} "
            f"{'FLAG' if report['flagged'] else 'ok'}"
        )
        for warning in report.get("warnings") or []:
            print(f"    - {warning}")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"reports": reports}, indent=2) + "\n")
        print(f"Wrote {args.json}")
    return 0 if flagged == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
