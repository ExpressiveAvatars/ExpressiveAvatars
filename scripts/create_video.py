#!/usr/bin/env python3
"""Submit a reviewed lesson plan to HeyGen and composite the plates onto the chalk-board scene."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.composite import CompositeError, assemble_lesson
from expressive_avatars.config import Settings
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.archive import archive_lesson
from expressive_avatars.scene.director import SceneDirector
from expressive_avatars.scene.plan import validate_plan
from expressive_avatars.scene.render import integrate_lesson
from expressive_avatars.scripting import (
    PromptRejected,
    ensure_allowed,
    lesson_steps,
    normalize_steps,
    video_title,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "review",
        nargs="?",
        type=Path,
        help="Review JSON from refine_prompt.py. Defaults to OUTPUT_DIR/review.json",
    )
    parser.add_argument("--script", help="Replace the spoken script in the review file")
    parser.add_argument("--no-scene", action="store_true", help="Use the original single-board composite")
    parser.add_argument("--yes", action="store_true", help="Submit without asking for confirmation")
    args = parser.parse_args()

    settings = Settings.from_env()
    review_path = args.review or (settings.output_dir / "review.json")
    if not review_path.is_file():
        print(f"No review file at {review_path}. Run scripts/refine_prompt.py first.", file=sys.stderr)
        return 1
    review = json.loads(review_path.read_text())
    max_seconds = review.get("max_seconds") or settings.max_seconds

    try:
        if args.script:
            script_override = args.script.strip()
            ensure_allowed(script_override)
            steps, clipped = lesson_steps(script_override, max_seconds)
        elif isinstance(review.get("steps"), list) and review["steps"]:
            for item in review["steps"]:
                if isinstance(item, dict):
                    for key in ("board", "text", "speech", "motion"):
                        if isinstance(item.get(key), str) and item[key]:
                            ensure_allowed(item[key])
            steps, clipped = normalize_steps(review["steps"], max_seconds)
        else:
            script_text = (review.get("script_text") or "").strip()
            ensure_allowed(script_text)
            steps, clipped = lesson_steps(script_text, max_seconds)
    except PromptRejected as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if not steps:
        print("The review has no blackboard steps or spoken script.", file=sys.stderr)
        return 1

    script = " ".join(step["speech"] for step in steps)
    original = review.get("title") or review.get("original_prompt") or script
    print(f"Avatar: {settings.avatar_name} ({settings.avatar_id})")
    print(f"Engine: {settings.engine}")
    print(f"Voice: {settings.voice_id}")
    print(f"Plates: {len(steps)} green-screen render(s), arm extended toward the board. The scene is composited afterward.")
    print(f"Length: up to {max_seconds} seconds of speech.")
    if clipped:
        print("The script was shortened to stay inside that limit.")
    print("Billing: HeyGen charges this render by the second. There is no free test video.")
    print("Pointing:")
    for step in steps:
        print(f"  - {step['board']}")
        print(f"    {step['motion']}")
    print("\nSpoken script:\n")
    print(script)

    if not args.yes:
        if not sys.stdin.isatty():
            print("\nRe-run with --yes to submit from a non-interactive shell.", file=sys.stderr)
            return 1
        answer = input("\nSubmit this script to HeyGen? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Not submitted. Edit the review JSON, or pass --script, and run this again.")
            return 0

    client = HeyGenClient(settings.api_key)
    settings.output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    try:
        for step in steps:
            created = client.create_plate(
                script_text=step["speech"],
                avatar_id=settings.avatar_id,
                voice_id=settings.voice_id,
                title=f"{video_title(original)} step {step['index']}",
                aspect_ratio=settings.aspect_ratio,
                resolution=settings.resolution,
                engine=settings.engine,
                motion_prompt=step["motion"],
            )
            video_id = created.get("id")
            if not video_id:
                print(f"HeyGen did not return a video ID: {created}", file=sys.stderr)
                return 1
            print(f"Rendering plate {step['index']} ({video_id})…")

            def report(video: dict) -> None:
                print(f"  status: {video.get('status')}")

            finished = client.wait_until_complete(
                video_id,
                timeout_seconds=settings.timeout_seconds,
                poll_seconds=settings.poll_seconds,
                on_status=report,
            )
            path = settings.output_dir / f"{video_id}.mp4"
            client.download(finished["video_url"], path)
            paths.append(path)
        destination = settings.output_dir / "lesson.mp4"
        meta = {"title": original, "script_text": script, "steps": steps}
        if args.no_scene or not settings.scene_integration:
            assemble_lesson(paths, steps, destination)
        else:
            plan = review.get("scene")
            try:
                plan = validate_plan(plan, steps, source=(plan or {}).get("source", "offline"))
            except (ValueError, AttributeError):
                description = review.get("description") or review.get("original_prompt") or script
                plan = SceneDirector(settings.anthropic_api_key, settings.anthropic_model).plan(steps, [], description)
            report = integrate_lesson(paths, steps, destination, scene=plan)
            meta.update(scene=plan, quality=report["quality"])
            for item in report["quality"]:
                for warning in item["warnings"]:
                    print(f"  step {item['index']}: {warning}")
        archived = archive_lesson(settings.output_dir, destination, meta)
        print(f"History copy: {archived}")
    except (HeyGenError, CompositeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Saved {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
