#!/usr/bin/env python3
"""Submit a reviewed script to the HeyGen sample avatar and download the mp4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.archive import archive_lesson
from expressive_avatars.blackboard import draw_blackboard
from expressive_avatars.config import Settings
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.scripting import PromptRejected, ensure_allowed, lesson_steps, video_title


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "review",
        nargs="?",
        type=Path,
        help="Review JSON from refine_prompt.py. Defaults to OUTPUT_DIR/review.json",
    )
    parser.add_argument("--script", help="Replace the spoken script in the review file")
    parser.add_argument("--yes", action="store_true", help="Submit without asking for confirmation")
    args = parser.parse_args()

    settings = Settings.from_env()
    review_path = args.review or (settings.output_dir / "review.json")
    if not review_path.is_file():
        print(f"No review file at {review_path}. Run scripts/refine_prompt.py first.", file=sys.stderr)
        return 1
    review = json.loads(review_path.read_text())
    script = (args.script or review.get("script_text") or "").strip()
    if not script:
        print("The review has an empty script.", file=sys.stderr)
        return 1
    try:
        ensure_allowed(script)
    except PromptRejected as exc:
        print(str(exc), file=sys.stderr)
        return 2

    steps, clipped = lesson_steps(script, settings.max_seconds)
    if not steps:
        print("The script has no text to put on the blackboard.", file=sys.stderr)
        return 1
    script = " ".join(step["speech"] for step in steps)
    original = review.get("original_prompt") or script
    print(f"Avatar: {settings.avatar_name} ({settings.avatar_id})")
    print(f"Engine: {settings.engine}")
    print(f"Voice: {settings.voice_id}")
    print("Background: one blackboard image with the chalk lines already on it.")
    print(f"Length: about {settings.max_seconds} seconds of speech.")
    if clipped:
        print("The script was shortened to stay inside that limit.")
    print("Billing: HeyGen charges this render by the second. There is no free test video.")
    print("Pointing:")
    for step in steps:
        print(f"  - {step['board']}")
    print("Motion:")
    for step in steps:
        print(f"  Step {step['index']}: {step['motion']}")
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
    try:
        asset_id = client.upload_image(draw_blackboard(steps))
        created = client.create_lesson(
            steps=steps,
            avatar_id=settings.avatar_id,
            voice_id=settings.voice_id,
            title=video_title(original),
            asset_id=asset_id,
            aspect_ratio=settings.aspect_ratio,
            resolution=settings.resolution,
            engine=settings.engine,
        )
        video_id = created.get("id")
        if not video_id:
            print(f"HeyGen did not return a video ID: {created}", file=sys.stderr)
            return 1
        print(f"Rendering the lesson on the blackboard ({video_id})…")

        def report(video: dict) -> None:
            print(f"  status: {video.get('status')}")

        finished = client.wait_until_complete(
            video_id,
            timeout_seconds=settings.timeout_seconds,
            poll_seconds=settings.poll_seconds,
            on_status=report,
        )
        destination = settings.output_dir / "lesson.mp4"
        client.download(finished["video_url"], destination)
        archived = archive_lesson(
            settings.output_dir,
            destination,
            {
                "video_id": video_id,
                "original_prompt": original,
                "script_text": script,
                "motion": steps[0]["motion"],
                "steps": steps,
            },
        )
    except HeyGenError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Saved {destination}")
    print(f"Archived {archived}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
