#!/usr/bin/env python3
"""Submit a reviewed script to a Synthesia personal avatar and download the mp4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.config import Settings
from expressive_avatars.scripting import PromptRejected, ensure_allowed, video_description, video_title
from expressive_avatars.synthesia_client import SynthesiaClient, SynthesiaError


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

    original = review.get("original_prompt") or script
    notes = review.get("direction_notes") or []
    overlays = review.get("overlay_text") or []
    print(f"Avatar: {settings.avatar_id or '(missing — set SYNTHESIA_AVATAR_ID)'}")
    print(f"Background: {settings.background}")
    print("Mode: watermarked test" if settings.test else "Mode: billed render")
    if notes:
        print("Direction notes kept out of the script:")
        for note in notes:
            print(f"  - {note}")
    if overlays:
        print("Overlay after render: " + ", ".join(overlays))
    print("\nSpoken script:\n")
    print(script)

    if not args.yes:
        if not sys.stdin.isatty():
            print("\nRe-run with --yes to submit from a non-interactive shell.", file=sys.stderr)
            return 1
        answer = input("\nSubmit this script to Synthesia? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Not submitted. Edit the review JSON, or pass --script, and run this again.")
            return 0

    client = SynthesiaClient(settings.api_key)
    try:
        created = client.create_video(
            script_text=script,
            avatar_id=settings.avatar_id,
            background=settings.background,
            title=video_title(original),
            description=video_description(notes, overlays),
            test=settings.test,
            visibility=settings.visibility,
            aspect_ratio=settings.aspect_ratio,
            voice=settings.voice,
        )
        video_id = created.get("id")
        if not video_id:
            print(f"Synthesia did not return a video ID: {created}", file=sys.stderr)
            return 1
        print(f"Rendering {video_id}…")

        def report(video: dict) -> None:
            print(f"  status: {video.get('status')}")

        finished = client.wait_until_complete(
            video_id,
            timeout_seconds=settings.timeout_seconds,
            poll_seconds=settings.poll_seconds,
            on_status=report,
        )
        destination = settings.output_dir / f"{video_id}.mp4"
        client.download(finished["download"], destination)
    except SynthesiaError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"Saved {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
