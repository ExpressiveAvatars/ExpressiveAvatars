#!/usr/bin/env python3
"""Generate a 3-stage HeyGen video prompt with Claude and write outputs/review.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.config import Settings
from expressive_avatars.archive import archive_record
from expressive_avatars.frontier_prompt import FrontierPrompter, FrontierPromptError
from expressive_avatars.scene.director import SceneDirector
from expressive_avatars.scripting import PromptRejected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="Topic or detailed description for the avatar video")
    source.add_argument("--prompt-file", type=Path, help="Text file containing the video description")
    parser.add_argument(
        "--expand",
        action="store_true",
        help="Use Claude to expand a brief topic into a detailed description first",
    )
    actions_group = parser.add_mutually_exclusive_group()
    actions_group.add_argument("--actions", help="Blackboard pointing actions (auto-suggested if omitted)")
    actions_group.add_argument("--actions-file", type=Path, help="Text file containing blackboard actions")
    parser.add_argument(
        "--max-seconds",
        type=int,
        help="Override HEYGEN_MAX_SECONDS speech budget",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Where to write the review JSON. Defaults to OUTPUT_DIR/review.json",
    )
    args = parser.parse_args()
    settings = Settings.from_env()
    max_seconds = args.max_seconds if args.max_seconds is not None else settings.max_seconds
    description = args.prompt if args.prompt is not None else args.prompt_file.read_text()
    actions_text = None
    if args.actions is not None:
        actions_text = args.actions
    elif args.actions_file is not None:
        actions_text = args.actions_file.read_text()

    prompter = FrontierPrompter(settings.anthropic_api_key, model=settings.anthropic_model)
    try:
        if args.expand:
            expanded = prompter.expand_description(description)
            description = expanded["description"]
        if not actions_text:
            suggested = prompter.suggest_actions(description)
            actions_text = suggested["actions_text"]
        review = prompter.build_video_prompt(
            description,
            actions_text,
            max_seconds=max_seconds,
        )
    except PromptRejected as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (FrontierPromptError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    destination = args.out or (settings.output_dir / "review.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if settings.scene_integration and review.get("steps"):
        review["scene"] = SceneDirector(settings.anthropic_api_key, settings.anthropic_model).plan(
            review["steps"], [], description
        )
    destination.write_text(json.dumps(review, indent=2) + "\n")
    archive_record(destination.parent, "review", review)

    print(f"Model: {review['model']}")
    print(f"Title: {review['title']}")
    print(f"\nVideo prompt:\n{review['video_prompt']}")
    print("\nBlackboard steps:")
    for step in review["steps"]:
        print(f"  - {step['board']}")
        print(f"    Speech: {step['speech']}")
        print(f"    Motion: {step['motion']}")
    print(f"\nSpoken script:\n{review['script_text']}")
    scene = review.get("scene")
    if scene:
        source = f"planned by {scene.get('model')}" if scene.get("source") == "claude" else "offline rules"
        print(f"\nScene plan ({source}):")
        for item in scene["steps"]:
            props = ", ".join(p["kind"] for p in item["props"]) or "none"
            print(f"  - {item['title']}: {' / '.join(item['lines'])} | props: {props}")
    print(f"\nSaved {destination}")
    print(review["limitations"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
