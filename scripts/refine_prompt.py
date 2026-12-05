#!/usr/bin/env python3
"""Tokenize a lesson prompt with BERT and write a script for review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.archive import archive_record
from expressive_avatars.bert_prompt import PromptRejected, get_identifier
from expressive_avatars.config import Settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt", help="Lesson prompt, including the actions you want")
    source.add_argument("--prompt-file", type=Path, help="Text file containing the prompt")
    parser.add_argument(
        "--out",
        type=Path,
        help="Where to write the review JSON. Defaults to OUTPUT_DIR/review.json",
    )
    args = parser.parse_args()
    settings = Settings.from_env()
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text()
    try:
        identifier = get_identifier(
            model_name=settings.bert_model,
            device=settings.bert_device,
            action_threshold=settings.action_threshold,
            object_threshold=settings.object_threshold,
        )
        review = identifier.analyze(prompt)
    except PromptRejected as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    destination = args.out or (settings.output_dir / "review.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(review, indent=2) + "\n")
    archived = archive_record(destination.parent, "review", review)

    print(f"Model: {review['model']}")
    print(f"Tokens: {len(review['tokens'])}")
    if review["actions"]:
        print("Actions: " + ", ".join(f"{item['label']} ({item['score']})" for item in review["actions"]))
    else:
        print("Actions: none")
    if review["objects"]:
        print("Objects: " + ", ".join(item["label"] for item in review["objects"]))
    if review["overlay_text"]:
        print("Overlay after render: " + ", ".join(review["overlay_text"]))
    if review["direction_notes"]:
        print("Direction notes:")
        for note in review["direction_notes"]:
            print(f"  - {note}")
    print("\nSpoken script:\n")
    print(review["script_text"])
    print(f"\nSaved {destination}")
    print(f"Archived {archived}")
    print(review["limitations"][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
