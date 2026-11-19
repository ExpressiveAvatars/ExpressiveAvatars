#!/usr/bin/env python3
"""Check a reference clip against Synthesia's personal-avatar footage rules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expressive_avatars.footage import validate_footage


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("footage", type=Path, help="Path to a .mp4, .mov, or .webm clip")
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    args = parser.parse_args()
    report = validate_footage(args.footage)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"File: {report.path}")
        if report.duration_seconds is not None:
            print(f"Duration: {report.duration_seconds:.1f} seconds")
        print(f"Size: {report.size_bytes} bytes")
        for error in report.errors:
            print(f"Error: {error}")
        for warning in report.warnings:
            print(f"Note: {warning}")
        print("Ready to upload in Synthesia." if report.ok else "Fix the errors before uploading.")
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
