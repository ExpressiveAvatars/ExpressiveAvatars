"""Timestamped copies of reviews and lessons, so a later run does not erase an earlier one."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def timestamp() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M-%S")


def history_dir(output_dir: Path) -> Path:
    path = output_dir / "history"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _unique(directory: Path, stamp: str, name: str, suffix: str) -> Path:
    candidate = directory / f"{stamp}-{name}{suffix}"
    index = 2
    while candidate.exists():
        candidate = directory / f"{stamp}-{index}-{name}{suffix}"
        index += 1
    return candidate


def archive_record(output_dir: Path, name: str, payload: dict) -> Path:
    """Write a JSON snapshot whose filename sorts by local time."""
    body = dict(payload)
    body.pop("saved_at", None)
    destination = _unique(history_dir(output_dir), timestamp(), name, ".json")
    record = {"saved_at": now_iso(), **body}
    destination.write_text(json.dumps(record, indent=2) + "\n")
    return destination


def archive_lesson(output_dir: Path, source: Path, meta: dict, name: str = "lesson") -> Path:
    """Copy a finished video and write a sidecar with the script and gesture that produced it."""
    destination = _unique(history_dir(output_dir), timestamp(), name, source.suffix)
    shutil.copy2(source, destination)
    body = dict(meta)
    body.pop("saved_at", None)
    body.pop("file", None)
    record = {"saved_at": now_iso(), "file": destination.name, **body}
    destination.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    return destination
