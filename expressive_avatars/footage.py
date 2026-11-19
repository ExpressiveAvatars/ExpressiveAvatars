"""Check reference footage against Synthesia's personal-avatar rules."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm"}
MAX_BYTES = 2 * 1024 * 1024 * 1024
MIN_SECONDS = 60
MAX_SECONDS = 5 * 60

CONSENT_NOTE = (
    "Synthesia trains the personal avatar in its own app. This API cannot upload the "
    "footage or the consent clip. In Synthesia, open Avatars, create a personal avatar "
    "from video (legacy), upload this continuous take, and record the live consent video "
    "as the same person. Then copy the avatar ID into SYNTHESIA_AVATAR_ID. "
    "EXPRESS-2 avatars are rejected by the Video API."
)


@dataclass
class FootageReport:
    path: str
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    duration_seconds: float | None = None
    size_bytes: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def probe_duration_seconds(path: Path) -> float | None:
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    try:
        return float(completed.stdout.strip())
    except ValueError:
        return None


def validate_footage(
    path: Path,
    *,
    probe=probe_duration_seconds,
    max_bytes: int = MAX_BYTES,
) -> FootageReport:
    path = Path(path)
    report = FootageReport(path=str(path), ok=False, warnings=[CONSENT_NOTE])
    if not path.is_file():
        report.errors.append("Footage file was not found.")
        return report

    report.size_bytes = path.stat().st_size
    extension = path.suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        report.errors.append(
            f"Use a .mp4, .mov, or .webm file. This file is {extension or 'missing an extension'}."
        )
    if report.size_bytes == 0:
        report.errors.append("The footage file is empty.")
    elif report.size_bytes > max_bytes:
        report.errors.append("Synthesia accepts footage up to 2 GB.")

    duration = probe(path)
    report.duration_seconds = duration
    if duration is None:
        report.warnings.append(
            "Duration could not be read. Install ffprobe, or confirm the clip is one continuous take of 1 to 5 minutes."
        )
    elif duration < MIN_SECONDS or duration > MAX_SECONDS:
        report.errors.append(
            f"Personal-avatar footage must be 1 to 5 minutes. This clip is {duration:.0f} seconds."
        )

    report.warnings.append(
        "Use one person, one continuous take, with the face unobstructed. Do not splice or cut the clip."
    )
    report.ok = not report.errors
    return report
