"""Load settings from the environment and an optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - exercised only before dependencies are installed
    def load_dotenv(*_args, **_kwargs):
        return False


load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    api_key: str
    avatar_id: str
    background: str
    test: bool
    visibility: str
    aspect_ratio: str
    voice: str
    poll_seconds: int
    timeout_seconds: int
    bert_model: str
    action_threshold: float
    object_threshold: float
    bert_device: str
    port: int
    output_dir: Path

    @classmethod
    def from_env(cls) -> Settings:
        output = Path(os.getenv("OUTPUT_DIR", "outputs"))
        if not output.is_absolute():
            output = ROOT / output
        return cls(
            api_key=os.getenv("SYNTHESIA_API_KEY", "").strip(),
            avatar_id=os.getenv("SYNTHESIA_AVATAR_ID", "").strip(),
            background=os.getenv("SYNTHESIA_BACKGROUND", "white_studio").strip() or "white_studio",
            test=_bool("SYNTHESIA_TEST", True),
            visibility=os.getenv("SYNTHESIA_VISIBILITY", "private").strip() or "private",
            aspect_ratio=os.getenv("SYNTHESIA_ASPECT_RATIO", "16:9").strip() or "16:9",
            voice=os.getenv("SYNTHESIA_VOICE", "").strip(),
            poll_seconds=_int("SYNTHESIA_POLL_SECONDS", 10),
            timeout_seconds=_int("SYNTHESIA_TIMEOUT_SECONDS", 900),
            bert_model=os.getenv("BERT_MODEL", "bert-base-uncased").strip() or "bert-base-uncased",
            action_threshold=_float("BERT_ACTION_THRESHOLD", 0.42),
            object_threshold=_float("BERT_OBJECT_THRESHOLD", 0.42),
            bert_device=os.getenv("BERT_DEVICE", "cpu").strip() or "cpu",
            port=_int("PORT", 5000),
            output_dir=output,
        )
