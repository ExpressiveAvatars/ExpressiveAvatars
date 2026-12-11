"""Load settings from the environment and an optional .env file."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Public photo look. Avatar IV accepts a pointing gesture on photo avatars.
SAMPLE_AVATAR_ID = "938fe631f5b04423b89d015f82f4b5af"
SAMPLE_AVATAR_NAME = "Dante"
SAMPLE_VOICE_ID = "6c5a16cb1ce6469a85b80798be89d95c"
DEFAULT_ENGINE = "avatar_iv"
DEFAULT_MAX_SECONDS = 45
DEFAULT_BACKGROUND = "#f7f4ee"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"
DEFAULT_EXPRESSIVENESS = "medium"
# photo = single still (Dante). video = video-trained look with better mouths.
DEFAULT_AVATAR_KIND = "photo"

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - exercised only before dependencies are installed
    def load_dotenv(path, *_args, **_kwargs):
        if Path(path).is_file():
            print(
                f"Warning: {path} was not loaded because python-dotenv is not installed for "
                f"{sys.executable}. Run with .venv/bin/python or pip install -r requirements.txt.",
                file=sys.stderr,
            )
        return False


load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    """An environment value, with .env.example placeholders ("your-...") treated as unset."""
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("your-"):
        return default
    return value


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    api_key: str
    avatar_id: str
    avatar_name: str
    voice_id: str
    engine: str
    max_seconds: int
    background: str
    aspect_ratio: str
    resolution: str
    poll_seconds: int
    timeout_seconds: int
    port: int
    output_dir: Path
    # Scene integration (background prototype). The defaults keep older callers working.
    anthropic_api_key: str = ""
    anthropic_model: str = DEFAULT_ANTHROPIC_MODEL
    scene_integration: bool = True
    expressiveness: str = DEFAULT_EXPRESSIVENESS
    avatar_kind: str = DEFAULT_AVATAR_KIND
    continuous_take: bool = True
    fast_compositor: bool = False
    # heygen | mimic | pose/synthetic
    renderer: str = "heygen"
    # replicate (default) | runpod
    mimic_backend: str = "replicate"
    replicate_api_token: str = ""
    replicate_mimic_model: str = "zsxkib/mimic-motion"
    replicate_mimic_version: str = ""
    runpod_api_key: str = ""
    runpod_mimic_endpoint_id: str = ""
    mimic_appearance_image: str = ""

    @classmethod
    def from_env(cls) -> Settings:
        output = Path(os.getenv("OUTPUT_DIR", "outputs"))
        if not output.is_absolute():
            output = ROOT / output
        avatar_id = _env("HEYGEN_AVATAR_ID", SAMPLE_AVATAR_ID)
        expressiveness = os.getenv("HEYGEN_EXPRESSIVENESS", DEFAULT_EXPRESSIVENESS).strip() or DEFAULT_EXPRESSIVENESS
        avatar_kind = os.getenv("HEYGEN_AVATAR_KIND", DEFAULT_AVATAR_KIND).strip().lower() or DEFAULT_AVATAR_KIND
        renderer = os.getenv("RENDERER", "heygen").strip().lower() or "heygen"
        mimic_backend = os.getenv("MIMIC_BACKEND", "replicate").strip().lower() or "replicate"
        appearance = _env("MIMIC_APPEARANCE_IMAGE")
        if appearance and not appearance.startswith(("http://", "https://", "data:")):
            path = Path(appearance)
            if not path.is_absolute():
                path = ROOT / path
            appearance = str(path)
        return cls(
            api_key=_env("HEYGEN_API_KEY"),
            avatar_id=avatar_id,
            avatar_name=SAMPLE_AVATAR_NAME if avatar_id == SAMPLE_AVATAR_ID else avatar_id,
            voice_id=_env("HEYGEN_VOICE_ID", SAMPLE_VOICE_ID),
            engine=os.getenv("HEYGEN_ENGINE", DEFAULT_ENGINE).strip() or DEFAULT_ENGINE,
            max_seconds=_int("HEYGEN_MAX_SECONDS", DEFAULT_MAX_SECONDS),
            background=os.getenv("HEYGEN_BACKGROUND", DEFAULT_BACKGROUND).strip() or DEFAULT_BACKGROUND,
            aspect_ratio=os.getenv("HEYGEN_ASPECT_RATIO", "16:9").strip() or "16:9",
            resolution=os.getenv("HEYGEN_RESOLUTION", "1080p").strip() or "1080p",
            poll_seconds=_int("HEYGEN_POLL_SECONDS", 10),
            timeout_seconds=_int("HEYGEN_TIMEOUT_SECONDS", 900),
            port=_int("PORT", 5000),
            output_dir=output,
            anthropic_api_key=_env("ANTHROPIC_API_KEY"),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL).strip() or DEFAULT_ANTHROPIC_MODEL,
            scene_integration=_bool("SCENE_INTEGRATION", True),
            expressiveness=expressiveness if expressiveness in {"low", "medium", "high"} else DEFAULT_EXPRESSIVENESS,
            avatar_kind=avatar_kind if avatar_kind in {"photo", "video"} else DEFAULT_AVATAR_KIND,
            continuous_take=_bool("CONTINUOUS_TAKE", True),
            fast_compositor=_bool("SCENE_FAST", False),
            renderer=renderer if renderer in {"heygen", "mimic", "pose", "synthetic", "pose_video"} else "heygen",
            mimic_backend=(
                mimic_backend
                if mimic_backend in {"replicate", "runpod"}
                else "replicate"
            ),
            replicate_api_token=_env("REPLICATE_API_TOKEN"),
            replicate_mimic_model=_env("REPLICATE_MIMIC_MODEL", "zsxkib/mimic-motion")
            or "zsxkib/mimic-motion",
            replicate_mimic_version=_env("REPLICATE_MIMIC_VERSION"),
            runpod_api_key=_env("RUNPOD_API_KEY"),
            runpod_mimic_endpoint_id=_env("RUNPOD_MIMIC_ENDPOINT_ID"),
            mimic_appearance_image=appearance,
        )
