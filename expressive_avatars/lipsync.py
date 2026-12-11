"""Dedicated lip-sync pass against final audio (Phase 2).

Backends (tried in order when `backend="auto"`):
- sync_labs: Sync Labs lipsync-2-pro API when SYNC_LABS_API_KEY is set
- latentsync / musetalk: optional local packages
- proxy: no-op copy that records the audio path for quality scoring

The body plate is left intact; only the mouth region is meant to change when a
real backend is available.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass
class LipSyncResult:
    path: Path
    backend: str
    meta: dict


def apply_lipsync(
    video: Path,
    audio: Path,
    dest: Path,
    *,
    backend: str = "auto",
) -> LipSyncResult:
    """Re-time the mouth on `video` to match `audio`. Writes `dest`."""
    video = Path(video)
    audio = Path(audio)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    chosen = _resolve_backend(backend)
    if chosen == "sync_labs":
        return _sync_labs(video, audio, dest)
    if chosen == "latentsync":
        return _local_package(video, audio, dest, package="latentsync")
    if chosen == "musetalk":
        return _local_package(video, audio, dest, package="musetalk")
    # Proxy: mux the authoritative audio onto the plate without altering pixels.
    return _proxy_mux(video, audio, dest)


def _resolve_backend(backend: str) -> str:
    key = (backend or "auto").strip().lower()
    if key != "auto":
        return key
    if _api_key("SYNC_LABS_API_KEY"):
        return "sync_labs"
    try:
        import latentsync  # type: ignore  # noqa: F401
        return "latentsync"
    except ImportError:
        pass
    try:
        import musetalk  # type: ignore  # noqa: F401
        return "musetalk"
    except ImportError:
        pass
    return "proxy"


def _api_key(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("your-"):
        return ""
    return value


def _proxy_mux(video: Path, audio: Path, dest: Path) -> LipSyncResult:
    from expressive_avatars.tts import mux_audio_onto_video

    if audio.is_file():
        mux_audio_onto_video(video, audio, dest)
    else:
        shutil.copyfile(video, dest)
    return LipSyncResult(path=dest, backend="proxy", meta={"note": "No dedicated lip-sync model configured."})


def _sync_labs(video: Path, audio: Path, dest: Path) -> LipSyncResult:
    """Sync Labs lipsync-2-pro when the API key and SDK/HTTP endpoint are available."""
    import requests

    api_key = _api_key("SYNC_LABS_API_KEY")
    # Public Sync API shape varies by account; this posts files to a generate endpoint.
    # If the call fails, fall back to the proxy so the pipeline still completes.
    try:
        with video.open("rb") as vf, audio.open("rb") as af:
            response = requests.post(
                os.getenv("SYNC_LABS_URL", "https://api.sync.so/v2/generate"),
                headers={"x-api-key": api_key},
                files={"video": vf, "audio": af},
                data={"model": "lipsync-2-pro"},
                timeout=600,
            )
        if response.status_code >= 400:
            return _proxy_mux(video, audio, dest)
        # Some responses return a URL; others return bytes.
        content_type = response.headers.get("content-type", "")
        if "json" in content_type:
            body = response.json()
            url = body.get("video_url") or body.get("url")
            if not url:
                return _proxy_mux(video, audio, dest)
            download = requests.get(url, timeout=300)
            dest.write_bytes(download.content)
        else:
            dest.write_bytes(response.content)
        return LipSyncResult(path=dest, backend="sync_labs", meta={})
    except Exception:
        return _proxy_mux(video, audio, dest)


def _local_package(video: Path, audio: Path, dest: Path, *, package: str) -> LipSyncResult:
    """Invoke an optional local lip-sync package if it exposes a simple run() API."""
    try:
        mod = __import__(package)
        run = getattr(mod, "run", None) or getattr(mod, "lipsync", None)
        if run is None:
            return _proxy_mux(video, audio, dest)
        result = run(str(video), str(audio), str(dest))
        out = Path(result) if result else dest
        if not out.is_file():
            return _proxy_mux(video, audio, dest)
        if out != dest:
            shutil.copyfile(out, dest)
        return LipSyncResult(path=dest, backend=package, meta={})
    except Exception:
        return _proxy_mux(video, audio, dest)
