"""Client for the HeyGen video API (v3)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Callable

import requests

API_ROOT = "https://api.heygen.com"
TERMINAL_FAILURES = {"failed"}
PLATE_GREEN = "#00FF00"
_HEX_COLOR = re.compile(r"#[0-9A-Fa-f]{6}")


class HeyGenError(RuntimeError):
    def __init__(self, status: int, message: str, context: str | None = None) -> None:
        self.status = status
        self.context = context
        detail = message if not context else f"{message} ({context})"
        super().__init__(detail)


class HeyGenClient:
    def __init__(self, api_key: str, base_url: str = API_ROOT) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")

    def create_video(
        self,
        *,
        script_text: str,
        avatar_id: str,
        title: str,
        voice_id: str = "",
        background: str = "#f7f4ee",
        aspect_ratio: str = "16:9",
        resolution: str = "1080p",
        engine: str = "avatar_iv",
        motion_prompt: str = "",
        remove_background: bool = False,
        expressiveness: str = "",
    ) -> dict:
        if not avatar_id:
            raise HeyGenError(
                0,
                "HEYGEN_AVATAR_ID is empty. The sample photo avatar is Dante Office 1.",
            )
        payload: dict = {
            "type": "avatar",
            "avatar_id": avatar_id,
            "script": script_text,
            "title": title[:120],
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "background": background_setting(background),
            "engine": _engine_payload(engine),
            "fit": "contain",
        }
        if motion_prompt:
            payload["motion_prompt"] = motion_prompt
            # Avatar V rejects expressiveness; that control is Avatar IV only.
            if _uses_expressiveness(engine):
                payload["expressiveness"] = expressiveness or "medium"
        if remove_background:
            payload["remove_background"] = True
        if voice_id:
            payload["voice_id"] = voice_id
        return self._request("POST", "/v3/videos", json=payload)

    def create_plate(
        self,
        *,
        script_text: str,
        avatar_id: str,
        title: str,
        voice_id: str = "",
        aspect_ratio: str = "16:9",
        resolution: str = "1080p",
        engine: str = "avatar_iv",
        motion_prompt: str = "",
        expressiveness: str = "medium",
    ) -> dict:
        """Green-screen plate for local keying. One call can cover the whole lesson."""
        return self.create_video(
            script_text=script_text,
            avatar_id=avatar_id,
            title=title,
            voice_id=voice_id,
            background=PLATE_GREEN,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            engine=engine,
            motion_prompt=motion_prompt,
            remove_background=True,
            expressiveness=expressiveness or "medium",
        )

    def upload_image(self, image: bytes) -> str:
        if not self.api_key:
            raise HeyGenError(
                0,
                "HEYGEN_API_KEY is empty. Copy .env.example to .env and add a HeyGen API key.",
            )
        response = requests.post(
            f"{self.base_url}/v3/assets",
            headers={"x-api-key": self.api_key, "Accept": "application/json"},
            files={"file": ("blackboard.png", image, "image/png")},
            timeout=60,
        )
        body = _json_body(response)
        if response.status_code >= 400:
            message, context = _error_detail(body)
            raise HeyGenError(
                response.status_code,
                message or f"HeyGen returned HTTP {response.status_code}.",
                context,
            )
        uploaded = _public_video(body if isinstance(body, dict) else {})
        asset_id = uploaded.get("asset_id") or uploaded.get("id")
        if not asset_id:
            raise HeyGenError(response.status_code, "HeyGen did not return an asset id for the blackboard.")
        return asset_id

    def create_lesson(
        self,
        *,
        steps: list[dict],
        avatar_id: str,
        title: str,
        asset_id: str,
        voice_id: str = "",
        aspect_ratio: str = "16:9",
        resolution: str = "1080p",
        engine: str = "avatar_iv",
    ) -> dict:
        if not avatar_id:
            raise HeyGenError(0, "HEYGEN_AVATAR_ID is empty. The sample photo avatar is Dante Office 1.")
        if not steps:
            raise HeyGenError(0, "The lesson has no blackboard steps to point at.")
        background = {"type": "image", "source": {"type": "asset_id", "asset_id": asset_id}}
        scenes = []
        for step in steps:
            scene_input = {
                "type": "avatar",
                "avatar_id": avatar_id,
                "script": step["speech"],
                "engine": _engine_payload(engine),
                "motion_prompt": step["motion"],
                "remove_background": True,
                "background": background,
            }
            if _uses_expressiveness(engine):
                scene_input["expressiveness"] = "low"
            if voice_id:
                scene_input["voice_id"] = voice_id
            scenes.append({"type": "avatar_video", "input": scene_input})
        payload = {
            "type": "studio",
            "title": title[:120],
            "aspect_ratio": aspect_ratio,
            "resolution": resolution,
            "scenes": scenes,
        }
        return self._request("POST", "/v3/videos", json=payload)

    def retrieve_video(self, video_id: str) -> dict:
        return self._request("GET", f"/v3/videos/{video_id}")

    def wait_until_complete(
        self,
        video_id: str,
        *,
        timeout_seconds: int,
        poll_seconds: int,
        sleep: Callable[[float], None] = time.sleep,
        on_status: Callable[[dict], None] | None = None,
    ) -> dict:
        deadline = time.monotonic() + timeout_seconds
        while True:
            video = self.retrieve_video(video_id)
            if on_status is not None:
                on_status(video)
            status = video.get("status")
            if status == "completed" and video.get("video_url"):
                return video
            if status in TERMINAL_FAILURES:
                message = video.get("failure_message") or f"HeyGen marked the video as {status}."
                raise HeyGenError(0, message, video.get("failure_code") or video.get("id"))
            if time.monotonic() >= deadline:
                raise HeyGenError(
                    0,
                    f"The render was still {status or 'unknown'} after {timeout_seconds} seconds. Video ID: {video_id}",
                )
            sleep(poll_seconds)

    def download(self, url: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # video_url is a presigned link. Do not send the API key with it.
        with requests.get(url, stream=True, timeout=120) as response:
            if response.status_code >= 400:
                raise HeyGenError(response.status_code, f"Download failed with HTTP {response.status_code}.")
            with dest.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=256 * 1024):
                    if chunk:
                        handle.write(chunk)
        return dest

    def _request(self, method: str, path: str, **kwargs) -> dict:
        if not self.api_key:
            raise HeyGenError(
                0,
                "HEYGEN_API_KEY is empty. Copy .env.example to .env and add a HeyGen API key.",
            )
        headers = {"x-api-key": self.api_key, "Accept": "application/json"}
        if "json" in kwargs:
            headers["Content-Type"] = "application/json"
        response = requests.request(
            method,
            f"{self.base_url}{path}",
            headers=headers,
            timeout=60,
            **kwargs,
        )
        body = _json_body(response)
        if response.status_code >= 400:
            message, context = _error_detail(body)
            raise HeyGenError(
                response.status_code,
                message or f"HeyGen returned HTTP {response.status_code}.",
                context,
            )
        if not isinstance(body, dict):
            raise HeyGenError(response.status_code, "HeyGen returned a response that was not a JSON object.")
        return _public_video(body)


def _json_body(response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _engine_name(engine: str) -> str:
    return (engine or "avatar_iv").strip().lower() or "avatar_iv"


def _uses_expressiveness(engine: str) -> bool:
    return _engine_name(engine) == "avatar_iv"


def _engine_payload(engine: str) -> dict:
    name = _engine_name(engine)
    payload: dict = {"type": name}
    if name == "avatar_v":
        payload["more_blinking"] = True
    return payload


def background_setting(value: str) -> dict:
    cleaned = (value or "").strip()
    if _HEX_COLOR.fullmatch(cleaned):
        return {"type": "color", "value": cleaned}
    if cleaned.startswith("https://"):
        return {"type": "image", "url": cleaned}
    raise HeyGenError(0, "Background must be a #RRGGBB color or an https image URL.")


def _public_video(body: dict) -> dict:
    source = body.get("data") if isinstance(body.get("data"), dict) else body
    public = dict(source)
    video_id = public.get("video_id") or public.get("id")
    if video_id:
        public["id"] = video_id
    return public


def _error_detail(body: object) -> tuple[str | None, str | None]:
    if not isinstance(body, dict):
        return None, None
    error = body.get("error")
    if isinstance(error, dict):
        message = error.get("message") or error.get("code")
        context = error.get("code") if error.get("message") else error.get("param")
        return (message if isinstance(message, str) else None, context if isinstance(context, str) else None)
    if isinstance(error, str):
        return error, None
    return None, None
