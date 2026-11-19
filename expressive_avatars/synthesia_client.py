"""Client for the Synthesia Video API (v2)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import requests

API_ROOT = "https://api.synthesia.io"
TERMINAL_FAILURES = {"error", "rejected", "deleted"}


class SynthesiaError(RuntimeError):
    def __init__(self, status: int, message: str, context: str | None = None) -> None:
        self.status = status
        self.context = context
        detail = message if not context else f"{message} ({context})"
        super().__init__(detail)


class SynthesiaClient:
    def __init__(self, api_key: str, base_url: str = API_ROOT) -> None:
        self.api_key = (api_key or "").strip()
        self.base_url = base_url.rstrip("/")

    def create_video(
        self,
        *,
        script_text: str,
        avatar_id: str,
        background: str,
        title: str,
        description: str = "",
        test: bool = True,
        visibility: str = "private",
        aspect_ratio: str = "16:9",
        voice: str = "",
        callback_id: str = "expressive-avatars",
    ) -> dict:
        if not avatar_id:
            raise SynthesiaError(
                0,
                "SYNTHESIA_AVATAR_ID is empty. Create a personal avatar in Synthesia and paste its ID into .env.",
            )
        clip: dict = {
            "scriptText": script_text,
            "avatar": avatar_id,
            "background": background,
        }
        if voice:
            clip["avatarSettings"] = {
                "voice": voice,
                "style": "rectangular",
                "horizontalAlign": "center",
                "scale": 1,
            }
        payload = {
            "test": test,
            "title": title[:120],
            "description": description[:500],
            "visibility": visibility,
            "aspectRatio": aspect_ratio,
            "callbackId": callback_id,
            "input": [clip],
        }
        return self._request("POST", "/v2/videos", json=payload)

    def retrieve_video(self, video_id: str) -> dict:
        return self._request("GET", f"/v2/videos/{video_id}", params={"includeRejected": "true"})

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
            if status == "complete" and video.get("download"):
                return video
            if status in TERMINAL_FAILURES:
                raise SynthesiaError(0, f"Synthesia marked the video as {status}.", video.get("id"))
            if time.monotonic() >= deadline:
                raise SynthesiaError(
                    0,
                    f"The render was still {status or 'unknown'} after {timeout_seconds} seconds. Video ID: {video_id}",
                )
            sleep(poll_seconds)

    def download(self, url: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        # The download URL is a signed CDN link. Do not send the API key with it.
        with requests.get(url, stream=True, timeout=120) as response:
            if response.status_code >= 400:
                raise SynthesiaError(response.status_code, f"Download failed with HTTP {response.status_code}.")
            with dest.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=256 * 1024):
                    if chunk:
                        handle.write(chunk)
        return dest

    def _request(self, method: str, path: str, **kwargs) -> dict:
        if not self.api_key:
            raise SynthesiaError(
                0,
                "SYNTHESIA_API_KEY is empty. Copy .env.example to .env and add a Legacy (v2) key.",
            )
        headers = {"Authorization": self.api_key, "Accept": "application/json"}
        if "json" in kwargs:
            headers["Content-Type"] = "application/json"
        response = requests.request(
            method,
            f"{self.base_url}{path}",
            headers=headers,
            timeout=60,
            **kwargs,
        )
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code >= 400:
            message = body.get("error") if isinstance(body, dict) else None
            context = body.get("context") if isinstance(body, dict) else None
            raise SynthesiaError(
                response.status_code,
                message or f"Synthesia returned HTTP {response.status_code}.",
                context if isinstance(context, str) else None,
            )
        if not isinstance(body, dict):
            raise SynthesiaError(response.status_code, "Synthesia returned a response that was not a JSON object.")
        return body
