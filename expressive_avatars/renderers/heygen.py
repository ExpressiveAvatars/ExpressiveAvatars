"""HeyGen-backed AvatarRenderer (Phase 1 continuous take)."""

from __future__ import annotations

from pathlib import Path

from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.renderers.base import AvatarRenderer, RenderRequest, RenderResult


class HeyGenRenderer(AvatarRenderer):
    name = "heygen"

    def __init__(
        self,
        client: HeyGenClient | None = None,
        *,
        api_key: str = "",
        poll_seconds: int = 10,
        timeout_seconds: int = 900,
    ) -> None:
        self.client = client or HeyGenClient(api_key)
        self.poll_seconds = poll_seconds
        self.timeout_seconds = timeout_seconds

    def render(self, request: RenderRequest) -> RenderResult:
        if not request.avatar_id:
            raise HeyGenError(0, "avatar_id is required for HeyGenRenderer.")
        work = request.work_dir or Path("outputs")
        work.mkdir(parents=True, exist_ok=True)
        created = self.client.create_plate(
            script_text=request.script_text,
            avatar_id=request.avatar_id,
            voice_id=request.voice_id,
            title=request.title,
            aspect_ratio=request.aspect_ratio,
            resolution=request.resolution,
            engine=request.engine,
            motion_prompt=request.motion_prompt,
            expressiveness=request.expressiveness,
        )
        video_id = created.get("id")
        if not video_id:
            raise HeyGenError(0, "HeyGen did not return a video id.")
        finished = self.client.wait_until_complete(
            video_id,
            timeout_seconds=self.timeout_seconds,
            poll_seconds=self.poll_seconds,
        )
        plate = work / f"{video_id}.mp4"
        self.client.download(finished["video_url"], plate)
        return RenderResult(plate=plate, video_id=video_id, backend=self.name, meta={"status": "completed"})
