"""Shared renderer interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class RenderRequest:
    """Everything needed to produce a green-screen plate (or pose-conditioned clip)."""

    script_text: str
    title: str = "Lesson"
    audio_path: Path | None = None
    timeline: Any = None  # LessonTimeline | None
    pose_track: Any = None  # PoseTrack | None
    motion_prompt: str = ""
    expressiveness: str = "medium"
    aspect_ratio: str = "16:9"
    resolution: str = "1080p"
    avatar_id: str = ""
    voice_id: str = ""
    engine: str = "avatar_iv"
    work_dir: Path | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class RenderResult:
    plate: Path
    audio_path: Path | None = None
    video_id: str | None = None
    backend: str = ""
    meta: dict = field(default_factory=dict)


class AvatarRenderer(ABC):
    """Produce a plate from audio + optional pose track."""

    name: str = "base"

    @abstractmethod
    def render(self, request: RenderRequest) -> RenderResult:
        """Blocking render. Raises on failure."""

    def supports_pose(self) -> bool:
        return False
