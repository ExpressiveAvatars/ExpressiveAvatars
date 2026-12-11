"""Avatar renderers behind one interface.

HeyGenRenderer is used in Phase 1. PoseVideoRenderer is added in Phase 2.
The rest of the pipeline only depends on `AvatarRenderer.render(...)`.
"""

from __future__ import annotations

from expressive_avatars.renderers.base import AvatarRenderer, RenderRequest, RenderResult
from expressive_avatars.renderers.heygen import HeyGenRenderer
from expressive_avatars.renderers.pose_video import PoseVideoRenderer

__all__ = [
    "AvatarRenderer",
    "RenderRequest",
    "RenderResult",
    "HeyGenRenderer",
    "PoseVideoRenderer",
    "get_renderer",
]


def get_renderer(name: str = "heygen", **kwargs) -> AvatarRenderer:
    """Factory for configured renderers. Unknown names fall back to HeyGen."""
    key = (name or "heygen").strip().lower()
    if key in {"pose", "pose_video", "synthetic"}:
        return PoseVideoRenderer(backend="synthetic", **kwargs)
    if key in {"wan", "kling", "runway", "mimic"}:
        return PoseVideoRenderer(backend=key, **kwargs)
    return HeyGenRenderer(**kwargs)
