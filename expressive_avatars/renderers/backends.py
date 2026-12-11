"""Optional pose-video backend adapters.

MimicMotion is hosted on Replicate (zsxkib/mimic-motion) by default.
RunPod remains available when MIMIC_BACKEND=runpod.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from expressive_avatars.config import Settings
from expressive_avatars.motion.planner import PoseTrack, export_appearance_still, export_pose_video


def render_mimic(
    joints: Sequence[np.ndarray],
    dest: Path,
    *,
    width: int,
    height: int,
    fps: float,
    appearance_image: str | Path | None = None,
    settings: Settings | None = None,
    **_kwargs,
) -> None:
    """Render one pose sequence via MimicMotion (Replicate or RunPod)."""
    cfg = settings or Settings.from_env()
    work = dest.parent
    track = PoseTrack(fps=fps, width=width, height=height, joints=list(joints))
    pose_path = work / f"{dest.stem}-pose.mp4"
    export_pose_video(track, pose_path, style="dwpose")

    appearance = appearance_image or cfg.mimic_appearance_image
    if not appearance:
        appearance = export_appearance_still(
            work / f"{dest.stem}-appearance.png", width=width, height=height
        )

    backend = (getattr(cfg, "mimic_backend", None) or "replicate").strip().lower()
    if backend == "runpod":
        _render_runpod(cfg, appearance, pose_path, dest, fps=fps, joints=joints)
        return
    _render_replicate(cfg, appearance, pose_path, dest, fps=fps)


def _render_replicate(
    cfg: Settings,
    appearance: str | Path,
    pose_path: Path,
    dest: Path,
    *,
    fps: float,
) -> None:
    from expressive_avatars.replicate_mimic import ReplicateMimicClient

    client = ReplicateMimicClient(
        api_token=cfg.replicate_api_token,
        model=cfg.replicate_mimic_model or "zsxkib/mimic-motion",
        version=cfg.replicate_mimic_version,
        timeout_seconds=cfg.timeout_seconds,
        poll_seconds=float(cfg.poll_seconds),
    )
    # Replicate's Cog always runs DWPose on motion_video. Our planned DWPose
    # color maps are the best motion we have without a real actor clip.
    client.render(
        appearance_image=appearance,
        motion_video=pose_path,
        dest=dest,
        resolution=576,
        output_frames_per_second=max(1, int(round(fps))),
    )


def _render_runpod(
    cfg: Settings,
    appearance: str | Path,
    pose_path: Path,
    dest: Path,
    *,
    fps: float,
    joints: Sequence[np.ndarray],
) -> None:
    from expressive_avatars.runpod_mimic import RunPodMimicClient

    client = RunPodMimicClient(
        api_key=cfg.runpod_api_key,
        endpoint_id=cfg.runpod_mimic_endpoint_id,
        timeout_seconds=cfg.timeout_seconds,
        poll_seconds=float(cfg.poll_seconds),
    )
    client.render(
        appearance_image=appearance,
        pose_video=pose_path,
        dest=dest,
        resolution=min(1024, 576),
        output_frames_per_second=max(1, int(round(fps))),
        pose_precomputed=True,
        sync=len(joints) <= int(fps * 6),
    )
