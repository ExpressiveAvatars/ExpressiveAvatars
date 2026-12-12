"""Optional pose-video backend adapters.

HeyGen product path uses the synthetic stand-in for free drafts.
External pose backends (wan/kling/runway) are not wired here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def render_mimic(
    joints: Sequence[np.ndarray],
    dest: Path,
    *,
    width: int,
    height: int,
    fps: float,
    appearance_image: str | Path | None = None,
    settings=None,
    **_kwargs,
) -> None:
    raise RuntimeError(
        "MimicMotion is not enabled on this branch. "
        "Use RENDERER=heygen or RENDERER=pose, or check out the mimic-motion branch."
    )
