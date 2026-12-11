"""Follow the avatar's hands through a clip.

The old composite took one median fingertip for a whole step, so the pointer line aimed at
wherever the hand was on average. Here every sampled frame gets its own fingertip, gaps are
filled in, and the track is smoothed so the line follows the hand without jitter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from expressive_avatars.media import probe, read_frames

_INDEX_MCP = 5
_INDEX_TIP = 8
_SAMPLE_WIDTH = 640


@dataclass
class HandSample:
    t: float
    tip: tuple[float, float] | None  # index fingertip, 0..1 frame coordinates
    knuckle: tuple[float, float] | None  # index knuckle, so the finger's direction is known


def _raised(hands: list[tuple[tuple[float, float], tuple[float, float]]]):
    """The hand that is highest in the frame. A hand hanging at the side is lower."""
    if not hands:
        return None
    return min(hands, key=lambda pair: pair[0][1])


def track_hands(video: Path, sample_fps: float = 10.0, landmarker=None) -> list[HandSample]:
    """Fingertip and knuckle of the raised hand on frames sampled at `sample_fps`."""
    info = probe(video)
    width = min(_SAMPLE_WIDTH, info.width)
    height = int(round(info.height * width / info.width / 2)) * 2
    own = landmarker is None
    if own:
        from expressive_avatars.composite import _landmarker

        landmarker = _landmarker(video_mode=True)
    samples: list[HandSample] = []
    try:
        import mediapipe as mp

        for i, frame in enumerate(read_frames(video, width, height, rate=sample_fps)):
            t = i / sample_fps
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
            result = landmarker.detect_for_video(image, int(t * 1000))
            hands = [((h[_INDEX_TIP].x, h[_INDEX_TIP].y), (h[_INDEX_MCP].x, h[_INDEX_MCP].y)) for h in result.hand_landmarks]
            chosen = _raised(hands)
            samples.append(HandSample(t, chosen[0] if chosen else None, chosen[1] if chosen else None))
    finally:
        if own:
            landmarker.close()
    return samples


def smooth_track(samples: list[HandSample], max_gap: float = 0.6, alpha: float = 0.45) -> list[HandSample]:
    """Fill short gaps by interpolation and smooth with a forward-backward exponential filter.

    Gaps longer than `max_gap` seconds stay empty: the hand really left the frame or dropped.
    """
    if not samples:
        return []
    times = np.array([s.t for s in samples])
    out = [HandSample(s.t, s.tip, s.knuckle) for s in samples]
    for attr in ("tip", "knuckle"):
        values = [getattr(s, attr) for s in samples]
        known = [i for i, v in enumerate(values) if v is not None]
        if not known:
            continue
        filled: list[tuple[float, float] | None] = list(values)
        for a, b in zip(known, known[1:]):
            if b - a > 1 and times[b] - times[a] <= max_gap:
                for i in range(a + 1, b):
                    u = (times[i] - times[a]) / (times[b] - times[a])
                    filled[i] = (
                        values[a][0] + (values[b][0] - values[a][0]) * u,
                        values[a][1] + (values[b][1] - values[a][1]) * u,
                    )
        # Smooth each run of known values separately, so a gap never smears into a run.
        runs, start = [], None
        for i, v in enumerate(filled + [None]):
            if v is not None and start is None:
                start = i
            elif v is None and start is not None:
                runs.append((start, i))
                start = None
        for a, b in runs:
            arr = np.array(filled[a:b], np.float64)
            fwd = arr.copy()
            for i in range(1, len(arr)):
                fwd[i] = alpha * arr[i] + (1 - alpha) * fwd[i - 1]
            back = fwd.copy()
            for i in range(len(arr) - 2, -1, -1):
                back[i] = alpha * fwd[i] + (1 - alpha) * back[i + 1]
            for i in range(a, b):
                setattr(out[i], attr, (float(back[i - a][0]), float(back[i - a][1])))
        for i in range(len(out)):
            if filled[i] is None:
                setattr(out[i], attr, None)
    return out


def tip_at(track: list[HandSample], t: float) -> tuple[float, float] | None:
    """The fingertip at time `t`, interpolated between samples. None when no hand is near."""
    if not track:
        return None
    times = [s.t for s in track]
    j = int(np.searchsorted(times, t))
    if j <= 0:
        return track[0].tip
    if j >= len(track):
        return track[-1].tip
    a, b = track[j - 1], track[j]
    if a.tip is None or b.tip is None:
        return a.tip if (t - a.t) < (b.t - t) else b.tip
    u = (t - a.t) / max(1e-6, b.t - a.t)
    return (a.tip[0] + (b.tip[0] - a.tip[0]) * u, a.tip[1] + (b.tip[1] - a.tip[1]) * u)
