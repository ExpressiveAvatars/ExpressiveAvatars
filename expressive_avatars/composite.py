"""Place each lesson line beside the detected fingertip and key the avatar onto the board."""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

WIDTH = 1920
HEIGHT = 1080
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_INDEX_TIP = 8


class CompositeError(RuntimeError):
    """The local plate could not be keyed or joined."""


def text_origin(
    fingertip: tuple[float, float] | None,
    block_width: int,
    block_height: int,
    *,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> tuple[int, int]:
    """Put the text block just to the left of the fingertip, or on the left when none is found."""
    if fingertip is None:
        return (72, max(48, (height - block_height) // 2))
    x = int(fingertip[0] * width)
    y = int(fingertip[1] * height)
    left = x - block_width - 160
    top = y - block_height // 2
    if left < 36:
        left = min(x + 160, width - block_width - 36)
    left = max(36, min(left, width - block_width - 36))
    top = max(36, min(top, height - block_height - 36))
    return left, top


def draw_step_board(step: dict, fingertip: tuple[float, float] | None) -> bytes:
    """A full-frame blackboard with this step's line sitting beside the fingertip."""
    import io
    import textwrap

    image = Image.new("RGB", (WIDTH, HEIGHT), "#16332c")
    draw = ImageDraw.Draw(image)
    draw.rectangle((24, 24, WIDTH - 24, HEIGHT - 24), outline="#d7c7a1", width=8)
    title_font = ImageFont.load_default(size=54)
    body_font = ImageFont.load_default(size=36)
    heading = f"Step {step['index']}"
    wrapped = textwrap.fill(step.get("text") or "", width=32)
    lines = wrapped.split("\n") if wrapped else [""]
    block_width = int(
        max(
            draw.textlength(heading, font=title_font),
            *(draw.textlength(line, font=body_font) for line in lines),
        )
    ) + 8
    block_height = 70 + 46 * len(lines)
    left, top = text_origin(fingertip, block_width, block_height)
    draw.text((left, top), heading, fill="#f3e6c4", font=title_font)
    draw.text((left, top + 70), wrapped, fill="#f7f4ee", font=body_font, spacing=8)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def pointing_tip(samples: list[tuple[float, float]]) -> tuple[float, float] | None:
    """The raised hand. A hand hanging at the side sits much lower and is ignored."""
    if not samples:
        return None
    raised = min(tip[1] for tip in samples)
    cluster = [tip for tip in samples if tip[1] <= raised + 0.18]
    return (median(tip[0] for tip in cluster), median(tip[1] for tip in cluster))


def detect_fingertip(video_path: Path, work: Path | None = None) -> tuple[float, float] | None:
    """Median index fingertip in normalized frame coordinates. None when no hand is found."""
    if shutil.which("ffmpeg") is None:
        return None
    folder = work or video_path.parent / f"{video_path.stem}-frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("tip-*.png"):
        old.unlink()
    probe = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            "fps=2,scale=640:-1",
            str(folder / "tip-%02d.png"),
        ],
        capture_output=True,
        check=False,
    )
    frames = sorted(folder.glob("tip-*.png"))
    if probe.returncode != 0 or not frames:
        return None
    try:
        landmarker = _landmarker()
    except (OSError, RuntimeError, ImportError):
        return None
    tips: list[tuple[float, float]] = []
    try:
        import mediapipe as mp

        for frame in frames[:12]:
            image = mp.Image.create_from_file(str(frame))
            result = landmarker.detect(image)
            tips.extend(_hand_tips(result))
    finally:
        landmarker.close()
    return pointing_tip(tips)


def assemble_lesson(
    plates: list[Path],
    steps: list[dict],
    dest: Path,
    *,
    work: Path | None = None,
    fingertip_at=detect_fingertip,
) -> dict:
    """Key each green plate over a board whose text sits beside that plate's fingertip."""
    if shutil.which("ffmpeg") is None:
        raise CompositeError("ffmpeg is required to key the green screen and join the plates.")
    folder = work or dest.parent / f"{dest.stem}-build"
    folder.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []
    placed: list[dict] = []
    for index, (plate, step) in enumerate(zip(plates, steps)):
        fingertip = fingertip_at(plate, folder)
        board = folder / f"board-{index}.png"
        board.write_bytes(draw_step_board(step, fingertip))
        clip = folder / f"scene-{index}.mp4"
        _key_plate(plate, board, clip)
        clips.append(clip)
        placed.append({"index": step.get("index", index + 1), "fingertip": fingertip})
    _join(clips, dest)
    return {"placed": placed}


def _key_plate(plate: Path, board: Path, dest: Path) -> None:
    # Pad the video to the audio length so speech is never truncated by -shortest.
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(plate),
            "-loop",
            "1",
            "-i",
            str(board),
            "-filter_complex",
            (
                "[0:v]scale=1920:1080,fps=25,setpts=PTS-STARTPTS,tpad=stop_mode=clone[fgk];"
                "[fgk]chromakey=0x00FF00:0.16:0.08[fg];"
                "[1:v]scale=1920:1080,format=yuv420p[bg];"
                "[bg][fg]overlay=0:0:shortest=0[v]"
            ),
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "25",
            "-fps_mode",
            "cfr",
            "-c:a",
            "aac",
            "-af",
            "asetpts=PTS-STARTPTS",
            "-t",
            _media_duration(plate),
            str(dest),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-500:]
        raise CompositeError(detail or "ffmpeg could not key the green screen.")


def _media_duration(path: Path) -> str:
    """Duration of the longer of audio/video, as an ffmpeg -t value."""
    completed = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,duration:format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=False,
    )
    try:
        import json
        data = json.loads(completed.stdout or "{}")
        durations = [float(data.get("format", {}).get("duration") or 0)]
        for stream in data.get("streams") or []:
            if stream.get("duration"):
                durations.append(float(stream["duration"]))
        return f"{max(durations):.3f}"
    except (ValueError, TypeError, json.JSONDecodeError):
        return "30"


def _join(clips: list[Path], dest: Path) -> None:
    """Join clips with the concat *filter* and a re-encode (constant frame rate, zero PTS)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if len(clips) == 1:
        # Remux through a re-encode so timestamps start at zero even for a single clip.
        completed = subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(clips[0]),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "25", "-fps_mode", "cfr",
                "-c:a", "aac", "-af", "asetpts=PTS-STARTPTS",
                "-movflags", "+faststart", str(dest),
            ],
            capture_output=True, check=False,
        )
        if completed.returncode != 0 or not dest.is_file():
            detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-500:]
            raise CompositeError(detail or "ffmpeg could not finalize the lesson video.")
        return

    # Build: [0:v][0:a][1:v][1:a]...concat=n=N:v=1:a=1[v][a]
    inputs: list[str] = []
    for clip in clips:
        inputs.extend(["-i", str(clip)])
    n = len(clips)
    # Some plates may lack audio; generate silence of matching length when needed.
    filter_parts = []
    vlabels = []
    alabels = []
    for i in range(n):
        filter_parts.append(
            f"[{i}:v]fps=25,scale=1920:1080:force_original_aspect_ratio=decrease,"
            f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,setpts=PTS-STARTPTS[v{i}]"
        )
        filter_parts.append(
            f"[{i}:a]aformat=sample_rates=48000:channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS[a{i}]"
        )
        vlabels.append(f"[v{i}]")
        alabels.append(f"[a{i}]")
    filter_parts.append(
        "".join(vlabels) + "".join(alabels) + f"concat=n={n}:v=1:a=1[v][a]"
    )
    completed = subprocess.run(
        [
            "ffmpeg", "-y", *inputs,
            "-filter_complex", ";".join(filter_parts),
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "25", "-fps_mode", "cfr",
            "-c:a", "aac",
            "-movflags", "+faststart",
            str(dest),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        # Fallback: video-only concat if audio streams are missing on some plates.
        filter_parts = []
        vlabels = []
        for i in range(n):
            filter_parts.append(
                f"[{i}:v]fps=25,scale=1920:1080:force_original_aspect_ratio=decrease,"
                f"pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1,setpts=PTS-STARTPTS[v{i}]"
            )
            vlabels.append(f"[v{i}]")
        filter_parts.append("".join(vlabels) + f"concat=n={n}:v=1:a=0[v]")
        completed = subprocess.run(
            [
                "ffmpeg", "-y", *inputs,
                "-filter_complex", ";".join(filter_parts),
                "-map", "[v]",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "25", "-fps_mode", "cfr",
                "-an",
                "-movflags", "+faststart",
                str(dest),
            ],
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0 or not dest.is_file():
            detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-500:]
            raise CompositeError(detail or "ffmpeg could not join the lesson plates.")


def _hand_tips(result) -> list[tuple[float, float]]:
    return [(hand[_INDEX_TIP].x, hand[_INDEX_TIP].y) for hand in result.hand_landmarks]


def _landmarker(video_mode: bool = False):
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_model_file())),
        running_mode=RunningMode.VIDEO if video_mode else RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.4,
    )
    return HandLandmarker.create_from_options(options)


def _model_file() -> Path:
    dest = Path(__file__).resolve().parents[1] / ".cache" / "hand_landmarker.task"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(_MODEL_URL, dest)
    return dest

