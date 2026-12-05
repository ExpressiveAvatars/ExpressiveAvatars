"""Place each lesson line beside the detected fingertip and key the avatar onto the board."""

from __future__ import annotations

import io
import shutil
import subprocess
import textwrap
import urllib.request
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw

from expressive_avatars.blackboard import (
    BODY_COLOR,
    BODY_SIZE,
    FALLBACK_SLOTS,
    BOARD_COLOR,
    HEADING_COLOR,
    TITLE_SIZE,
    chalk_font,
)

WIDTH = 1920
HEIGHT = 1080
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
_INDEX_TIP = 8
_LINE_GAP = 28
_MARGIN = 36


class CompositeError(RuntimeError):
    """The local plate could not be keyed."""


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


def layout_lines(
    steps: list[dict],
    fingertips: list[tuple[float, float] | None] | None,
) -> list[dict]:
    """Place every line on one board. A missing hand uses the left-side slot for that step."""
    tips = list(fingertips or [])
    if len(tips) < len(steps):
        tips.extend([None] * (len(steps) - len(tips)))
    scratch = ImageDraw.Draw(Image.new("RGB", (WIDTH, HEIGHT)))
    title_font = chalk_font(TITLE_SIZE)
    body_font = chalk_font(BODY_SIZE)
    blocks = []
    for index, step in enumerate(steps):
        heading = f"Step {step['index']}"
        wrapped = textwrap.fill(step.get("text") or "", width=32)
        heading_box = scratch.textbbox((0, 0), heading, font=title_font)
        body_box = scratch.multiline_textbbox((0, 0), wrapped or " ", font=body_font, spacing=10)
        block_width = int(max(heading_box[2] - heading_box[0], body_box[2] - body_box[0])) + 8
        heading_height = heading_box[3] - heading_box[1]
        block_height = heading_height + 16 + (body_box[3] - body_box[1])
        fingertip = tips[index]
        if fingertip is None:
            slot = FALLBACK_SLOTS[min(index, len(FALLBACK_SLOTS) - 1)]
            left, top = _clamp_origin(slot[0], slot[1], block_width, block_height)
        else:
            left, top = text_origin(fingertip, block_width, block_height)
        blocks.append(
            {
                "left": left,
                "top": top,
                "width": block_width,
                "height": block_height,
                "heading": heading,
                "body": wrapped,
                "heading_gap": heading_height + 16,
            }
        )
    _separate(blocks)
    return blocks


def draw_lesson_board(
    steps: list[dict],
    fingertips: list[tuple[float, float] | None] | None,
) -> bytes:
    """One full-frame blackboard. Each line sits beside the fingertip from its part of the clip."""
    image = Image.new("RGB", (WIDTH, HEIGHT), BOARD_COLOR)
    draw = ImageDraw.Draw(image)
    draw.rectangle((24, 24, WIDTH - 24, HEIGHT - 24), outline="#d7c7a1", width=8)
    title_font = chalk_font(TITLE_SIZE)
    body_font = chalk_font(BODY_SIZE)
    for block in layout_lines(steps, fingertips):
        draw.text((block["left"], block["top"]), block["heading"], fill=HEADING_COLOR, font=title_font)
        draw.text(
            (block["left"], block["top"] + block["heading_gap"]),
            block["body"],
            fill=BODY_COLOR,
            font=body_font,
            spacing=10,
        )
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


def detect_fingertips(
    video_path: Path,
    work: Path | None,
    count: int,
) -> list[tuple[float, float] | None]:
    """One raised index fingertip per time slice, in normalized frame coordinates."""
    count = max(0, count)
    if count == 0:
        return []
    missing = [None] * count
    if shutil.which("ffmpeg") is None:
        return missing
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
            str(folder / "tip-%03d.png"),
        ],
        capture_output=True,
        check=False,
    )
    frames = sorted(folder.glob("tip-*.png"))[:48]
    if probe.returncode != 0 or not frames:
        return missing
    try:
        landmarker = _landmarker()
    except (OSError, RuntimeError, ImportError):
        return missing
    grouped: list[list[tuple[float, float]]] = [[] for _ in range(count)]
    try:
        import mediapipe as mp

        groups = _frame_groups(frames, count)
        for index, group in enumerate(groups):
            for frame in group:
                image = mp.Image.create_from_file(str(frame))
                result = landmarker.detect(image)
                grouped[index].extend(_hand_tips(result))
    finally:
        landmarker.close()
    return [pointing_tip(samples) for samples in grouped]


def assemble_lesson(
    plate: Path,
    steps: list[dict],
    dest: Path,
    *,
    work: Path | None = None,
    fingertips_at=detect_fingertips,
) -> dict:
    """Key one green plate over a board whose lines sit beside each slice's fingertip."""
    if shutil.which("ffmpeg") is None:
        raise CompositeError("ffmpeg is required to key the green screen.")
    folder = work or dest.parent / f"{dest.stem}-build"
    folder.mkdir(parents=True, exist_ok=True)
    fingertips = list(fingertips_at(plate, folder, len(steps)))
    board = folder / "board.png"
    board.write_bytes(draw_lesson_board(steps, fingertips))
    _key_plate(plate, board, dest)
    placed = []
    for index, step in enumerate(steps):
        tip = fingertips[index] if index < len(fingertips) else None
        placed.append({"index": step.get("index", index + 1), "fingertip": tip})
    return {"placed": placed}


def _separate(blocks: list[dict]) -> None:
    """Push a later line down when it would cover a line already placed above it."""
    for index, block in enumerate(blocks):
        for earlier in blocks[:index]:
            if _overlaps(earlier, block):
                block["top"] = max(block["top"], earlier["top"] + earlier["height"] + _LINE_GAP)
        block["left"], block["top"] = _clamp_origin(block["left"], block["top"], block["width"], block["height"])


def _overlaps(earlier: dict, block: dict) -> bool:
    return not (
        earlier["left"] + earlier["width"] <= block["left"]
        or block["left"] + block["width"] <= earlier["left"]
        or earlier["top"] + earlier["height"] + _LINE_GAP <= block["top"]
        or block["top"] + block["height"] <= earlier["top"]
    )


def _clamp_origin(left: int, top: int, width: int, height: int) -> tuple[int, int]:
    left = max(_MARGIN, min(left, WIDTH - width - _MARGIN))
    top = max(_MARGIN, min(top, HEIGHT - height - _MARGIN))
    return left, top


def _frame_groups(frames: list[Path], count: int) -> list[list[Path]]:
    total = len(frames)
    return [frames[round(index * total / count) : round((index + 1) * total / count)] for index in range(count)]


def _key_plate(plate: Path, board: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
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
            "[0:v]scale=1920:1080,chromakey=0x00FF00:0.16:0.08[fg];[1:v]scale=1920:1080[bg];[bg][fg]overlay=0:0:shortest=1[v]",
            "-map",
            "[v]",
            "-map",
            "0:a?",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(dest),
        ],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-500:]
        raise CompositeError(detail or "ffmpeg could not key the green screen.")


def _hand_tips(result) -> list[tuple[float, float]]:
    return [(hand[_INDEX_TIP].x, hand[_INDEX_TIP].y) for hand in result.hand_landmarks]


def _landmarker():
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(_model_file())),
        running_mode=RunningMode.IMAGE,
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
