"""Place each lesson line beside the detected fingertip and key the avatar onto the board."""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
from pathlib import Path
from statistics import median

from PIL import Image, ImageDraw, ImageFont

from expressive_avatars.staging import (
    CADENCE,
    DEFAULT_WALK,
    block_lesson,
    flip_side,
    gesture_side,
    hand_raised,
    mirror_box,
    mirror_point,
    pointing_side,
)

WIDTH = 1920
HEIGHT = 1080

# A walk path moves the keyed plate across the board instead of pinning it full-frame.
# "enter" and "rest" are normalized anchors for the plate's bottom-center; "scale"
# shrinks the plate so the avatar reads as a figure in the scene. See staging.py.
# The board line fades in over this many seconds once the avatar has arrived.
TEXT_FADE_SECONDS = 0.4
# A raised hand above this height sets the line's height; a hand at the hip does not.
_RAISED_HAND = 0.65
_TEXT_MARGIN = 60
_TEXT_GAP = 80
# Where a walking step's line sits, as shares of the avatar's visible height from
# the top of its head: about shoulder level, kept between the face and the chest.
_TEXT_LEVEL = 0.25
_TEXT_BAND = (0.12, 0.4)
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


def clear_text_origin(
    avatar_box: tuple[float, float, float, float],
    fingertip: tuple[float, float] | None,
    block_width: int,
    block_height: int,
    *,
    raised: bool | None = None,
    hand_side: str | None = None,
    width: int = WIDTH,
    height: int = HEIGHT,
) -> tuple[int, int]:
    """Put the text block beside the avatar, on the side its hand is on, at its shoulder height.

    avatar_box is the avatar's left, top, right, bottom in frame pixels. The hand's
    side wins whenever the block fits there; otherwise the roomier side that fits,
    or the roomier side outright.

    Height follows the body, not the frame: the block centers at _TEXT_LEVEL of the
    way down the visible body (about the shoulders). A raised hand can pull it toward
    the hand, but only within _TEXT_BAND (face to chest), so the line never drifts
    above the head or down to the board's bottom edge. raised says whether the hand
    is high on the body; left as None, a hand above _RAISED_HAND of the frame counts.
    hand_side ("left" or "right") is the side the gesture points to, when already
    known; left as None it is read from the fingertip.
    """
    left, body_top, right, body_bottom = avatar_box
    room_left = left - _TEXT_GAP - _TEXT_MARGIN
    room_right = width - _TEXT_MARGIN - right - _TEXT_GAP
    rooms = {"left": room_left, "right": room_right}
    fits = [side for side, room in rooms.items() if room >= block_width]
    if hand_side is None and fingertip is not None:
        hand_side = "right" if fingertip[0] * width >= (left + right) / 2 else "left"
    if hand_side in fits:
        side = hand_side
    elif fits:
        side = max(fits, key=rooms.get)
    else:
        side = max(rooms, key=rooms.get)
    x = right + _TEXT_GAP if side == "right" else left - _TEXT_GAP - block_width
    if raised is None:
        raised = fingertip is not None and fingertip[1] < _RAISED_HAND
    span = max(1.0, body_bottom - body_top)
    center = body_top + _TEXT_LEVEL * span
    if fingertip is not None and raised:
        center = fingertip[1] * height
    center = min(max(center, body_top + _TEXT_BAND[0] * span), body_top + _TEXT_BAND[1] * span)
    y = center - block_height / 2
    x = max(_TEXT_MARGIN, min(x, width - _TEXT_MARGIN - block_width))
    y = max(_TEXT_MARGIN, min(y, height - _TEXT_MARGIN - block_height))
    return int(x), int(y)


def _blank_board() -> Image.Image:
    image = Image.new("RGB", (WIDTH, HEIGHT), "#16332c")
    ImageDraw.Draw(image).rectangle((24, 24, WIDTH - 24, HEIGHT - 24), outline="#d7c7a1", width=8)
    return image


def _step_lines(draw: ImageDraw.ImageDraw, step: dict) -> tuple[str, str, int, int]:
    """Heading, wrapped body, and the block's width and height in pixels."""
    import textwrap

    heading = f"Step {step['index']}"
    wrapped = textwrap.fill(step.get("text") or "", width=32)
    lines = wrapped.split("\n") if wrapped else [""]
    block_width = int(
        max(
            draw.textlength(heading, font=_title_font()),
            *(draw.textlength(line, font=_body_font()) for line in lines),
        )
    ) + 8
    block_height = 70 + 46 * len(lines)
    return heading, wrapped, block_width, block_height


def _draw_lines(draw: ImageDraw.ImageDraw, origin: tuple[int, int], heading: str, wrapped: str) -> None:
    left, top = origin
    draw.text((left, top), heading, fill="#f3e6c4", font=_title_font())
    draw.text((left, top + 70), wrapped, fill="#f7f4ee", font=_body_font(), spacing=8)


def _title_font():
    return ImageFont.load_default(size=54)


def _body_font():
    return ImageFont.load_default(size=36)


def _png(image: Image.Image) -> bytes:
    import io

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def draw_step_board(step: dict, fingertip: tuple[float, float] | None) -> bytes:
    """A full-frame blackboard with this step's line sitting beside the fingertip."""
    image = _blank_board()
    draw = ImageDraw.Draw(image)
    heading, wrapped, block_width, block_height = _step_lines(draw, step)
    _draw_lines(draw, text_origin(fingertip, block_width, block_height), heading, wrapped)
    return _png(image)


def draw_walk_layers(
    step: dict,
    avatar_box: tuple[float, float, float, float],
    fingertip: tuple[float, float] | None,
    raised: bool | None = None,
    hand_side: str | None = None,
) -> tuple[bytes, bytes, tuple[int, int, int, int]]:
    """An empty board, a transparent layer with the step's line clear of the avatar, and the line's box.

    The line is a separate layer so it can fade in once the avatar has walked into place.
    """
    layer = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    heading, wrapped, block_width, block_height = _step_lines(draw, step)
    left, top = clear_text_origin(
        avatar_box, fingertip, block_width, block_height, raised=raised, hand_side=hand_side
    )
    _draw_lines(draw, (left, top), heading, wrapped)
    return _png(_blank_board()), _png(layer), (left, top, left + block_width, top + block_height)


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


def _subject_masks(video_path: Path, work: Path | None = None) -> list:
    """Boolean not-green-screen masks for frames sampled 4 times a second across the whole plate.

    Empty when ffmpeg or numpy is missing or the plate cannot be read.
    """
    if shutil.which("ffmpeg") is None:
        return []
    try:
        import numpy as np
    except ImportError:
        return []
    folder = work or video_path.parent / f"{video_path.stem}-frames"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("sil-*.png"):
        old.unlink()
    probe = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-vf", "fps=4,scale=320:-1", str(folder / "sil-%03d.png")],
        capture_output=True,
        check=False,
    )
    frames = sorted(folder.glob("sil-*.png"))
    if probe.returncode != 0:
        return []
    masks = []
    for frame in frames:
        with Image.open(frame) as image:
            pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
        red, green, blue = pixels[..., 0], pixels[..., 1], pixels[..., 2]
        masks.append(~((green > 90) & (green - red > 40) & (green - blue > 40)))
    return masks


def detect_silhouette(
    video_path: Path, work: Path | None = None
) -> tuple[float, float, float, float] | None:
    """Normalized left, top, right, bottom of everything that is not green screen, across the plate.

    None when ffmpeg or numpy is missing or no frame has a subject.
    """
    boxes = [box for box in map(_mask_box, _subject_masks(video_path, work)) if box is not None]
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def detect_reach(video_path: Path, work: Path | None = None) -> tuple[float, float] | None:
    """How far the arms extend beyond their resting reach, left and right, in plate widths.

    For each frame, reach is measured from the head's center line to the outermost
    part of the body between chest and waist. A side's extension is its largest
    reach minus its smallest, so a body that simply stands turned (one side always
    wider) does not count as pointing. None when no frame has a subject.
    """
    lefts, rights = [], []
    for mask in _subject_masks(video_path, work):
        height, width = mask.shape
        head = mask[int(0.03 * height):int(0.15 * height)].any(axis=0).nonzero()[0]
        band = (mask[int(0.35 * height):int(0.8 * height)].mean(axis=0) > 0.01).nonzero()[0]
        if len(head) == 0 or len(band) == 0:
            continue
        axis = (head[0] + head[-1] + 1) / 2
        lefts.append((axis - band[0]) / width)
        rights.append((band[-1] + 1 - axis) / width)
    if not lefts:
        return None
    return (max(lefts) - min(lefts), max(rights) - min(rights))


def _mask_box(mask) -> tuple[float, float, float, float] | None:
    """Bounding box of a boolean mask, ignoring rows and columns with only stray pixels."""
    height, width = mask.shape
    columns = (mask.mean(axis=0) > 0.01).nonzero()[0]
    rows = (mask.mean(axis=1) > 0.01).nonzero()[0]
    if len(columns) == 0 or len(rows) == 0:
        return None
    return (
        columns[0] / width,
        rows[0] / height,
        (columns[-1] + 1) / width,
        (rows[-1] + 1) / height,
    )


def plate_box(anchor: tuple[float, float], scale: float) -> tuple[int, int, int, int]:
    """Left, top, width, height in frame pixels of the scaled plate whose bottom-center sits at anchor."""
    width = round(WIDTH * scale / 2) * 2
    height = round(HEIGHT * scale / 2) * 2
    left = round(anchor[0] * WIDTH - width / 2)
    top = round(anchor[1] * HEIGHT - height)
    return left, top, width, height


def _path_values(path: dict) -> tuple[float, float, float, tuple, tuple]:
    scale = float(path.get("scale", DEFAULT_WALK["scale"]))
    seconds = float(path.get("walk_seconds", DEFAULT_WALK["walk_seconds"]))
    bob = float(path.get("bob", DEFAULT_WALK["bob"]))
    rest = tuple(path.get("rest", DEFAULT_WALK["rest"]))
    enter = tuple(path.get("enter", (DEFAULT_WALK["enter"][0], rest[1])))
    return scale, seconds, bob, enter, rest


def walk_hold(path: dict | None) -> float:
    """Seconds the avatar spends walking before it speaks. Zero when it starts at rest."""
    if path is None:
        return 0.0
    scale, seconds, _bob, enter, rest = _path_values(path)
    if seconds <= 0 or plate_box(enter, scale)[:2] == plate_box(rest, scale)[:2]:
        return 0.0
    return seconds


def walk_overlay(path: dict) -> tuple[str, str, int, int]:
    """Overlay x/y expressions easing the plate from enter to rest, plus the scaled plate size.

    The move uses smoothstep so the avatar starts and stops gently, and the bob only
    runs while it is moving.
    """
    scale, seconds, bob, enter, rest = _path_values(path)
    left0, top0, width, height = plate_box(enter, scale)
    left1, top1, _, _ = plate_box(rest, scale)
    if walk_hold(path) == 0:
        return str(left1), str(top1), width, height
    progress = f"min(t/{seconds:g},1)"
    ease = f"{progress}*{progress}*(3-2*{progress})"
    x = f"{left0}+{left1 - left0}*{ease}"
    y = f"{top0}+{top1 - top0}*{ease}-{bob:g}*abs(sin(PI*{CADENCE:g}*t))*lt(t,{seconds:g})"
    return x, y, width, height


def keyed_filter(path: dict | None, has_audio: bool = True) -> tuple[str, str]:
    """The ffmpeg filter graph and audio map keying the plate over the board.

    With a path, input 2 is the step's text layer. The plate's first frame is held
    while the avatar walks, the speech is delayed by the same amount, and the line
    fades in once the avatar arrives.
    """
    keyed = f"scale={WIDTH}:{HEIGHT},chromakey=0x00FF00:0.16:0.08"
    board = f"[1:v]scale={WIDTH}:{HEIGHT}[bg]"
    if path is None:
        return f"[0:v]{keyed}[fg];{board};[bg][fg]overlay=0:0:shortest=1[v]", "0:a?"
    hold = walk_hold(path)
    x, y, width, height = walk_overlay(path)
    freeze = f"tpad=start_duration={hold:g}:start_mode=clone," if hold else ""
    flip = "hflip," if path.get("mirror") else ""
    graph = (
        f"[0:v]{flip}{freeze}{keyed},scale={width}:{height}[fg];{board};"
        f"[2:v]format=rgba,fade=t=in:st={hold:g}:d={TEXT_FADE_SECONDS:g}:alpha=1[txt];"
        f"[bg][txt]overlay=0:0[board];"
        f"[board][fg]overlay=x='{x}':y='{y}':shortest=1[v]"
    )
    if hold and has_audio:
        return f"{graph};[0:a]adelay=delays={round(hold * 1000)}:all=1[a]", "[a]"
    return graph, "0:a?"


def resting_fingertip(
    fingertip: tuple[float, float] | None, path: dict | None
) -> tuple[float, float] | None:
    """Where a fingertip found on the full plate sits once the plate is scaled and placed at rest."""
    if fingertip is None or path is None:
        return fingertip
    scale, _seconds, _bob, _enter, rest = _path_values(path)
    left, top, width, height = plate_box(rest, scale)
    return ((left + fingertip[0] * width) / WIDTH, (top + fingertip[1] * height) / HEIGHT)


def resting_box(
    silhouette: tuple[float, float, float, float] | None, path: dict
) -> tuple[int, int, int, int]:
    """The avatar's left, top, right, bottom in frame pixels once the plate is at rest.

    Without a silhouette the whole plate counts as the avatar.
    """
    scale, _seconds, _bob, _enter, rest = _path_values(path)
    left, top, width, height = plate_box(rest, scale)
    box = silhouette or (0.0, 0.0, 1.0, 1.0)
    return (
        max(0, round(left + box[0] * width)),
        max(0, round(top + box[1] * height)),
        min(WIDTH, round(left + box[2] * width)),
        min(HEIGHT, round(top + box[3] * height)),
    )


def assemble_lesson(
    plates: list[Path],
    steps: list[dict],
    dest: Path,
    *,
    work: Path | None = None,
    fingertip_at=detect_fingertip,
    silhouette_at=detect_silhouette,
    reach_at=detect_reach,
) -> dict:
    """Key each green plate over a board whose text sits beside that plate's fingertip.

    A step may carry a "path" dict (see staging.walk_paths) to scale the plate down
    and walk it from its enter spot to its rest spot before it speaks. Its line is
    then placed on the side of the avatar the hand is on and fades in on arrival.
    When every step's path is "auto", the lesson is re-blocked from the rendered
    plates (staging.block_lesson): it keeps one crossing at the midpoint, starts on
    the side that suits the most gestures, and mirrors any plate whose hand still
    points away from its line. Without a path the plate stays full-frame and
    stationary as before.
    """
    if shutil.which("ffmpeg") is None:
        raise CompositeError("ffmpeg is required to key the green screen and join the plates.")
    folder = work or dest.parent / f"{dest.stem}-build"
    folder.mkdir(parents=True, exist_ok=True)
    pairs = list(zip(plates, steps))
    tips = [fingertip_at(plate, folder) for plate, _step in pairs]
    shapes = [silhouette_at(plate, folder) if step.get("path") else None for plate, step in pairs]
    paths = [step.get("path") for _plate, step in pairs]
    reaches = [reach_at(plate, folder) if step.get("path") else None for plate, step in pairs]
    rendered = [gesture_side(reach, tip, shape) for reach, tip, shape in zip(reaches, tips, shapes)]
    if paths and all(path and path.get("auto") for path in paths):
        paths = block_lesson(rendered)
    clips: list[Path] = []
    placed: list[dict] = []
    for index, ((plate, step), tip, shape, path) in enumerate(zip(pairs, tips, shapes, paths)):
        side = rendered[index]
        if path and path.get("mirror"):
            tip, shape, side = mirror_point(tip), mirror_box(shape), flip_side(side)
        fingertip = resting_fingertip(tip, path)
        board = folder / f"board-{index}.png"
        clip = folder / f"scene-{index}.mp4"
        record = {"index": step.get("index", index + 1), "fingertip": fingertip}
        if path is None:
            board.write_bytes(draw_step_board(step, fingertip))
            _key_plate(plate, board, clip)
        else:
            avatar = resting_box(shape, path)
            raised = hand_raised(tip, shape) if shape is not None else None
            blank, text, text_box = draw_walk_layers(step, avatar, fingertip, raised, side)
            board.write_bytes(blank)
            layer = folder / f"text-{index}.png"
            layer.write_bytes(text)
            _key_plate(plate, board, clip, path, layer)
            record.update(
                {
                    "avatar": avatar,
                    "text_box": text_box,
                    "walk_seconds": walk_hold(path),
                    "path": path,
                    "rendered_pointing": rendered[index],
                    "reach": reaches[index],
                    "pointing": side,
                    "mirrored": bool(path.get("mirror")),
                    "raised": raised,
                }
            )
        clips.append(clip)
        placed.append(record)
    _join(clips, dest)
    return {"placed": placed}


def _has_audio(video: Path) -> bool:
    """Whether the plate has a sound track. Assumed yes when ffprobe is unavailable."""
    if shutil.which("ffprobe") is None:
        return True
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", str(video)],
        capture_output=True,
        check=False,
    )
    return bool(probe.stdout.strip())


def _key_plate(
    plate: Path, board: Path, dest: Path, path: dict | None = None, text_layer: Path | None = None
) -> None:
    graph, audio = keyed_filter(path, _has_audio(plate) if path is not None else True)
    inputs = ["-i", str(plate), "-loop", "1", "-i", str(board)]
    if path is not None:
        if text_layer is None:
            raise CompositeError("A walking step needs its text layer.")
        inputs += ["-loop", "1", "-i", str(text_layer)]
    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            graph,
            "-map",
            "[v]",
            "-map",
            audio,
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


def _join(clips: list[Path], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if len(clips) == 1:
        shutil.copyfile(clips[0], dest)
        return
    listing = dest.with_suffix(".txt")
    listing.write_text("".join(f"file '{clip.resolve()}'\n" for clip in clips))
    completed = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(dest)],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-500:]
        raise CompositeError(detail or "ffmpeg could not join the lesson plates.")


def _hand_tips(result) -> list[tuple[float, float]]:
    return [(hand[_INDEX_TIP].x, hand[_INDEX_TIP].y) for hand in result.hand_landmarks]


def _landmarker():
    import mediapipe as mp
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

