"""Tests for chalk writing: equations, timing, layout, and the keyed lesson."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from PIL import Image

from expressive_avatars.chalk import (
    HEIGHT,
    WIDTH,
    HandTrack,
    assemble_chalk_lesson,
    blank_board,
    column_bounds,
    finished_board,
    layout_steps,
    render_equation,
    split_equations,
    to_mathtext,
    writing_schedule,
)
from expressive_avatars.composite import assemble_lesson
from expressive_avatars.config import SAMPLE_AVATAR_ID, SAMPLE_VOICE_ID, Settings, _chalk_mode
from expressive_avatars.web import _default_assembler
from expressive_avatars.writing import assemble_written_lesson

UP = (0.43, 0.42)
DOWN = (0.43, 0.85)
BODY = (0.40, 0.18, 0.66, 1.0)


def track(pattern: str, body=BODY) -> HandTrack:
    """One sample per character at 8 per second: '^' hand up, '_' hand down, '.' no hand."""
    tips = {"^": UP, "_": DOWN, ".": None}
    return HandTrack(samples=[(index / 8, tips[char]) for index, char in enumerate(pattern)], body=body)


class EquationTests(unittest.TestCase):
    def test_plain_equations_become_mathtext(self) -> None:
        self.assertEqual(to_mathtext("p = mv"), "$p = mv$")
        self.assertEqual(to_mathtext("E = mc^2"), "$E = mc^{2}$")
        self.assertEqual(to_mathtext("F = m*a"), r"$F = m \cdot a$")
        self.assertEqual(to_mathtext("v = d/t"), r"$v = \frac{d}{t}$")
        self.assertEqual(to_mathtext("KE = (1/2)*m*v^2"), r"$KE = \frac{1}{2} \cdot m \cdot v^{2}$")

    def test_equation_renders_as_an_image(self) -> None:
        image = render_equation("E = mc^2", 60)
        self.assertIsNotNone(image)
        self.assertEqual(image.mode, "RGBA")
        self.assertGreater(image.width, image.height)

    def test_equation_is_pulled_out_of_the_words(self) -> None:
        words, equations = split_equations("momentum is p = mv")
        self.assertEqual(words, "Momentum")
        self.assertEqual(equations, ["p = mv"])
        words, equations = split_equations("force changes momentum")
        self.assertEqual((words, equations), ("Force changes momentum", []))


class ScheduleTests(unittest.TestCase):
    def test_writing_pauses_while_the_hand_is_down(self) -> None:
        # Up for 1s, down for 1s, up for 1s.
        progress = writing_schedule(track("^" * 8 + "_" * 8 + "^" * 8), 3.0)
        self.assertEqual(progress(0.0), 0.0)
        self.assertAlmostEqual(progress(1.0), 0.5, places=2)
        self.assertAlmostEqual(progress(1.5), 0.5, places=2)
        self.assertAlmostEqual(progress(2.0), 0.5, places=2)
        self.assertAlmostEqual(progress(3.0), 1.0, places=2)

    def test_single_dropout_does_not_pause(self) -> None:
        steady = writing_schedule(track("^" * 12), 1.5)
        blinking = writing_schedule(track("^" * 5 + "." + "^" * 6), 1.5)
        self.assertAlmostEqual(steady(0.75), blinking(0.75), places=2)

    def test_no_hand_writes_at_an_even_pace(self) -> None:
        for source in (None, track("." * 24)):
            progress = writing_schedule(source, 4.0)
            self.assertEqual(progress(0.0), 0.0)
            self.assertGreater(progress(2.0), 0.3)
            self.assertLess(progress(2.0), 0.7)
            self.assertEqual(progress(3.9), 1.0)

    def test_brief_raise_falls_back_to_even_pace(self) -> None:
        progress = writing_schedule(track("^^" + "_" * 30), 4.0)
        self.assertLess(progress(0.5), 1.0)
        self.assertGreater(progress(2.5), 0.5)


class LayoutTests(unittest.TestCase):
    STEPS = [
        {"index": 1, "text": "momentum is p = mv"},
        {"index": 2, "text": "force changes momentum"},
        {"index": 3, "text": "the cradle keeps moving, KE = (1/2)*m*v^2"},
    ]

    def test_column_sits_on_the_pointing_side_beside_the_body(self) -> None:
        left, right = column_bounds([track("^" * 8)])
        self.assertLessEqual(right, int(BODY[0] * WIDTH))
        self.assertGreaterEqual(right, int(BODY[0] * WIDTH) - 80)
        mirrored = HandTrack(samples=[(0.0, (0.62, 0.4))] * 8, body=(0.34, 0.18, 0.60, 1.0))
        left, right = column_bounds([mirrored])
        self.assertGreaterEqual(left, int(0.60 * WIDTH))

    def test_column_without_tracking_starts_at_the_left(self) -> None:
        left, right = column_bounds([None])
        self.assertEqual(left, 80)
        self.assertGreater(right - left, 400)

    def test_steps_stack_inside_the_column_and_frame(self) -> None:
        bounds = column_bounds([track("^" * 8)])
        boards = layout_steps(self.STEPS, bounds)
        self.assertEqual([board.index for board in boards], [1, 2, 3])
        bottoms = []
        for board in boards:
            self.assertTrue(board.units)
            # The chalk itself stays in the column (character boxes are padded for overhangs).
            x0, y0, x1, y1 = board.layer.getbbox()
            self.assertGreaterEqual(x0, bounds[0] - 4)
            self.assertLessEqual(x1, bounds[1] + 8)
            self.assertLessEqual(y1, HEIGHT)
            bottoms.append(max(unit.box[3] for unit in board.units))
        self.assertEqual(bottoms, sorted(bottoms))

    def test_long_lessons_shrink_to_fit(self) -> None:
        long = [{"index": i, "text": "a very long line of chalk " * 6 + "E = mc^2"} for i in (1, 2, 3)]
        boards = layout_steps(long, (80, 700))
        lowest = max(unit.box[3] for board in boards for unit in board.units)
        self.assertLessEqual(lowest, HEIGHT - 40)


def _green_plate(path: Path, seconds: float) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", f"color=c=0x00FF00:s=320x180:r=25:d={seconds}",
            "-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono",
            "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
        ],
        check=True,
        capture_output=True,
    )


def _frame(video: Path, seconds: float, dest: Path) -> Image.Image:
    subprocess.run(
        ["ffmpeg", "-y", "-ss", str(seconds), "-i", str(video), "-frames:v", "1", str(dest)],
        check=True,
        capture_output=True,
    )
    return Image.open(dest).convert("L")


def _chalk_pixels(image: Image.Image) -> int:
    return sum(image.point(lambda value: 255 if value > 150 else 0).crop((40, 40, WIDTH - 40, HEIGHT - 40)).histogram()[255:])


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg is required")
class LessonTests(unittest.TestCase):
    def test_board_fills_in_and_earlier_steps_stay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            plates = [folder / "one.mp4", folder / "two.mp4"]
            for plate in plates:
                _green_plate(plate, 2.0)
            lesson = folder / "lesson.mp4"
            # Hand up the whole first second, then down.
            result = assemble_chalk_lesson(
                plates,
                [{"index": 1, "text": "momentum is p = mv"}, {"index": 2, "text": "force changes momentum"}],
                lesson,
                work=folder / "build",
                track_at=lambda plate, work: track("^" * 8 + "_" * 8),
            )
            self.assertTrue(lesson.is_file())
            self.assertTrue(all(item["paced_by_hand"] for item in result["placed"]))
            start = _chalk_pixels(_frame(lesson, 0.05, folder / "a.png"))
            middle = _chalk_pixels(_frame(lesson, 0.5, folder / "b.png"))
            paused = _chalk_pixels(_frame(lesson, 1.6, folder / "c.png"))
            step_two_start = _chalk_pixels(_frame(lesson, 2.05, folder / "d.png"))
            end = _chalk_pixels(_frame(lesson, 3.9, folder / "e.png"))
            self.assertLess(start, middle)
            self.assertLess(middle, paused)
            # Step 1 is finished and still on the board when step 2 begins.
            self.assertGreaterEqual(step_two_start, paused * 0.9)
            self.assertLess(step_two_start, end)
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(lesson)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertGreater(float(probe.stdout.strip()), 3.8)

    def test_without_a_hand_track_it_still_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            plate = folder / "one.mp4"
            _green_plate(plate, 1.5)
            lesson = folder / "lesson.mp4"
            result = assemble_chalk_lesson([plate], [{"index": 1, "text": "E = mc^2"}], lesson, track_at=lambda p, w: None)
            self.assertFalse(result["placed"][0]["paced_by_hand"])
            self.assertGreater(result["placed"][0]["writing_seconds"], 0.5)
            self.assertGreater(_chalk_pixels(_frame(lesson, 1.4, folder / "end.png")), 0)

    def test_finished_board_has_every_step(self) -> None:
        boards = layout_steps([{"index": 1, "text": "one"}, {"index": 2, "text": "two"}], (80, 700))
        board = blank_board()
        for step in boards:
            board = finished_board(board, step)
        self.assertGreater(_chalk_pixels(board.convert("L")), _chalk_pixels(finished_board(blank_board(), boards[0]).convert("L")))


class SettingTests(unittest.TestCase):
    def test_arm_is_the_default_and_modes_switch_the_compositor(self) -> None:
        settings = Settings(
            api_key="",
            avatar_id=SAMPLE_AVATAR_ID,
            avatar_name="Dante",
            voice_id=SAMPLE_VOICE_ID,
            engine="avatar_iv",
            max_seconds=10,
            background="#f7f4ee",
            aspect_ratio="16:9",
            resolution="1080p",
            poll_seconds=1,
            timeout_seconds=5,
            bert_model="fake",
            action_threshold=0.35,
            object_threshold=0.35,
            bert_device="cpu",
            port=5000,
            output_dir=Path("."),
        )
        self.assertIs(_default_assembler(settings), assemble_written_lesson)
        self.assertIs(_default_assembler(replace(settings, chalk_mode="reveal")), assemble_chalk_lesson)
        self.assertIs(_default_assembler(replace(settings, chalk_mode="off")), assemble_lesson)

    def test_mode_names(self) -> None:
        self.assertEqual(_chalk_mode("on"), "arm")
        self.assertEqual(_chalk_mode("Reveal"), "reveal")
        self.assertEqual(_chalk_mode("false"), "off")
        with self.assertRaises(ValueError):
            _chalk_mode("sideways")


if __name__ == "__main__":
    unittest.main()
