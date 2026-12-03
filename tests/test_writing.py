"""Tests for the writing arm: stroke tracing, timing, inverse kinematics, and the full render."""

from __future__ import annotations

import importlib.util
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from expressive_avatars.arm import Piece, _drop_held_object, erase_mask, render_arm, rig_from_body, rig_from_pose, solve_elbow
from expressive_avatars.chalk import HandTrack
from expressive_avatars.writing import StillBody, choose_side, gesture_zone
from expressive_avatars.strokes import Reveal, plan_strokes, trace
from expressive_avatars.writing import ARM_MOTION, assemble_written_lesson, key_plate, stage_steps, writing_region

ROOT = Path(__file__).resolve().parents[1]


def _mask(draw_fn, size=(80, 80)) -> np.ndarray:
    image = Image.new("L", size, 0)
    draw_fn(ImageDraw.Draw(image))
    return np.asarray(image)


def _preview_module():
    spec = importlib.util.spec_from_file_location("preview_chalk", ROOT / "scripts" / "preview_chalk.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StrokeTests(unittest.TestCase):
    def test_an_l_is_one_stroke_from_the_top(self) -> None:
        strokes = trace(_mask(lambda d: d.line([(20, 10), (20, 60), (60, 60)], fill=255, width=6)))
        self.assertEqual(len(strokes), 1)
        start, end = strokes[0][0], strokes[0][-1]
        self.assertLess(start[1], 25)
        self.assertGreater(end[0], 50)

    def test_equals_sign_is_two_strokes_top_first(self) -> None:
        strokes = trace(_mask(lambda d: (d.line([(10, 30), (70, 30)], fill=255, width=5), d.line([(10, 50), (70, 50)], fill=255, width=5))))
        self.assertEqual(len(strokes), 2)
        self.assertLess(strokes[0][0][1], strokes[1][0][1])
        # Each bar is drawn from its left end.
        self.assertLess(strokes[0][0][0], 25)

    def test_a_dot_is_a_tap(self) -> None:
        strokes = trace(_mask(lambda d: d.ellipse((38, 38, 42, 42), fill=255)))
        self.assertEqual(len(strokes), 1)
        self.assertLessEqual(abs(strokes[0][0][0] - 40), 2)

    def test_plan_fits_the_window_and_reveal_covers_the_ink(self) -> None:
        ink = _mask(lambda d: (d.line([(10, 30), (70, 30)], fill=255, width=5), d.line([(10, 50), (70, 50)], fill=255, width=5)))
        plan = plan_strokes([((100, 200), trace(ink))], 1.0, 2.0)
        self.assertAlmostEqual(plan.start, 1.0, places=3)
        self.assertAlmostEqual(plan.end, 2.0, places=2)
        point, down = plan.pen(1.2)
        self.assertTrue(down)
        self.assertTrue(100 <= point[0] <= 175 and 225 <= point[1] <= 235)
        _, down = plan.pen(plan.segments[1].start + 0.001)
        self.assertFalse(down)  # lifted between the two bars
        reveal = Reveal(plan, (400, 400), 5, [((100, 200), ink)])
        reveal.advance(1.25)
        partial = int((reveal.mask[200:280, 100:180] > 0).sum())
        reveal.advance(2.5)
        covered = reveal.mask[200:280, 100:180][ink > 96]
        self.assertTrue((covered > 0).all())
        self.assertLess(partial, int((reveal.mask[200:280, 100:180] > 0).sum()))


class ArmTests(unittest.TestCase):
    def test_ik_keeps_bone_lengths_and_reaches(self) -> None:
        shoulder, target = (500.0, 400.0), (300.0, 300.0)
        elbow, end = solve_elbow(shoulder, target, 150, 160)
        self.assertAlmostEqual(np.linalg.norm(elbow - shoulder), 150, places=3)
        self.assertAlmostEqual(np.linalg.norm(end - elbow), 160, places=3)
        self.assertLess(np.linalg.norm(end - np.array(target)), 1e-2)
        # The elbow hangs below the line from shoulder to target.
        self.assertGreater(elbow[1], (shoulder[1] + target[1]) / 2)

    def test_ik_stretches_toward_targets_out_of_reach(self) -> None:
        elbow, end = solve_elbow((0.0, 0.0), (1000.0, 0.0), 100, 100)
        self.assertAlmostEqual(np.linalg.norm(end), 200, delta=0.1)
        self.assertGreater(end[0], 199)

    def test_drawn_arm_puts_chalk_on_target(self) -> None:
        rig = rig_from_body((0.45, 0.1, 0.7, 1.0), "left")
        target = rig.shoulder + np.array([-0.6 * rig.reach, -0.2 * rig.reach])
        joints = rig.pose_for(rig.shoulder, target)
        self.assertLess(np.linalg.norm(joints["chalk"] - target), 1.0)
        patch, (x0, y0) = render_arm(rig, joints, (1080, 1920))
        tip = joints["chalk"] - np.array([x0, y0])
        near = patch[int(tip[1]) - 4 : int(tip[1]) + 4, int(tip[0]) - 4 : int(tip[0]) + 4, 3]
        self.assertGreater(near.max(), 0.5)

    def test_erase_keeps_the_torso(self) -> None:
        rig = rig_from_body((0.45, 0.1, 0.7, 1.0), "left")
        torso_x = rig.shoulder[0] + rig.radius
        mask = erase_mask(rig, rig.shoulder, (1080, 1920), torso_x)
        elbow = rig.elbow.astype(int)
        self.assertGreater(mask[elbow[1], elbow[0] - 2], 0.9)
        self.assertEqual(mask[elbow[1], int(torso_x) + 10], 0.0)

    def test_key_plate(self) -> None:
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        frame[0, 0] = (0, 255, 0)
        frame[1, 1] = (120, 120, 130)
        _, alpha = key_plate(frame)
        self.assertEqual(alpha[0, 0], 0.0)
        self.assertEqual(alpha[1, 1], 1.0)

    def test_region_sits_within_reach_beside_the_body(self) -> None:
        rig = rig_from_body((0.45, 0.1, 0.7, 1.0), "left")
        left, right, top, bottom = writing_region(rig, (0.45, 0.1, 0.7, 1.0))
        self.assertLess(right, rig.shoulder[0])
        for corner in ((left, top), (left, bottom), (right, top), (right, bottom)):
            self.assertLess(math.dist(corner, rig.shoulder), rig.reach * 1.02)

    def test_arm_mode_asks_heygen_to_keep_still(self) -> None:
        steps = stage_steps([{"motion": "Point"}], "arm")
        self.assertEqual(steps[0]["motion"], ARM_MOTION)
        self.assertEqual(stage_steps([{"motion": "Point"}], "reveal")[0]["motion"], "Point")


def _turned_pose(hidden: float) -> dict:
    """A body turned so the arm on the image's left may be hidden (visibility = hidden)."""
    return {
        12: (0.46, 0.35, 0.9), 11: (0.58, 0.34, 0.99),
        14: (0.45, 0.56, hidden), 13: (0.62, 0.60, 0.99),
        16: (0.43, 0.72, hidden), 15: (0.60, 0.82, 0.99),
        20: (0.42, 0.78, hidden), 19: (0.57, 0.89, 0.99),
        24: (0.49, 0.78, 0.9), 23: (0.57, 0.79, 0.9),
    }


class RealFootageTests(unittest.TestCase):
    def _frame(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        frame[:] = (0, 255, 0)
        alpha = np.zeros((1080, 1920), dtype=np.float32)
        alpha[300:1080, 620:1240] = 1.0
        frame[300:1080, 620:1240] = (30, 40, 80)
        return frame, alpha

    def test_hidden_arm_borrows_the_visible_one_behind_the_body(self) -> None:
        frame, alpha = self._frame()
        rig = rig_from_pose(_turned_pose(hidden=0.2), "left", frame, alpha)
        self.assertTrue(rig.behind)
        self.assertTrue(rig.cut)
        # The shoulder sits just inside the body's left edge, and the arm hangs down from it.
        self.assertGreater(rig.shoulder[0], 620)
        self.assertLess(rig.shoulder[0], 700)
        self.assertGreater(rig.tip[1], rig.shoulder[1] + 200)

    def test_visible_arm_is_used_as_it_is(self) -> None:
        frame, alpha = self._frame()
        rig = rig_from_pose(_turned_pose(hidden=0.95), "left", frame, alpha)
        self.assertFalse(rig.behind)
        self.assertAlmostEqual(rig.shoulder[0], 0.46 * 1920, delta=1)

    def test_held_bag_is_dropped_from_the_hand(self) -> None:
        image = np.zeros((10, 10, 4), dtype=np.uint8)
        image[..., 3] = 255
        image[:5, :, :3] = (200, 160, 130)  # skin
        image[5:, :, :3] = (20, 20, 22)  # black bag
        piece = Piece(image, 5, 5)
        _drop_held_object(piece)
        self.assertTrue((piece.image[:5, :, 3] == 255).all())
        self.assertTrue((piece.image[5:, :, 3] == 0).all())

    def test_gestures_are_only_replaced_where_the_hands_moved(self) -> None:
        calm = _turned_pose(0.9)
        still = StillBody(np.zeros((1080, 1920, 3), np.float32), np.zeros((1080, 1920), np.float32), np.zeros(2), 300, 20, 0.0, calm)
        resting = HandTrack(poses=[(0.0, calm), (0.5, calm)])
        self.assertIsNone(gesture_zone(resting, still, 0.25, 30))
        raised = dict(calm)
        raised[16] = (0.43, 0.50, 0.9)
        raised[20] = (0.42, 0.45, 0.9)
        zone = gesture_zone(HandTrack(poses=[(0.0, raised), (0.5, raised)]), still, 0.25, 30)
        self.assertIsNotNone(zone)
        self.assertEqual(zone[int(0.50 * 270), int(0.43 * 480)], 1)
        self.assertEqual(zone[int(0.30 * 270), int(0.52 * 480)], 0)  # the collar stays live

    def test_writing_side_setting(self) -> None:
        self.assertEqual(choose_side([], "right"), "right")
        self.assertEqual(choose_side([], "auto"), "left")
        self.assertEqual(choose_side([HandTrack(body=(0.1, 0, 0.4, 1))], "auto"), "right")


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg is required")
class WrittenLessonTests(unittest.TestCase):
    def test_the_avatar_writes_with_its_own_arm(self) -> None:
        preview = _preview_module()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            plate = folder / "plate.mp4"
            preview._demo_plate(plate, seconds=2.4)
            lesson = folder / "lesson.mp4"
            result = assemble_written_lesson(
                [plate], [{"index": 1, "text": "momentum is p = mv"}], lesson, work=folder, track_at=preview._demo_track
            )
            report = result["placed"][0]
            self.assertEqual(result["side"], "left")
            self.assertEqual(report["arm"], "cut from the plate")
            self.assertEqual(report["unreachable_frames"], 0)
            self.assertGreater(report["strokes"], 5)
            left, right, top, bottom = result["region"]

            def frame(seconds: float) -> np.ndarray:
                path = folder / f"f{seconds}.png"
                subprocess.run(["ffmpeg", "-y", "-ss", str(seconds), "-i", str(lesson), "-frames:v", "1", str(path)], check=True, capture_output=True)
                return np.asarray(Image.open(path).convert("RGB")).astype(int)

            def chalk(image: np.ndarray) -> int:
                region = image[top:bottom, left:right]
                return int(((region.min(axis=2) > 170)).sum())

            def sleeve(image: np.ndarray) -> int:
                region = image[top:bottom, left:right]
                r, g, b = region[..., 0], region[..., 1], region[..., 2]
                return int(((b > 100) & (b > r + 40) & (b > g + 15)).sum())

            start, middle, end = frame(0.05), frame(1.2), frame(2.35)
            self.assertLess(chalk(start), 50)
            self.assertGreater(chalk(middle), chalk(start))
            self.assertGreater(chalk(end), chalk(middle))
            # The arm is up over the board while writing, and back down at the end.
            self.assertGreater(sleeve(middle), 500)
            self.assertLess(sleeve(start), sleeve(middle) / 5)
            self.assertLess(sleeve(end), sleeve(middle) / 3)


if __name__ == "__main__":
    unittest.main()
