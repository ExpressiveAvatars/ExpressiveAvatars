"""Tests for the walking composite: blocking, text placement, timing, and the hookup."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from expressive_avatars.bert_prompt import ActionIdentifier
from expressive_avatars.composite import (
    assemble_lesson,
    clear_text_origin,
    detect_reach,
    detect_silhouette,
    keyed_filter,
    resting_box,
    walk_hold,
)
from expressive_avatars.config import Settings
from expressive_avatars.scripting import SAMPLE_PROMPT, lesson_steps
from expressive_avatars.staging import (
    GROUND,
    SPOTS,
    MAX_SECONDS,
    block_lesson,
    gesture_side,
    hand_raised,
    plan_spots,
    pointing_side,
    reach_side,
    walk_paths,
    walk_seconds,
    wants_walk,
)
from expressive_avatars.web import create_app

from test_mvp import OrthogonalEmbedder, WebTests

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _green_plate(dest: Path, seconds: float = 1.0, hand: bool = False) -> None:
    """A green-screen plate whose 'avatar' is a red bar at x 40-60%, y 11-100% of the frame.

    With hand, a blue square at x 31-37%, y 33-44% stands in for a hand on the body's left.
    """
    video = f"color=c=0x00FF00:s=640x360:d={seconds},drawbox=x=256:y=40:w=128:h=320:color=red:t=fill"
    if hand:
        video += ",drawbox=x=200:y=120:w=40:h=40:color=blue:t=fill"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", video,
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(dest),
        ],
        check=True,
        capture_output=True,
    )


def _frame(video: Path, at: float, dest: Path):
    from PIL import Image

    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{at}", "-i", str(video), "-frames:v", "1", str(dest)],
        check=True,
        capture_output=True,
    )
    return Image.open(dest).convert("RGB")


def _duration(video: Path, stream: str | None = None) -> float:
    args = ["ffprobe", "-v", "error"]
    if stream:
        args += ["-select_streams", stream, "-show_entries", "stream=duration"]
    else:
        args += ["-show_entries", "format=duration"]
    probe = subprocess.run([*args, "-of", "csv=p=0", str(video)], check=True, capture_output=True, text=True)
    return float(probe.stdout.strip().splitlines()[0])


class StagingTests(unittest.TestCase):
    def test_avatar_walks_in_then_crosses_once_at_the_midpoint(self) -> None:
        paths = walk_paths(3)
        self.assertLess(paths[0]["enter"][0], 0)
        self.assertEqual([path["rest"][0] for path in paths], [SPOTS[0], SPOTS[1], SPOTS[1]])
        for previous, current in zip(paths, paths[1:]):
            self.assertEqual(current["enter"], previous["rest"])
        self.assertTrue(all(path["rest"][1] == GROUND > 1 for path in paths))
        self.assertEqual(paths[2]["walk_seconds"], 0.0)
        json.dumps(paths)

    def test_crossing_lands_midway_for_any_length(self) -> None:
        self.assertEqual(plan_spots(1), [SPOTS[0]])
        self.assertEqual(plan_spots(2), [SPOTS[0], SPOTS[1]])
        self.assertEqual(plan_spots(4), [SPOTS[0], SPOTS[0], SPOTS[1], SPOTS[1]])
        self.assertEqual(plan_spots(3, first=1), [SPOTS[1], SPOTS[0], SPOTS[0]])

    def test_pace_is_a_slow_teacher_walk(self) -> None:
        crossing = walk_paths(2)[1]["walk_seconds"]
        # About 2.2 m of a 4 m board at roughly 0.8-1.0 m/s.
        self.assertGreaterEqual(crossing, 2.2)
        self.assertLessEqual(crossing, 2.8)
        self.assertLessEqual(walk_paths(1)[0]["walk_seconds"], MAX_SECONDS)

    def test_walk_time_follows_distance(self) -> None:
        self.assertEqual(walk_seconds((0.2, 1), (0.2, 1)), 0.0)
        self.assertEqual(walk_seconds((0.2, 1), (0.25, 1)), 0.6)
        self.assertEqual(walk_seconds((-3, 1), (3, 1)), MAX_SECONDS)
        self.assertLess(walk_seconds((0.22, 1), (0.78, 1)), walk_seconds((-0.4, 1), (0.22, 1)))

    def test_walk_mode(self) -> None:
        asked = [{"label": "point"}, {"label": "walk"}]
        self.assertTrue(wants_walk("auto", asked))
        self.assertFalse(wants_walk("auto", [{"label": "point"}]))
        self.assertFalse(wants_walk("auto", None))
        self.assertTrue(wants_walk("always", []))
        self.assertFalse(wants_walk("never", asked))

    def test_lesson_steps_carry_paths_only_when_walking(self) -> None:
        still, _ = lesson_steps(SAMPLE_PROMPT, 10)
        self.assertTrue(all("path" not in step for step in still))
        walking, _ = lesson_steps(SAMPLE_PROMPT, 10, walk=True)
        self.assertEqual([step["path"] for step in walking], walk_paths(3))

    def test_motion_prompt_points_at_where_the_line_will_be(self) -> None:
        still, _ = lesson_steps(SAMPLE_PROMPT, 10)
        self.assertNotIn("frame", still[0]["motion"])
        walking, _ = lesson_steps(SAMPLE_PROMPT, 10, walk=True)
        # Step 1 stands left, so its line is to the right; steps 2 and 3 stand right.
        self.assertIn("toward the right side of the frame (your left)", walking[0]["motion"])
        self.assertIn("toward the left side of the frame (your right)", walking[1]["motion"])
        self.assertIn("toward the left side of the frame (your right)", walking[2]["motion"])
        self.assertTrue(all(step["motion"].startswith("Begin with both arms relaxed") for step in walking))

    def test_walking_is_on_by_default(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop("AVATAR_WALK", None)
            self.assertEqual(Settings.from_env().walk, "always")
        with patch.dict(os.environ, {"AVATAR_WALK": ""}):
            self.assertEqual(Settings.from_env().walk, "always")

    def test_walk_setting_is_validated(self) -> None:
        with patch.dict(os.environ, {"AVATAR_WALK": "Always"}):
            self.assertEqual(Settings.from_env().walk, "always")
        with patch.dict(os.environ, {"AVATAR_WALK": "sometimes"}):
            with self.assertRaises(ValueError):
                Settings.from_env()

    def test_walk_request_survives_the_review(self) -> None:
        identifier = ActionIdentifier(OrthogonalEmbedder(), model_name="orthogonal")
        review = identifier.analyze("Walk to the blackboard. " + SAMPLE_PROMPT)
        self.assertIn("walk", {item["label"] for item in review["actions"]})
        self.assertTrue(wants_walk("auto", review["actions"]))


class PlacementTests(unittest.TestCase):
    def test_text_goes_on_the_clear_side(self) -> None:
        avatar = (300, 500, 700, 1080)
        left, top = clear_text_origin(avatar, None, 500, 120)
        self.assertFalse(_overlaps(avatar, (left, top, left + 500, top + 120)))
        self.assertGreater(left, 700)
        mirrored = (1220, 500, 1620, 1080)
        left, _ = clear_text_origin(mirrored, None, 500, 120)
        self.assertLess(left + 500, 1220)

    def test_hand_side_wins_when_both_sides_fit(self) -> None:
        avatar = (800, 500, 1100, 1080)
        left, _top = clear_text_origin(avatar, (0.40, 0.45), 400, 120)
        self.assertEqual(left, 800 - 80 - 400)
        right_left, _ = clear_text_origin(avatar, (0.60, 0.45), 400, 120)
        self.assertEqual(right_left, 1100 + 80)

    def test_line_sits_at_shoulder_height_of_the_body(self) -> None:
        # Visible body from y 500 to 1080: shoulders at 500 + 0.25 * 580 = 645.
        body = (300, 500, 700, 1080)
        _, top = clear_text_origin(body, (0.3, 0.9), 400, 120, raised=False)
        self.assertEqual(top, int(645 - 60))
        _, no_hand = clear_text_origin(body, None, 400, 120)
        self.assertEqual(no_hand, top)

    def test_raised_hand_moves_the_line_only_between_face_and_chest(self) -> None:
        body = (300, 500, 700, 1080)
        face, chest = 500 + 0.12 * 580, 500 + 0.4 * 580
        _, near = clear_text_origin(body, (0.3, 680 / 1080), 400, 120, raised=True)
        self.assertEqual(near, int(680 - 60))
        _, low = clear_text_origin(body, (0.3, 1000 / 1080), 400, 120, raised=True)
        self.assertEqual(low, int(chest - 60))
        _, high = clear_text_origin(body, (0.3, 100 / 1080), 400, 120, raised=True)
        self.assertEqual(high, int(face - 60))

    def test_resting_box_maps_the_silhouette_into_the_frame(self) -> None:
        path = {"rest": (0.5, 1.0), "scale": 0.5}
        self.assertEqual(resting_box((0.4, 0.1, 0.6, 1.0), path), (864, 594, 1056, 1080))
        self.assertEqual(resting_box(None, path), (480, 540, 1440, 1080))


class TimingTests(unittest.TestCase):
    def test_walking_holds_the_first_frame_and_delays_speech(self) -> None:
        path = {"enter": (-0.4, 1.2), "rest": (0.22, 1.2), "walk_seconds": 0.5, "scale": 0.75}
        graph, audio = keyed_filter(path, has_audio=True)
        self.assertIn("tpad=start_duration=0.5:start_mode=clone", graph)
        self.assertIn("fade=t=in:st=0.5", graph)
        self.assertIn("adelay=delays=500:all=1[a]", graph)
        self.assertEqual(audio, "[a]")
        silent, silent_audio = keyed_filter(path, has_audio=False)
        self.assertNotIn("adelay", silent)
        self.assertEqual(silent_audio, "0:a?")

    def test_standing_still_has_no_hold(self) -> None:
        path = {"enter": (0.22, 1.2), "rest": (0.22, 1.2), "walk_seconds": 1.0}
        self.assertEqual(walk_hold(path), 0.0)
        self.assertEqual(walk_hold(None), 0.0)
        graph, _ = keyed_filter(path)
        self.assertNotIn("tpad", graph)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are needed to render")
class RenderTests(unittest.TestCase):
    def test_silhouette_is_found_on_a_green_plate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            plate = Path(directory) / "plate.mp4"
            _green_plate(plate)
            box = detect_silhouette(plate, Path(directory))
        self.assertIsNotNone(box)
        for found, expected in zip(box, (0.4, 0.111, 0.6, 1.0)):
            self.assertAlmostEqual(found, expected, delta=0.02)

    def test_two_step_walking_lesson(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            plates = [folder / "plate-1.mp4", folder / "plate-2.mp4"]
            for plate in plates:
                _green_plate(plate)
            # Explicit (not "auto") paths with short walks, so the render is quick and not re-blocked.
            paths = [{**path, "walk_seconds": 0.5, "auto": False} for path in walk_paths(2)]
            steps = [
                {"index": 1, "text": "momentum is mass times velocity", "path": paths[0]},
                {"index": 2, "text": "force changes momentum", "path": paths[1]},
            ]
            lesson = folder / "lesson.mp4"
            result = assemble_lesson(plates, steps, lesson, fingertip_at=lambda path, work: None)
            first, second = result["placed"]

            # The line never sits on the avatar, and it switches sides as the avatar crosses.
            for placed in result["placed"]:
                self.assertFalse(_overlaps(placed["avatar"], placed["text_box"]))
            self.assertGreater(first["text_box"][0], first["avatar"][2])
            self.assertLess(second["text_box"][2], second["avatar"][0])

            # Each scene is its walk plus its plate, and the speech is pushed back to match.
            self.assertAlmostEqual(_duration(lesson), 3.0, delta=0.15)
            self.assertAlmostEqual(_duration(folder / "lesson-build" / "scene-0.mp4", "a:0"), 1.5, delta=0.1)

            def brightest(image, box) -> int:
                return image.crop(box).convert("L").getextrema()[1]

            walking = _frame(lesson, 0.2, folder / "walking.png")
            self.assertLess(brightest(walking, first["text_box"]), 120)
            arrived = _frame(lesson, 1.3, folder / "arrived.png")
            self.assertGreater(brightest(arrived, first["text_box"]), 200)

            # Step 2 starts where step 1 stopped, not off-screen.
            left, top, right, bottom = first["avatar"]
            center = ((left + right) // 2, (top + bottom) // 2)
            handoff = _frame(lesson, 1.55, folder / "handoff.png")
            red, green, _blue = handoff.getpixel(center)
            self.assertGreater(red, 150)
            self.assertLess(green, 100)


class PointingTests(unittest.TestCase):
    BODY = (0.4, 0.1, 0.6, 1.0)

    def test_hand_side_and_height_are_read_against_the_body(self) -> None:
        self.assertEqual(pointing_side((0.35, 0.4), self.BODY), "left")
        self.assertEqual(pointing_side((0.65, 0.4), self.BODY), "right")
        self.assertIsNone(pointing_side((0.51, 0.4), self.BODY))
        self.assertIsNone(pointing_side(None, self.BODY))
        self.assertTrue(hand_raised((0.35, 0.4), self.BODY))
        self.assertFalse(hand_raised((0.35, 0.9), self.BODY))
        self.assertFalse(hand_raised((0.35, 0.4), None))

    def test_rendered_gestures_choose_the_start_and_mirror_the_rest(self) -> None:
        # All hands on the left (Dante's plates): start left, mirror only step 1.
        paths = block_lesson(["left", "left", "left"])
        self.assertEqual([path["rest"][0] for path in paths], [SPOTS[0], SPOTS[1], SPOTS[1]])
        self.assertEqual([path["mirror"] for path in paths], [True, False, False])
        # Gestures that suit a right start: start right, walk in from the right edge, no mirroring.
        paths = block_lesson(["left", "right", "right"])
        self.assertEqual([path["rest"][0] for path in paths], [SPOTS[1], SPOTS[0], SPOTS[0]])
        self.assertGreater(paths[0]["enter"][0], 1)
        self.assertFalse(any(path["mirror"] for path in paths))
        # Unclear gestures keep the plan and are never mirrored.
        paths = block_lesson([None, None])
        self.assertEqual([path["rest"][0] for path in paths], [SPOTS[0], SPOTS[1]])
        self.assertFalse(any(path["mirror"] for path in paths))
        # There is always exactly one crossing.
        for sides in (["left"] * 4, ["right"] * 4, ["left", "right", "left", "right"]):
            rests = [path["rest"][0] for path in block_lesson(sides)]
            self.assertEqual(sum(a != b for a, b in zip(rests, rests[1:])), 1)

    def test_mirroring_is_switchable(self) -> None:
        with patch("expressive_avatars.staging.ALLOW_MIRROR", False):
            self.assertFalse(any(path["mirror"] for path in block_lesson(["left", "left", "left"])))
        graph, _ = keyed_filter({**walk_paths(1)[0], "mirror": True})
        self.assertTrue(graph.startswith("[0:v]hflip,tpad="))

    def test_text_follows_the_hand_even_when_one_side_is_roomier(self) -> None:
        avatar = (1183, 504, 1705, 1080)
        hand = (1250 / 1920, 0.75)
        left, _top = clear_text_origin(avatar, hand, 450, 116, raised=True)
        self.assertEqual(left, 1183 - 80 - 450)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are needed to render")
    def test_lesson_is_reblocked_from_the_rendered_gestures(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            plates = [folder / "plate-1.mp4", folder / "plate-2.mp4"]
            for plate in plates:
                _green_plate(plate, seconds=0.5, hand=True)
            # Both hands on the left of the body, as in Dante's plates.
            tips = {plates[0]: (0.35, 0.4), plates[1]: (0.35, 0.4)}
            steps = [
                {"index": 1, "text": "momentum is mass times velocity", "path": path}
                for path in walk_paths(2)
            ]
            steps[1] = {**steps[1], "index": 2, "text": "force changes momentum"}
            result = assemble_lesson(
                plates,
                steps,
                folder / "lesson.mp4",
                fingertip_at=lambda plate, work: tips[plate],
                silhouette_at=lambda plate, work: self.BODY,
            )
            # Once step 1 has arrived, its mirrored blue hand is on the body's right (frame x ~647),
            # not where the unmirrored hand would be (x ~197). See plate_box for the mapping.
            frame = _frame(folder / "lesson.mp4", 2.2, folder / "rest.png")
            red, green, blue = frame.getpixel((647, 802))
            self.assertGreater(blue, 150)
            self.assertLess(red, 100)
            self.assertLess(frame.getpixel((197, 802))[2], 100)
        first, second = result["placed"]
        # Step 1 is taught from the left, so its plate is mirrored to point right at its line.
        self.assertEqual(first["path"]["rest"][0], SPOTS[0])
        self.assertTrue(first["mirrored"])
        self.assertEqual((first["rendered_pointing"], first["pointing"]), ("left", "right"))
        self.assertGreater(first["text_box"][0], first["avatar"][2])
        # Step 2 crosses to the right and points left at its line as rendered.
        self.assertEqual(second["path"]["rest"][0], SPOTS[1])
        self.assertFalse(second["mirrored"])
        self.assertGreater(second["walk_seconds"], 2)
        self.assertLess(second["text_box"][2], second["avatar"][0])
        for placed in result["placed"]:
            self.assertTrue(placed["raised"])
            # The line sits within the face-to-chest band of the body beside it.
            _left, body_top, _right, body_bottom = placed["avatar"]
            span = body_bottom - body_top
            text_middle = (placed["text_box"][1] + placed["text_box"][3]) / 2
            self.assertGreaterEqual(text_middle, body_top + 0.12 * span - 1)
            self.assertLessEqual(text_middle, body_top + 0.4 * span + 1)


class GestureTests(unittest.TestCase):
    # Plate 3 of the first walking generation: the arm points left early on, then the
    # hand rests in front of the shirt just right of center for the rest of the clip.
    PLATE_3_TIP = (0.484, 0.51)
    PLATE_3_BODY = (0.256, 0.028, 0.644, 1.0)
    PLATE_3_REACH = (0.161, 0.017)

    def test_hand_in_front_of_the_shirt_is_not_a_point(self) -> None:
        self.assertIsNone(pointing_side(self.PLATE_3_TIP, self.PLATE_3_BODY))

    def test_arm_reach_decides_over_the_fingertip(self) -> None:
        self.assertEqual(gesture_side(self.PLATE_3_REACH, self.PLATE_3_TIP, self.PLATE_3_BODY), "left")
        self.assertEqual(gesture_side((0.01, 0.12), (0.2, 0.5), self.PLATE_3_BODY), "right")
        # No clear reach: fall back to a fingertip well outside the torso, else unknown.
        self.assertEqual(gesture_side((0.04, 0.03), (0.30, 0.5), self.PLATE_3_BODY), "left")
        self.assertIsNone(gesture_side((0.04, 0.03), self.PLATE_3_TIP, self.PLATE_3_BODY))
        self.assertIsNone(reach_side((0.12, 0.10)))

    def test_first_walking_generation_is_blocked_correctly(self) -> None:
        # Measured reaches for its three plates: all point to screen-left.
        sides = [reach_side(reach) for reach in ((0.134, 0.017), (0.136, 0.008), self.PLATE_3_REACH)]
        self.assertEqual(sides, ["left", "left", "left"])
        paths = block_lesson(sides)
        self.assertEqual([path["rest"][0] for path in paths], [SPOTS[0], SPOTS[1], SPOTS[1]])
        self.assertEqual([path["mirror"] for path in paths], [True, False, False])

    def test_text_goes_where_the_gesture_points(self) -> None:
        avatar = (1138, 508, 1705, 1080)
        hand = (1500 / 1920, 0.5)  # Right of the body's middle, but the arm reaches left.
        left, _ = clear_text_origin(avatar, hand, 400, 116, hand_side="left")
        self.assertLess(left + 400, 1138)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg and ffprobe are needed to render")
    def test_reach_sees_an_arm_that_points_for_part_of_the_clip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            plate = Path(directory) / "plate.mp4"
            # Red body with a head; for the first half second a red arm sticks out to the left.
            video = (
                "color=c=0x00FF00:s=640x360:d=2,"
                "drawbox=x=256:y=60:w=128:h=300:color=red:t=fill,"
                "drawbox=x=290:y=5:w=60:h=55:color=red:t=fill,"
                "drawbox=x=120:y=180:w=136:h=24:color=red:t=fill:enable='lt(t,0.5)'"
            )
            subprocess.run(
                ["ffmpeg", "-y", "-f", "lavfi", "-i", video, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(plate)],
                check=True,
                capture_output=True,
            )
            reach = detect_reach(plate, Path(directory))
        self.assertIsNotNone(reach)
        self.assertAlmostEqual(reach[0], 136 / 640, delta=0.02)
        self.assertLess(reach[1], 0.02)
        self.assertEqual(reach_side(reach), "left")


class WalkHookupTests(unittest.TestCase):
    def test_sample_lesson_walks_without_being_asked(self) -> None:
        class Client:
            def create_plate(self, **kwargs):
                self.motion = kwargs["motion_prompt"]
                return {"id": "plate-1", "status": "waiting"}

        client = Client()
        with tempfile.TemporaryDirectory() as directory:
            settings = WebTests()._settings(Path(directory))
            self.assertEqual(settings.walk, "always")
            http = create_app(settings, identifier=object(), client=client).test_client()
            # The page's "Use sample lesson" text: no mention of walking, no walk action.
            http.post("/api/generate", json={"script_text": SAMPLE_PROMPT, "original_prompt": SAMPLE_PROMPT})
            steps = json.loads((Path(directory) / "review.json").read_text())["steps"]
        self.assertEqual([step["path"] for step in steps], walk_paths(3))
        self.assertIn("toward the left side of the frame", client.motion)

    def test_never_keeps_the_stationary_video(self) -> None:
        class Client:
            def create_plate(self, **kwargs):
                return {"id": "plate-1", "status": "waiting"}

        with tempfile.TemporaryDirectory() as directory:
            settings = replace(WebTests()._settings(Path(directory)), walk="never")
            http = create_app(settings, identifier=object(), client=Client()).test_client()
            payload = {"script_text": SAMPLE_PROMPT, "actions": [{"label": "walk"}]}
            http.post("/api/generate", json=payload)
            steps = json.loads((Path(directory) / "review.json").read_text())["steps"]
        self.assertTrue(all("path" not in step for step in steps))

    def test_generate_stages_a_walk_when_the_review_asked_for_one(self) -> None:
        class Client:
            def create_plate(self, **kwargs):
                return {"id": "plate-1", "status": "waiting"}

        with tempfile.TemporaryDirectory() as directory:
            settings = replace(WebTests()._settings(Path(directory)), walk="auto")
            http = create_app(settings, identifier=object(), client=Client()).test_client()
            payload = {"script_text": "Step 1: momentum.", "original_prompt": "Walk over. Step 1: momentum."}
            http.post("/api/generate", json=payload)
            still = json.loads((Path(directory) / "review.json").read_text())["steps"][0]
            self.assertNotIn("path", still)
            http.post("/api/generate", json={**payload, "actions": [{"label": "walk"}]})
            walking = json.loads((Path(directory) / "review.json").read_text())["steps"][0]
            self.assertEqual(walking["path"], walk_paths(1)[0])


if __name__ == "__main__":
    unittest.main()
