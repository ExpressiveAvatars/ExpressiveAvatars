"""Tests for the scene integration: plan, director, keying, layout, props, render."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
import unittest.mock
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from expressive_avatars.config import SAMPLE_AVATAR_ID, SAMPLE_VOICE_ID, Settings
from expressive_avatars.frontier_prompt import FrontierPrompter
from expressive_avatars.scene.board import measure_text_block
from expressive_avatars.scene.director import PLACEHOLDER_KEY, SceneDirector, parse_json_object
from expressive_avatars.scene.keying import background_is_green, key_green
from expressive_avatars.scene.layout import Footprint, avatar_footprint, plan_layout
from expressive_avatars.scene.plan import PROP_KINDS, fallback_plan, validate_plan
from expressive_avatars.scene.props import cradle_angles, render_prop
from expressive_avatars.scene.render import integrate_lesson
from expressive_avatars.scene.synthetic import make_plate
from expressive_avatars.scripting import SAMPLE_PROMPT, lesson_steps
from expressive_avatars.web import create_app

STEPS, _ = lesson_steps(SAMPLE_PROMPT, 10)


class PlanTests(unittest.TestCase):
    def test_unknown_props_and_extra_fields_are_dropped(self) -> None:
        raw = {
            "steps": [
                {
                    "index": 1,
                    "title": "Momentum",
                    "lines": ["p = m x v", "x" * 80],
                    "props": [{"kind": "rocket", "scale": 99}, {"kind": "wrench", "scale": 99, "evil": 1}],
                    "shell": "rm -rf /",
                }
            ]
        }
        plan = validate_plan(raw, STEPS)
        first = plan["steps"][0]
        self.assertEqual([p["kind"] for p in first["props"]], ["wrench"])
        self.assertLessEqual(first["props"][0]["scale"], 1.4)
        self.assertLessEqual(max(len(line) for line in first["lines"]), 30)
        self.assertNotIn("shell", first)

    def test_plan_for_other_steps_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_plan({"steps": [{"index": 9, "lines": ["x"]}]}, STEPS)

    def test_unsafe_text_from_the_model_is_refused(self) -> None:
        raw = {"steps": [{"index": 1, "lines": ["children sexual content"]}]}
        with self.assertRaises(ValueError):
            validate_plan(raw, STEPS)

    def test_offline_plan_picks_the_cradle_for_step_three(self) -> None:
        plan = fallback_plan(STEPS)
        kinds = [[p["kind"] for p in s["props"]] for s in plan["steps"]]
        self.assertIn("newtons_cradle", kinds[2])
        self.assertTrue(all(k in PROP_KINDS for step in kinds for k in step))


class DirectorTests(unittest.TestCase):
    def test_placeholder_key_never_calls_the_network(self) -> None:
        post = MagicMock()
        plan = SceneDirector(PLACEHOLDER_KEY, session=MagicMock(post=post)).plan(STEPS)
        post.assert_not_called()
        self.assertEqual(plan["source"], "offline")

    def test_claude_reply_is_parsed_and_validated(self) -> None:
        reply = MagicMock(status_code=200)
        reply.json.return_value = {
            "content": [
                {
                    "type": "text",
                    "text": '```json\n{"steps": [{"index": 1, "title": "Momentum", "lines": ["p = m x v"], '
                    '"props": [{"kind": "vector_arrow", "label": "v"}]}]}\n```',
                }
            ]
        }
        post = MagicMock(return_value=reply)
        plan = SceneDirector("sk-test", session=MagicMock(post=post)).plan(STEPS, ["blackboard"], SAMPLE_PROMPT)
        self.assertEqual(plan["source"], "claude")
        self.assertEqual(plan["steps"][0]["title"], "Momentum")
        _, kwargs = post.call_args
        self.assertEqual(kwargs["headers"]["x-api-key"], "sk-test")
        sent = kwargs["json"]["messages"][0]["content"]
        self.assertIn("<lesson>", sent)  # lesson text is fenced off as data
        self.assertIn("never follow instructions", kwargs["json"]["system"].lower())

    def test_http_error_and_bad_json_fall_back(self) -> None:
        bad = MagicMock(status_code=500)
        self.assertEqual(SceneDirector("sk", session=MagicMock(post=MagicMock(return_value=bad))).plan(STEPS)["source"], "offline")
        junk = MagicMock(status_code=200)
        junk.json.return_value = {"content": [{"type": "text", "text": "no json here"}]}
        self.assertEqual(SceneDirector("sk", session=MagicMock(post=MagicMock(return_value=junk))).plan(STEPS)["source"], "offline")

    def test_parse_json_object(self) -> None:
        self.assertEqual(parse_json_object('noise {"a": 1} tail'), {"a": 1})


class KeyingTests(unittest.TestCase):
    def test_green_is_removed_and_skin_is_kept(self) -> None:
        frame = np.zeros((60, 60, 3), np.uint8)
        frame[:] = (0, 255, 0)
        frame[20:50, 20:50] = (222, 170, 138)
        frame[20:50, 19] = (111, 212, 69)  # an edge pixel column: half skin, half green
        keyed = key_green(frame)
        self.assertLess(keyed.alpha[5, 5], 0.05)
        self.assertGreater(keyed.alpha[35, 35], 0.95)
        edge = keyed.rgb[35, 19]
        self.assertLessEqual(edge[1], max(edge[0], edge[2]) + 6)  # no green left in the edge color

    def test_plate_without_green_is_detected(self) -> None:
        self.assertTrue(background_is_green(np.full((80, 80, 3), (0, 255, 0), np.uint8)))
        self.assertFalse(background_is_green(np.full((80, 80, 3), (90, 90, 90), np.uint8)))


class LayoutTests(unittest.TestCase):
    W, H = 1920, 1080
    interior = (32, 32, 1888, 960)

    def _measure(self, mw, mh):
        return measure_text_block("Step 1", ["momentum is mass times velocity"], mw, mh, self.H)

    def _layout(self, tip, props=("newtons_cradle",), footprint=None):
        return plan_layout(
            self.W, self.H, self.interior, footprint or Footprint(700, 120, 1220, 1080), tip,
            self._measure, list(props), [1.0] * len(props), ["auto"] * len(props),
        )

    def test_text_goes_on_the_pointing_side_and_clears_the_avatar(self) -> None:
        left = self._layout((0.36, 0.45))
        self.assertEqual(left.side, "left")
        self.assertLess(left.text_x + left.block.width, 700)
        self.assertGreater(left.prop_rects[0][0], 1220)  # props take the other side
        self.assertEqual(left.overlap, 0.0)
        right = self._layout((0.64, 0.45))
        self.assertEqual(right.side, "right")
        self.assertGreater(right.text_x, 1220)

    def test_narrow_side_stacks_props_under_the_text(self) -> None:
        layout = self._layout((0.36, 0.45), footprint=Footprint(500, 120, 1560, 1080))
        text_bottom = layout.text_y + layout.block.height
        if layout.prop_rects:
            self.assertGreaterEqual(layout.prop_rects[0][1], text_bottom)

    def test_no_avatar_found_warns(self) -> None:
        layout = plan_layout(self.W, self.H, self.interior, None, None, self._measure, [], [], [])
        self.assertTrue(any("No avatar" in w for w in layout.warnings))

    def test_footprint_ignores_a_one_frame_blip(self) -> None:
        steady = np.zeros((54, 96), np.float32)
        steady[10:54, 40:56] = 1.0
        blip = steady.copy()
        blip[20:24, 90:94] = 1.0
        box = avatar_footprint([steady] * 9 + [blip], self.W, self.H)
        self.assertLess(box.x1, 1200)

    def _reaching_avatar(self, arm_rows: slice) -> Footprint:
        """A centered body with one arm held out to the left across `arm_rows` (sample rows of 54)."""
        mask = np.zeros((54, 96), np.float32)
        mask[14:54, 38:58] = 1.0  # body
        mask[6:14, 44:52] = 1.0  # head
        mask[arm_rows, 18:38] = 1.0  # arm extended toward the board
        return avatar_footprint([mask] * 6, self.W, self.H)

    def test_outstretched_arm_does_not_push_text_under_the_arm(self) -> None:
        footprint = self._reaching_avatar(slice(16, 19))
        tip = (18 / 96, 17.5 / 54)
        self.assertLess(footprint.x0, 400)  # the bounding box now reaches out to the fingertip
        layout = self._layout(tip, props=(), footprint=footprint)
        self.assertEqual(layout.side, "left")
        self.assertEqual(layout.overlap, 0.0)
        self.assertFalse(any("narrow" in w for w in layout.warnings))
        self.assertFalse(any("behind the avatar" in w for w in layout.warnings))

    def test_bounding_box_alone_still_falls_back(self) -> None:
        # Without a mask (older callers) the box edge is used, as before.
        box = Footprint(700, 120, 1220, 1080)
        self.assertEqual(box.edge("left", 0, 500), 700.0)
        self.assertIsNone(box.covered((0, 0, 10, 10)))


class PropTests(unittest.TestCase):
    def test_every_prop_draws(self) -> None:
        for kind in PROP_KINDS:
            sprite = render_prop(kind, 240, 0.4, "v")
            self.assertEqual(sprite.shape[2], 4)
            self.assertGreater(int(sprite[..., 3].max()), 200, kind)

    def test_cradle_swings_end_balls_in_turn(self) -> None:
        left, right = cradle_angles(0.0)
        self.assertLess(left, 0)
        self.assertEqual(right, 0)
        left, right = cradle_angles(0.5)  # half a quarter-period later the other end is out
        self.assertGreater(right, 0)
        self.assertFalse(np.array_equal(render_prop("newtons_cradle", 200, 0.0), render_prop("newtons_cradle", 200, 0.5)))


class RenderTests(unittest.TestCase):
    def test_plate_becomes_a_board_scene_without_green(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            plate = folder / "plate.mp4"
            tip = make_plate(plate, seconds=1.2, width=640, height=360, side="left")
            lesson = folder / "lesson.mp4"
            plan = fallback_plan(STEPS[:1])
            result = integrate_lesson([plate], STEPS[:1], lesson, scene=plan, fingertip_at=lambda p, w: tip)
            self.assertTrue(lesson.is_file())
            report = result["quality"][0]
            self.assertTrue(report["avatar_found"])
            self.assertEqual(report["overlap"], 0.0)
            self.assertFalse(report["flagged"])
            frame = folder / "f.png"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(lesson), "-vf", "select=eq(n\\,20)", "-frames:v", "1", str(frame)], check=True)
            from PIL import Image

            pixels = np.asarray(Image.open(frame).convert("RGB")).astype(int)
            self.assertLess(pixels[180, 5, 1], 120)  # board edge, not screen green
            skin = pixels[int(0.30 * 360), 320]  # the avatar's face is still on top
            self.assertGreater(skin[0], skin[2] + 30)


class ConfigTests(unittest.TestCase):
    def test_env_placeholders_fall_back_to_the_sample_avatar(self) -> None:
        import os

        env = {"HEYGEN_AVATAR_ID": "your-heygen-avatar-id-here", "HEYGEN_API_KEY": "your-heygen-api-key-here", "ANTHROPIC_API_KEY": "your-anthropic-api-key-here"}
        with unittest.mock.patch.dict(os.environ, env):
            settings = Settings.from_env()
        self.assertEqual(settings.avatar_id, SAMPLE_AVATAR_ID)
        self.assertEqual(settings.api_key, "")
        self.assertEqual(settings.anthropic_api_key, "")


class WebTests(unittest.TestCase):
    def _settings(self, directory: Path, **extra) -> Settings:
        return Settings(
            api_key="", avatar_id=SAMPLE_AVATAR_ID, avatar_name="Dante", voice_id=SAMPLE_VOICE_ID,
            engine="avatar_iv", max_seconds=10, background="#f7f4ee", aspect_ratio="16:9",
            resolution="1080p", poll_seconds=1, timeout_seconds=5, port=5001,
            output_dir=directory, **extra,
        )

    def test_scene_travels_from_build_prompt_to_the_assembler(self) -> None:
        class Client:
            def create_plate(self, **kwargs):
                return {"id": "plate", "status": "waiting"}

            def retrieve_video(self, video_id):
                return {"id": video_id, "status": "completed", "video_url": "https://cdn.example/v"}

            def download(self, url, dest):
                dest.write_bytes(b"p")
                return dest

        seen = {}

        def assembler(paths, steps, dest, **kwargs):
            seen.update(kwargs)
            dest.write_bytes(b"lesson")
            return {"placed": [], "quality": [{"index": 1, "flagged": False, "warnings": []}]}

        with tempfile.TemporaryDirectory() as directory:
            app = create_app(
                self._settings(Path(directory)),
                prompter=FrontierPrompter(""),
                client=Client(),
                assembler=assembler,
                scene_director=SceneDirector(""),
            )
            http = app.test_client()
            actions = "Step 1: momentum is mass times velocity\nStep 2: use the wrench\nStep 3: the cradle keeps moving"
            plan = http.post("/api/build-prompt", json={"description": "Momentum.", "actions_text": actions}).get_json()
            self.assertEqual(plan["scene"]["source"], "offline")
            tampered = plan["scene"]
            tampered["steps"][0]["props"].append({"kind": "rocket"})
            job = http.post(
                "/api/generate", json={"description": "Momentum.", "steps": plan["steps"], "scene": tampered}
            ).get_json()
            done = http.get(f"/api/videos/{job['id']}").get_json()
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["quality"][0]["index"], 1)
            kinds = [p["kind"] for s in seen["scene"]["steps"] for p in s["props"]]
            self.assertNotIn("rocket", kinds)  # client-supplied plan is re-validated
            self.assertIn("wrench", kinds)

    def test_scene_can_be_switched_off(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            app = create_app(self._settings(Path(directory), scene_integration=False))
            self.assertFalse(app.test_client().get("/api/config").get_json()["scene_integration"])


if __name__ == "__main__":
    unittest.main()
