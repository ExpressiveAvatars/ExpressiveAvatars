"""Tests for the GPT-6 Luna 3-stage prompt pipeline, web app, and HeyGen client."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from expressive_avatars.blackboard import draw_blackboard
from expressive_avatars.composite import assemble_lesson, pointing_tip, text_origin
from expressive_avatars.config import SAMPLE_AVATAR_ID, SAMPLE_VOICE_ID, Settings
from expressive_avatars.frontier_prompt import FrontierPrompter, OpenAIPromptError
from expressive_avatars.heygen_client import PLATE_GREEN, HeyGenClient, HeyGenError
from expressive_avatars.scripting import (
    DEFAULT_POINT_MOTION,
    SAMPLE_PROMPT,
    PromptRejected,
    clip_script,
    lesson_steps,
    normalize_steps,
    speak_equation,
)
from expressive_avatars.web import create_app


class FakeOpenAIClient:
    """In-memory stub for openai.OpenAI().responses.create."""

    def __init__(self, payloads: list[dict]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict] = []
        self.responses = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        payload = self._payloads.pop(0)
        return SimpleNamespace(output_text=json.dumps(payload))


class FrontierPromptTests(unittest.TestCase):
    def test_three_stage_pipeline_calls_gpt_6_luna_with_strict_schema(self) -> None:
        client = FakeOpenAIClient(
            [
                {
                    "description": (
                        "An intuitive 3-part lesson introducing momentum as mass times velocity, "
                        "how net force changes momentum, and conservation in a Newton's cradle."
                    )
                },
                {
                    "actions": [
                        {
                            "step": 1,
                            "board_text": "p = m * v",
                            "pointing_action": "the momentum equation on the board",
                        },
                        {
                            "step": 2,
                            "board_text": "F changes p",
                            "pointing_action": "how force alters momentum over time",
                        },
                    ]
                },
                {
                    "title": "Momentum in Physics",
                    "video_prompt": "Present an energetic physics mini-lesson pointing cleanly to two board steps.",
                    "steps": [
                        {
                            "index": 1,
                            "board": "Step 1: p = m * v",
                            "speech": "Momentum is mass times velocity.",
                            "motion": f"{DEFAULT_POINT_MOTION} Smile warmly while introducing step one.",
                        },
                        {
                            "index": 2,
                            "board": "Step 2: F changes p",
                            "speech": "Force changes momentum over time.",
                            "motion": f"{DEFAULT_POINT_MOTION} Emphasize force with steady eye contact.",
                        },
                    ],
                },
            ]
        )
        prompter = FrontierPrompter("test-openai-key", model="gpt-6-luna", client=client)

        expanded = prompter.expand_description("momentum in physics")
        self.assertEqual(expanded["model"], "gpt-6-luna")
        self.assertIn("mass times velocity", expanded["description"])

        suggested = prompter.suggest_actions(expanded["description"])
        self.assertEqual(len(suggested["suggested_steps"]), 2)
        self.assertIn("Step 1: p = m * v", suggested["actions_text"])

        plan = prompter.build_video_prompt(expanded["description"], suggested["actions_text"], max_seconds=10)
        self.assertEqual(plan["title"], "Momentum in Physics")
        self.assertEqual(len(plan["steps"]), 2)
        self.assertEqual(plan["overlay_text"], ["Step 1: p = m * v", "Step 2: F changes p"])
        self.assertIn("Momentum is mass times velocity.", plan["script_text"])
        self.assertFalse(plan["clipped"])

        for call in client.calls:
            self.assertEqual(call["model"], "gpt-6-luna")
            fmt = call["text"]["format"]
            self.assertEqual(fmt["type"], "json_schema")
            self.assertTrue(fmt["strict"])
            self.assertFalse(fmt["schema"]["additionalProperties"])

    def test_missing_openai_key_raises_without_network(self) -> None:
        prompter = FrontierPrompter("", model="gpt-6-luna")
        with self.assertRaises(OpenAIPromptError):
            prompter.expand_description("momentum")

    def test_blocked_and_empty_inputs_are_rejected(self) -> None:
        prompter = FrontierPrompter("key", client=FakeOpenAIClient([]))
        with self.assertRaises(PromptRejected):
            prompter.expand_description("a sexual scene with a child")
        with self.assertRaises(ValueError):
            prompter.expand_description("   ")
        with self.assertRaises(ValueError):
            prompter.suggest_actions("   ")
        with self.assertRaises(ValueError):
            prompter.build_video_prompt("Valid description", "   ")


class ScriptingTests(unittest.TestCase):
    def test_lesson_steps_extracts_three_steps(self) -> None:
        steps, clipped = lesson_steps(SAMPLE_PROMPT, 10)
        self.assertFalse(clipped)
        self.assertEqual(len(steps), 3)
        self.assertEqual(
            [step["board"] for step in steps],
            [
                "Step 1: momentum is mass times velocity",
                "Step 2: force changes momentum",
                "Step 3: the cradle keeps moving",
            ],
        )

    def test_normalize_steps_preserves_custom_board_and_motion_while_clipping(self) -> None:
        raw = [
            {
                "index": 1,
                "board": "Step 1: p = m v",
                "speech": " ".join(f"w{i}" for i in range(15)),
                "motion": "Custom chest point 1.",
            },
            {
                "index": 2,
                "board": "Step 2: F = ma",
                "speech": " ".join(f"x{i}" for i in range(15)),
                "motion": "Custom chest point 2.",
            },
        ]
        steps, clipped = normalize_steps(raw, max_seconds=10)
        self.assertTrue(clipped)
        self.assertEqual(steps[0]["board"], "Step 1: p = m v")
        self.assertEqual(steps[0]["motion"], "Custom chest point 1.")
        self.assertEqual(steps[1]["motion"], "Custom chest point 2.")
        total_words = sum(len(step["speech"].rstrip(".").split()) for step in steps)
        self.assertLessEqual(total_words, 20)

    def test_equation_is_spoken_letter_by_letter(self) -> None:
        self.assertEqual(speak_equation("F = ma"), "F equals m a")

    def test_script_is_clipped_to_about_ten_seconds(self) -> None:
        words = " ".join(f"word{index}" for index in range(40))
        clipped, did_clip = clip_script(words, 10)
        self.assertTrue(did_clip)
        self.assertEqual(len(clipped.rstrip(".").split()), 20)
        short, unchanged = clip_script("Momentum is mass times velocity.", 10)
        self.assertFalse(unchanged)
        self.assertEqual(short, "Momentum is mass times velocity.")


class HeyGenTests(unittest.TestCase):
    def test_create_video_payload(self) -> None:
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            request.return_value.status_code = 201
            request.return_value.json.return_value = {"video_id": "v_1", "status": "waiting"}
            video = HeyGenClient("test-key").create_video(
                script_text="Hello there.",
                avatar_id=SAMPLE_AVATAR_ID,
                voice_id=SAMPLE_VOICE_ID,
                background="#f7f4ee",
                title="Momentum",
            )
        self.assertEqual(video["id"], "v_1")
        _, kwargs = request.call_args
        self.assertEqual(kwargs["headers"]["x-api-key"], "test-key")
        self.assertNotIn("Authorization", kwargs["headers"])
        payload = kwargs["json"]
        self.assertEqual(payload["type"], "avatar")
        self.assertEqual(payload["avatar_id"], SAMPLE_AVATAR_ID)
        self.assertEqual(payload["script"], "Hello there.")
        self.assertEqual(payload["voice_id"], SAMPLE_VOICE_ID)
        self.assertEqual(payload["background"], {"type": "color", "value": "#f7f4ee"})
        self.assertEqual(payload["engine"], {"type": "avatar_iv"})
        self.assertEqual(payload["fit"], "contain")
        self.assertNotIn("motion_prompt", payload)

    def test_lesson_is_three_scenes_on_one_blackboard(self) -> None:
        steps, clipped = lesson_steps(SAMPLE_PROMPT, 10)
        self.assertFalse(clipped)
        self.assertEqual(len(steps), 3)
        image = draw_blackboard(steps)
        self.assertTrue(image.startswith(b"\x89PNG"))
        with patch("expressive_avatars.heygen_client.requests.post") as post:
            post.return_value.status_code = 200
            post.return_value.json.return_value = {"data": {"asset_id": "asset-1"}}
            asset_id = HeyGenClient("test-key").upload_image(image)
        self.assertEqual(asset_id, "asset-1")
        self.assertEqual(post.call_args.kwargs["files"]["file"][0], "blackboard.png")
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            request.return_value.status_code = 201
            request.return_value.json.return_value = {"video_id": "v_board", "status": "waiting"}
            video = HeyGenClient("test-key").create_lesson(
                steps=steps,
                avatar_id=SAMPLE_AVATAR_ID,
                voice_id=SAMPLE_VOICE_ID,
                asset_id=asset_id,
                title="Three steps",
            )
        self.assertEqual(video["id"], "v_board")
        payload = request.call_args.kwargs["json"]
        self.assertEqual(payload["type"], "studio")
        self.assertEqual(len(payload["scenes"]), 3)
        for scene in payload["scenes"]:
            scene_input = scene["input"]
            self.assertEqual(scene["type"], "avatar_video")
            self.assertEqual(scene_input["engine"], {"type": "avatar_iv"})
            self.assertEqual(scene_input["expressiveness"], "low")
            self.assertIn("close to your chest", scene_input["motion_prompt"])
            self.assertTrue(scene_input["remove_background"])
            self.assertEqual(scene_input["background"]["source"]["asset_id"], "asset-1")

    def test_plate_is_a_green_screen(self) -> None:
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            request.return_value.status_code = 201
            request.return_value.json.return_value = {"video_id": "plate-1", "status": "waiting"}
            video = HeyGenClient("test-key").create_plate(
                script_text="Step 1. Momentum.",
                avatar_id=SAMPLE_AVATAR_ID,
                voice_id=SAMPLE_VOICE_ID,
                title="Step 1",
                motion_prompt="Point with a small gesture.",
            )
        self.assertEqual(video["id"], "plate-1")
        payload = request.call_args.kwargs["json"]
        self.assertEqual(payload["type"], "avatar")
        self.assertEqual(payload["background"], {"type": "color", "value": PLATE_GREEN})
        self.assertTrue(payload["remove_background"])
        self.assertEqual(payload["expressiveness"], "low")
        self.assertEqual(payload["script"], "Step 1. Momentum.")

    def test_text_sits_beside_the_fingertip(self) -> None:
        left, top = text_origin((0.70, 0.45), 400, 120)
        self.assertLess(left + 400, int(0.70 * 1920))
        self.assertGreater(top, 36)
        fallback_left, _fallback_top = text_origin(None, 400, 120)
        self.assertEqual(fallback_left, 72)

    def test_raised_hand_is_the_point(self) -> None:
        tip = pointing_tip([(0.55, 0.92), (0.41, 0.50), (0.37, 0.58), (0.50, 0.84)])
        self.assertIsNotNone(tip)
        self.assertLess(tip[1], 0.65)
        self.assertGreater(tip[0], 0.3)

    @unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg is not installed in this environment")
    def test_green_plate_is_keyed_onto_the_board(self) -> None:
        import subprocess

        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            plate = folder / "plate.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=0x00FF00:s=320x180:d=1",
                    "-f",
                    "lavfi",
                    "-i",
                    "anullsrc=r=44100:cl=mono",
                    "-shortest",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    str(plate),
                ],
                check=True,
                capture_output=True,
            )
            lesson = folder / "lesson.mp4"
            assemble_lesson(
                [plate],
                [{"index": 1, "text": "momentum"}],
                lesson,
                fingertip_at=lambda path, work: (0.7, 0.4),
            )
            self.assertTrue(lesson.is_file())
            frame = folder / "frame.png"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(lesson), "-frames:v", "1", str(frame)],
                check=True,
                capture_output=True,
            )
            from PIL import Image

            pixel = Image.open(frame).convert("RGB").getpixel((8, 8))
            self.assertLess(pixel[1], 80)

    def test_retrieve_unwraps_data(self) -> None:
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            request.return_value.status_code = 200
            request.return_value.json.return_value = {
                "data": {"id": "v_1", "status": "completed", "video_url": "https://cdn.example/video"}
            }
            video = HeyGenClient("test-key").retrieve_video("v_1")
        self.assertEqual(video["id"], "v_1")
        self.assertEqual(video["video_url"], "https://cdn.example/video")

    def test_api_error_is_raised(self) -> None:
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            request.return_value.status_code = 401
            request.return_value.json.return_value = {
                "error": {"code": "unauthorized", "message": "Invalid or expired API key."}
            }
            with self.assertRaises(HeyGenError) as caught:
                HeyGenClient("bad").retrieve_video("missing")
        self.assertIn("Invalid or expired API key.", str(caught.exception))
        self.assertIn("unauthorized", str(caught.exception))

    def test_missing_key_does_not_call_the_network(self) -> None:
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            with self.assertRaises(HeyGenError):
                HeyGenClient("").create_video(
                    script_text="Hello",
                    avatar_id=SAMPLE_AVATAR_ID,
                    title="Lesson",
                )
        request.assert_not_called()

    def test_download_does_not_send_the_api_key(self) -> None:
        with patch("expressive_avatars.heygen_client.requests.get") as get:
            get.return_value.__enter__.return_value.status_code = 200
            get.return_value.__enter__.return_value.iter_content.return_value = [b"mp4"]
            with tempfile.TemporaryDirectory() as directory:
                HeyGenClient("secret").download("https://cdn.example/video", Path(directory) / "clip.mp4")
        _, kwargs = get.call_args
        self.assertNotIn("headers", kwargs)


class WebTests(unittest.TestCase):
    def _settings(self, directory: Path) -> Settings:
        return Settings(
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
            openai_api_key="test-openai-key",
            openai_model="gpt-6-luna",
            openai_reasoning_effort="low",
            port=5000,
            output_dir=directory,
        )

    def test_three_stage_flow_and_generate_round_trip(self) -> None:
        openai_stub = FakeOpenAIClient(
            [
                {"description": "Detailed physics momentum lesson."},
                {
                    "actions": [
                        {"step": 1, "board_text": "p = m * v", "pointing_action": "the momentum formula"}
                    ]
                },
                {
                    "title": "Momentum Lesson",
                    "video_prompt": "Teach momentum concisely while pointing at step 1.",
                    "steps": [
                        {
                            "index": 1,
                            "board": "Step 1: p = m * v",
                            "speech": "Momentum equals mass times velocity.",
                            "motion": f"{DEFAULT_POINT_MOTION} Keep a warm teaching expression.",
                        }
                    ],
                },
            ]
        )
        prompter = FrontierPrompter("test-openai-key", model="gpt-6-luna", client=openai_stub)

        class Client:
            def __init__(self) -> None:
                self.calls = []
                self.created = None

            def create_plate(self, **kwargs):
                self.calls.append(kwargs)
                self.created = dict(kwargs)
                return {"id": f"plate-{len(self.calls)}", "status": "waiting"}

            def retrieve_video(self, video_id: str) -> dict:
                return {"id": video_id, "status": "completed", "video_url": "https://cdn.example/v"}

            def download(self, url: str, dest: Path) -> Path:
                dest.write_bytes(b"plate")
                return dest

        with tempfile.TemporaryDirectory() as directory:
            client = Client()

            def assembler(paths, steps, dest, **kwargs):
                dest.write_bytes(b"lesson")
                return {"placed": []}

            app = create_app(
                self._settings(Path(directory)),
                prompter=prompter,
                client=client,
                assembler=assembler,
            )
            http = app.test_client()

            page = http.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"Steps to Video", page.data)
            self.assertIn(b"is-locked", page.data)
            self.assertIn(b"Expand with GPT-6 Luna", page.data)
            self.assertIn(b"Suggest actions with GPT-6 Luna", page.data)
            self.assertIn(b"Generate video prompt (GPT-6 Luna)", page.data)
            self.assertNotIn(b"BERT", page.data)

            config = http.get("/api/config").get_json()
            self.assertEqual(config["avatar_id"], SAMPLE_AVATAR_ID)
            self.assertEqual(config["openai_model"], "gpt-6-luna")
            self.assertEqual(config["max_seconds"], 10)

            described = http.post("/api/describe", json={"brief": "momentum"})
            self.assertEqual(described.status_code, 200)
            description = described.get_json()["description"]
            self.assertEqual(description, "Detailed physics momentum lesson.")

            suggested = http.post("/api/suggest-actions", json={"description": description})
            self.assertEqual(suggested.status_code, 200)
            actions_text = suggested.get_json()["actions_text"]
            self.assertIn("p = m * v", actions_text)

            built = http.post(
                "/api/build-prompt",
                json={"description": description, "actions_text": actions_text, "max_seconds": 10},
            )
            self.assertEqual(built.status_code, 200)
            plan = built.get_json()
            self.assertEqual(plan["title"], "Momentum Lesson")
            self.assertEqual(len(plan["steps"]), 1)
            self.assertTrue((Path(directory) / "review.json").is_file())

            edited_steps = [
                {
                    "index": 1,
                    "board": "Step 1: p = m * v (edited)",
                    "speech": "Hello from the edited GPT-6 Luna script.",
                    "motion": "Point gently near chest toward board.",
                }
            ]
            generated = http.post(
                "/api/generate",
                json={
                    "description": description,
                    "actions_text": actions_text,
                    "video_prompt": plan["video_prompt"],
                    "title": plan["title"],
                    "max_seconds": 10,
                    "steps": edited_steps,
                },
            )
            self.assertEqual(generated.status_code, 200)
            body = generated.get_json()
            self.assertEqual(body["status"], "processing")
            self.assertEqual(body["plates"], ["plate-1"])
            self.assertEqual(client.created["script_text"], "Hello from the edited GPT-6 Luna script.")
            self.assertEqual(client.created["motion_prompt"], "Point gently near chest toward board.")
            self.assertEqual(client.created["avatar_id"], SAMPLE_AVATAR_ID)

            finished = http.get(f"/api/videos/{body['id']}")
            self.assertEqual(finished.status_code, 200)
            self.assertEqual(finished.get_json()["local_url"], f"/downloads/{body['id']}.mp4")

            long_steps = [
                {
                    "index": 1,
                    "board": "Step 1: long",
                    "speech": " ".join(f"word{i}" for i in range(40)),
                    "motion": DEFAULT_POINT_MOTION,
                }
            ]
            clipped = http.post("/api/generate", json={"steps": long_steps, "max_seconds": 10})
            self.assertEqual(clipped.status_code, 200)
            self.assertTrue(clipped.get_json()["clipped"])
            self.assertEqual(len(client.created["script_text"].rstrip(".").split()), 20)

            bad = http.post("/api/generate", json={"steps": long_steps, "max_seconds": 999})
            self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
