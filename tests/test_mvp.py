"""Tests for the Claude 3-stage prompt pipeline, expressive plates, web app, and HeyGen client."""

from __future__ import annotations

import json
import json as _json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from expressive_avatars.blackboard import draw_blackboard
from expressive_avatars.composite import assemble_lesson, pointing_tip, text_origin
from expressive_avatars.config import SAMPLE_AVATAR_ID, SAMPLE_VOICE_ID, Settings
from expressive_avatars.frontier_prompt import FrontierPrompter, FrontierPromptError, steps_from_actions
from expressive_avatars.heygen_client import PLATE_GREEN, POINT_EXPRESSIVENESS, HeyGenClient, HeyGenError
from expressive_avatars.scene.director import SceneDirector
from expressive_avatars.scripting import (
    DEFAULT_POINT_MOTION,
    SAMPLE_PROMPT,
    PromptRejected,
    clip_script,
    lesson_steps,
    normalize_steps,
    speak_equation,
    step_motions,
)
from expressive_avatars.web import create_app


class FakeClaudeSession:
    """In-memory stub for requests.post to the Anthropic Messages API. Replies with JSON text.

    A payload that is a str is sent as the raw reply text, to test malformed replies.
    """

    def __init__(self, payloads: list[dict]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict] = []

    def post(self, url, *, headers, json, timeout):
        self.calls.append({"url": url, "headers": headers, "json": json})
        payload = self._payloads.pop(0)
        text = payload if isinstance(payload, str) else _json.dumps(payload)
        return _Response(200, {"content": [{"type": "text", "text": text}]})


class _Response:
    def __init__(self, status_code: int, body: dict) -> None:
        self.status_code = status_code
        self._body = body

    def json(self) -> dict:
        return self._body


class FrontierPromptTests(unittest.TestCase):
    def test_three_stage_pipeline_asks_claude_for_schema_json(self) -> None:
        client = FakeClaudeSession(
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
                        },
                        {
                            "index": 2,
                            "board": "Step 2: F changes p",
                            "speech": "Force changes momentum over time.",
                        },
                    ],
                },
            ]
        )
        prompter = FrontierPrompter("test-anthropic-key", model="claude-sonnet-5-5", session=client)

        expanded = prompter.expand_description("momentum in physics")
        self.assertEqual(expanded["model"], "claude-sonnet-5-5")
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
        # Claude never writes the motion. Each step gets the expressive point for its place.
        self.assertEqual([step["motion"] for step in plan["steps"]], step_motions(2))
        self.assertIn("upper left", plan["steps"][0]["motion"])
        self.assertIn("middle left", plan["steps"][1]["motion"])

        self.assertEqual(len(client.calls), 3)
        for call in client.calls:
            self.assertEqual(call["url"], "https://api.anthropic.com/v1/messages")
            self.assertEqual(call["headers"]["x-api-key"], "test-anthropic-key")
            body = call["json"]
            self.assertEqual(body["model"], "claude-sonnet-5-5")
            self.assertNotIn("tools", body)  # some models reject forced tool use
            self.assertNotIn("tool_choice", body)
            self.assertIn("JSON schema", body["system"])
            self.assertIn('"additionalProperties":false', body["system"])
            self.assertIn("<user_input>", body["messages"][0]["content"])
        stage_three_schema = client.calls[2]["json"]["system"].split("JSON schema:", 1)[1]
        self.assertNotIn("motion", stage_three_schema)

    def test_malformed_reply_is_retried_once_then_fails(self) -> None:
        fenced = 'Sure!\n```json\n{"description": "Momentum lesson."}\n```'
        session = FakeClaudeSession(["not json at all", fenced])
        result = FrontierPrompter("key", session=session).expand_description("momentum")
        self.assertEqual(result["description"], "Momentum lesson.")
        self.assertEqual(len(session.calls), 2)
        retry = session.calls[1]["json"]["messages"]
        self.assertEqual([m["role"] for m in retry], ["user", "assistant", "user"])
        self.assertIn("not valid", retry[2]["content"])

        session = FakeClaudeSession(["nope", {"wrong": "shape"}])
        with self.assertRaises(FrontierPromptError):
            FrontierPrompter("key", session=session).expand_description("momentum")
        self.assertEqual(len(session.calls), 2)

    def test_offline_stage_three_reads_the_typed_actions(self) -> None:
        session = FakeClaudeSession([])
        plan = FrontierPrompter("", session=session).build_video_prompt(
            "Momentum lesson.",
            "Step 1: p = m x v — point at the formula\nStep 2: F changes p - point at force\nStep 3: cradle",
        )
        self.assertEqual(session.calls, [])
        self.assertEqual(plan["source"], "offline")
        self.assertEqual(plan["overlay_text"], ["Step 1: p = m x v", "Step 2: F changes p", "Step 3: cradle"])
        self.assertEqual([step["motion"] for step in plan["steps"]], step_motions(3))
        self.assertEqual(steps_from_actions("just one idea")[0]["board"], "Step 1: just one idea")

    def test_failed_claude_call_raises_a_prompt_error(self) -> None:
        class Down:
            def post(self, *args, **kwargs):
                return _Response(529, {})

        with self.assertRaises(FrontierPromptError):
            FrontierPrompter("key", session=Down()).expand_description("momentum")

    def test_api_error_shows_anthropics_reason(self) -> None:
        reason = "Your credit balance is too low to access the Anthropic API."
        unsupported = 'tool_choice: type "tool" and "any" are not supported for this model.'

        class Unsupported:
            def post(self, *args, **kwargs):
                return _Response(400, {"type": "error", "error": {"type": "invalid_request_error", "message": unsupported}})

        with self.assertRaises(FrontierPromptError) as caught:
            FrontierPrompter("key", session=Unsupported()).expand_description("momentum")
        self.assertNotIn("ANTHROPIC_MODEL", str(caught.exception))  # not a model-name problem

        class Broke:
            def post(self, *args, **kwargs):
                return _Response(400, {"type": "error", "error": {"type": "invalid_request_error", "message": reason}})

        with self.assertRaises(FrontierPromptError) as caught:
            FrontierPrompter("key", session=Broke()).expand_description("momentum")
        message = str(caught.exception)
        self.assertIn("HTTP 400", message)
        self.assertIn(reason.rstrip("."), message)
        self.assertIn("console.anthropic.com", message)

    def test_missing_anthropic_key_raises_without_network(self) -> None:
        session = FakeClaudeSession([])
        for key in ("", "your-anthropic-api-key-here"):
            with self.assertRaises(FrontierPromptError):
                FrontierPrompter(key, session=session).expand_description("momentum")
        self.assertEqual(session.calls, [])

    def test_blocked_and_empty_inputs_are_rejected(self) -> None:
        prompter = FrontierPrompter("key", session=FakeClaudeSession([]))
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
        self.assertEqual([step["motion"] for step in steps], step_motions(3))

    def test_step_motions_sweep_down_the_board(self) -> None:
        self.assertEqual(len(step_motions(1)), 1)
        self.assertIn("upper left", step_motions(1)[0])
        self.assertIn("middle left", step_motions(2)[1])
        three = step_motions(3)
        self.assertIn("lower left", three[2])
        for motion in three:
            self.assertIn("arm extended", motion)
            self.assertNotIn("chest", motion)
        self.assertEqual(DEFAULT_POINT_MOTION, three[0])

    def test_normalize_steps_fills_empty_motion_by_position(self) -> None:
        steps, _ = normalize_steps([{"board": "Step 1: a", "speech": "a"}, {"board": "Step 2: b", "speech": "b"}])
        self.assertEqual([step["motion"] for step in steps], step_motions(2))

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
            self.assertEqual(scene_input["expressiveness"], POINT_EXPRESSIVENESS)
            self.assertIn("arm extended", scene_input["motion_prompt"])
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
        self.assertEqual(payload["expressiveness"], "high")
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
            port=5001,
            output_dir=directory,
            anthropic_api_key="test-anthropic-key",
            anthropic_model="claude-sonnet-5-5",
        )

    def test_three_stage_flow_and_generate_round_trip(self) -> None:
        claude_stub = FakeClaudeSession(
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
                        }
                    ],
                },
            ]
        )
        prompter = FrontierPrompter("test-anthropic-key", model="claude-sonnet-5-5", session=claude_stub)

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
                scene_director=SceneDirector(""),
            )
            http = app.test_client()

            home = http.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn(b"Expressive Avatars", home.data)
            self.assertIn(b"What Expressive Avatars does", home.data)
            self.assertIn(b'href="/studio"', home.data)
            self.assertNotIn(b"GPT-6", home.data)
            self.assertNotIn(b"BERT", home.data)

            page = http.get("/studio")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b'href="/"', page.data)
            self.assertIn(b"Steps to Video", page.data)
            self.assertIn(b"is-locked", page.data)
            self.assertIn(b"Expand with Claude", page.data)
            self.assertIn(b"Suggest actions with Claude", page.data)
            self.assertIn(b"Generate video prompt (Claude)", page.data)
            self.assertIn(b"Scene plan", page.data)
            self.assertNotIn(b"GPT-6", page.data)
            self.assertNotIn(b"BERT", page.data)

            config = http.get("/api/config").get_json()
            self.assertEqual(config["avatar_id"], SAMPLE_AVATAR_ID)
            self.assertEqual(config["model"], "claude-sonnet-5-5")
            self.assertTrue(config["claude_enabled"])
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
            self.assertEqual(plan["steps"][0]["motion"], step_motions(1)[0])
            self.assertEqual(plan["scene"]["source"], "offline")
            self.assertTrue((Path(directory) / "review.json").is_file())
            self.assertTrue(list((Path(directory) / "history").glob("*-review.json")))

            edited_steps = [
                {
                    "index": 1,
                    "board": "Step 1: p = m * v (edited)",
                    "speech": "Hello from the edited Claude script.",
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
                    "scene": None,
                },
            )
            self.assertEqual(generated.status_code, 200)
            body = generated.get_json()
            self.assertEqual(body["status"], "processing")
            self.assertEqual(body["plates"], ["plate-1"])
            self.assertEqual(client.created["script_text"], "Hello from the edited Claude script.")
            self.assertEqual(client.created["motion_prompt"], "Point gently near chest toward board.")
            self.assertEqual(client.created["avatar_id"], SAMPLE_AVATAR_ID)

            finished = http.get(f"/api/videos/{body['id']}")
            self.assertEqual(finished.status_code, 200)
            self.assertEqual(finished.get_json()["local_url"], f"/downloads/{body['id']}.mp4")
            self.assertTrue(list((Path(directory) / "history").glob("*-lesson.mp4")))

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

    def test_slow_composite_runs_once_in_background_and_survives_repeated_polls(self) -> None:
        import threading
        import time

        class Client:
            def create_plate(self, **kwargs):
                return {"id": "plate-1", "status": "waiting"}

            def retrieve_video(self, video_id: str) -> dict:
                return {"id": video_id, "status": "completed", "video_url": "https://cdn.example/v"}

            def download(self, url: str, dest: Path) -> Path:
                dest.write_bytes(b"plate")
                return dest

        gate = threading.Event()
        calls = 0

        def slow_assembler(paths, steps, dest, **kwargs):
            nonlocal calls
            calls += 1
            gate.wait(timeout=5)
            dest.write_bytes(b"lesson")
            return {"placed": []}

        with tempfile.TemporaryDirectory() as directory:
            app = create_app(
                self._settings(Path(directory)),
                prompter=FrontierPrompter(""),
                client=Client(),
                assembler=slow_assembler,
                scene_director=SceneDirector(""),
            )
            http = app.test_client()
            generated = http.post(
                "/api/generate",
                json={"steps": [{"index": 1, "board": "Step 1: a", "speech": "Hello.", "motion": DEFAULT_POINT_MOTION}]},
            ).get_json()
            job_id = generated["id"]

            first = http.get(f"/api/videos/{job_id}").get_json()
            second = http.get(f"/api/videos/{job_id}").get_json()
            self.assertEqual(first["status"], "processing")
            self.assertEqual(second["status"], "processing")
            self.assertEqual(calls, 1)

            gate.set()
            for _ in range(40):
                done = http.get(f"/api/videos/{job_id}").get_json()
                if done["status"] == "completed":
                    break
                time.sleep(0.05)
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["local_url"], f"/downloads/{job_id}.mp4")
            self.assertEqual(calls, 1)

    def test_repeated_restart_attempts_stop_with_failure(self) -> None:
        class Client:
            def create_plate(self, **kwargs):
                return {"id": "plate-1", "status": "waiting"}

            def retrieve_video(self, video_id: str) -> dict:
                return {"id": video_id, "status": "completed", "video_url": "https://cdn.example/v"}

            def download(self, url: str, dest: Path) -> Path:
                dest.write_bytes(b"plate")
                return dest

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            app = create_app(
                self._settings(out),
                prompter=FrontierPrompter(""),
                client=Client(),
                assembler=lambda *a, **k: {"placed": []},
                scene_director=SceneDirector(""),
            )
            http = app.test_client()
            job_id = http.post(
                "/api/generate",
                json={"steps": [{"index": 1, "board": "Step 1: a", "speech": "Hello.", "motion": DEFAULT_POINT_MOTION}]},
            ).get_json()["id"]
            job_file = out / "jobs" / f"{job_id}.json"
            data = json.loads(job_file.read_text())
            data["composite_attempts"] = 3
            job_file.write_text(json.dumps(data))

            res = http.get(f"/api/videos/{job_id}").get_json()
            self.assertEqual(res["status"], "failed")
            self.assertIn("720p", res["failure_message"])


if __name__ == "__main__":
    unittest.main()
