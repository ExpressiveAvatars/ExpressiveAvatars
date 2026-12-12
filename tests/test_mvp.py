"""Tests for prompt review and the HeyGen request."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from expressive_avatars.config import SAMPLE_AVATAR_ID, SAMPLE_VOICE_ID, Settings
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.blackboard import draw_blackboard
from expressive_avatars.composite import assemble_lesson, pointing_tip, text_origin
from expressive_avatars.heygen_client import PLATE_GREEN
from expressive_avatars.refine import refine_prompt
from expressive_avatars.scene.director import SceneDirector
from expressive_avatars.scripting import SAMPLE_PROMPT, PromptRejected, clip_script, lesson_steps
from expressive_avatars.web import create_app


def offline_review(prompt: str) -> dict:
    return refine_prompt(prompt, SceneDirector(""), max_seconds=10)


def _claude_reply(text: str) -> MagicMock:
    reply = MagicMock(status_code=200)
    reply.json.return_value = {"content": [{"type": "text", "text": text}]}
    return reply


class FakeClient:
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


class PromptTests(unittest.TestCase):
    def test_lesson_prompt_becomes_a_spoken_script(self) -> None:
        review = offline_review(SAMPLE_PROMPT)
        self.assertEqual(review["source"], "offline")
        self.assertEqual(
            review["overlay_text"],
            [
                "Step 1: momentum is mass times velocity",
                "Step 2: force changes momentum",
                "Step 3: the cradle keeps moving",
            ],
        )
        self.assertEqual(len(review["steps"]), 3)
        self.assertIn("First, momentum is mass times velocity.", review["script_text"])
        self.assertIn("Next, force changes momentum.", review["script_text"])
        self.assertIn("Finally, the cradle keeps moving.", review["script_text"])
        self.assertNotIn("I'll write", review["script_text"])
        self.assertNotIn("F = ma", review["script_text"])
        self.assertEqual(review["direction_notes"][0], review["steps"][0]["motion"])
        self.assertIn("anatomically normal", review["steps"][0]["motion"])
        self.assertIn("anatomically normal", review["steps"][1]["motion"])
        self.assertIn("anatomically normal", review["steps"][2]["motion"])

    def test_unmarked_prompt_is_one_step(self) -> None:
        sentence = "The instructor approaches the slate and marks the relation."
        review = offline_review(sentence)
        self.assertEqual(review["script_text"], sentence)
        self.assertEqual(len(review["steps"]), 1)

    def test_special_characters_stay_plain_text(self) -> None:
        review = offline_review("Compare a < b & c.")
        self.assertIn("a < b & c.", review["script_text"])

    def test_blocked_prompt_is_refused_before_any_call(self) -> None:
        post = MagicMock()
        director = SceneDirector("sk-test", session=MagicMock(post=post))
        with self.assertRaises(PromptRejected):
            refine_prompt("a sexual scene with a child", director, max_seconds=10)
        post.assert_not_called()

    def test_empty_prompt_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            offline_review("   ")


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

    def test_motion_prompt_is_sent(self) -> None:
        motion = "Point with an open hand toward the side of the frame."
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            request.return_value.status_code = 201
            request.return_value.json.return_value = {"video_id": "v_1", "status": "waiting"}
            HeyGenClient("test-key").create_video(
                script_text="Look at the cradle.",
                avatar_id=SAMPLE_AVATAR_ID,
                title="Point",
                motion_prompt=motion,
            )
        payload = request.call_args.kwargs["json"]
        self.assertEqual(payload["motion_prompt"], motion)
        self.assertEqual(payload["expressiveness"], "medium")

    def test_avatar_v_omits_expressiveness(self) -> None:
        motion = "Point with an open hand toward the side of the frame."
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            request.return_value.status_code = 201
            request.return_value.json.return_value = {"video_id": "v_1", "status": "waiting"}
            HeyGenClient("test-key").create_video(
                script_text="Look at the cradle.",
                avatar_id=SAMPLE_AVATAR_ID,
                title="Point",
                engine="avatar_v",
                motion_prompt=motion,
                expressiveness="medium",
            )
        payload = request.call_args.kwargs["json"]
        self.assertEqual(payload["engine"], {"type": "avatar_v", "more_blinking": True})
        self.assertEqual(payload["motion_prompt"], motion)
        self.assertNotIn("expressiveness", payload)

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
        motions = []
        for scene in payload["scenes"]:
            scene_input = scene["input"]
            self.assertEqual(scene["type"], "avatar_video")
            self.assertEqual(scene_input["engine"], {"type": "avatar_iv"})
            self.assertEqual(scene_input["expressiveness"], "low")
            self.assertIn("anatomically normal", scene_input["motion_prompt"])
            self.assertTrue(scene_input["remove_background"])
            self.assertEqual(scene_input["background"]["source"]["asset_id"], "asset-1")
            motions.append(scene_input["motion_prompt"])
        self.assertEqual(len(motions), 3)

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
        self.assertEqual(payload["expressiveness"], "medium")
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
            assemble_lesson([plate], [{"index": 1, "text": "momentum"}], lesson, fingertip_at=lambda path, work: (0.7, 0.4))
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
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(lesson)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertGreater(float(probe.stdout.strip()), 0.8)

    def test_script_is_clipped_to_about_ten_seconds(self) -> None:
        words = " ".join(f"word{index}" for index in range(40))
        clipped, did_clip = clip_script(words, 10)
        self.assertTrue(did_clip)
        self.assertLessEqual(len(clipped.rstrip(".").split()), 20)
        short, unchanged = clip_script("Momentum is mass times velocity.", 10)
        self.assertFalse(unchanged)
        self.assertEqual(short, "Momentum is mass times velocity.")

    def test_clipping_keeps_whole_phrases(self) -> None:
        from expressive_avatars.scripting import build_steps

        steps, clipped = build_steps(
            [{"index": 1, "text": "momentum is motion that is hard to stop"}],
            max_seconds=3,  # ~6 words
            labeled=False,
        )
        self.assertTrue(clipped)
        speech = steps[0]["speech"].rstrip(".")
        self.assertFalse(speech.endswith(" to"))
        self.assertFalse(speech.endswith(" hard to"))
        self.assertNotEqual(speech.split()[-1], "to")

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
            port=5000,
            output_dir=directory,
        )

    def test_pose_generate_skips_heygen(self) -> None:
        from dataclasses import replace

        class Client:
            def create_plate(self, **kwargs):
                raise AssertionError("HeyGen must not be called when RENDERER=pose")

            def retrieve_video(self, video_id: str) -> dict:
                raise AssertionError("HeyGen must not be polled for pose jobs")

        with tempfile.TemporaryDirectory() as directory:
            settings = replace(self._settings(Path(directory)), renderer="pose", timeout_seconds=60)
            app = create_app(settings, director=SceneDirector(""), client=Client())
            http = app.test_client()
            generated = http.post(
                "/api/generate",
                json={
                    "script_text": "First, momentum is mass times velocity.",
                    "original_prompt": "Explain momentum.",
                    "max_seconds": 3,
                    "scene_integration": False,
                },
            )
            self.assertEqual(generated.status_code, 200)
            body = generated.get_json()
            self.assertEqual(body["status"], "processing")
            self.assertEqual(body.get("renderer"), "pose")
            self.assertEqual(body.get("plates"), [])

            finished = None
            import time

            for _ in range(300):
                finished = http.get(f"/api/videos/{body['id']}").get_json()
                if finished.get("status") in {"completed", "failed"}:
                    break
                time.sleep(0.2)
            self.assertIsNotNone(finished)
            self.assertEqual(finished["status"], "completed", finished)
            self.assertTrue((Path(directory) / f"{body['id']}.mp4").is_file())

    def test_refine_and_generate_round_trip(self) -> None:
        class Client:
            def __init__(self) -> None:
                self.calls = []
                self.created = None

            def create_plate(self, **kwargs):
                self.calls.append(kwargs)
                self.created = dict(kwargs)
                self.created["script_text"] = kwargs["script_text"]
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
                director=SceneDirector(""),
                client=client,
                assembler=assembler,
            )
            http = app.test_client()
            page = http.get("/")
            self.assertEqual(page.status_code, 200)
            for heading in (b"Describe your lesson", b"Plan what goes on the board", b"Review your lesson", b"Create your video"):
                self.assertIn(heading, page.data)
            for internal in (b"Claude", b"HeyGen", b"green-screen", b"plates?", b"Avatar IV", b"Dante", b"credits"):
                self.assertNotRegex(page.data, rb"(?i)\b" + internal + rb"\b")
            self.assertNotIn(b"BERT", page.data)
            self.assertNotIn(b"footage", page.data.lower())
            self.assertNotIn(b"Synthesia", page.data)
            self.assertEqual(http.get("/api/footage").status_code, 404)
            config = http.get("/api/config").get_json()
            self.assertEqual(config["avatar_id"], SAMPLE_AVATAR_ID)
            self.assertEqual(config["avatar_name"], "Dante")
            self.assertEqual(config["engine"], "avatar_iv")
            self.assertEqual(config["max_seconds"], 10)
            self.assertIn(b"10", page.data)

            refined = http.post("/api/refine", json={"prompt": "Explain momentum."})
            self.assertEqual(refined.status_code, 200)
            self.assertEqual(refined.get_json()["script_text"], "Explain momentum.")

            generated = http.post(
                "/api/generate",
                json={"script_text": "Hello from the edited script.", "original_prompt": "Explain momentum."},
            )
            self.assertEqual(generated.status_code, 200)
            body = generated.get_json()
            self.assertEqual(body["status"], "processing")
            self.assertEqual(body["plates"], ["plate-1"])
            self.assertEqual(client.created["script_text"], "Hello from the edited script.")
            self.assertEqual(client.created["avatar_id"], SAMPLE_AVATAR_ID)
            self.assertEqual(client.created["voice_id"], SAMPLE_VOICE_ID)
            self.assertEqual(client.created["engine"], "avatar_iv")
            self.assertIn("anatomically normal", client.created["motion_prompt"])

            finished = http.get(f"/api/videos/{body['id']}")
            self.assertEqual(finished.status_code, 200)
            self.assertEqual(finished.get_json()["local_url"], f"/downloads/{body['id']}.mp4")

            long_script = " ".join(f"word{index}" for index in range(40))
            clipped = http.post(
                "/api/generate",
                json={"script_text": long_script, "original_prompt": "Explain momentum."},
            )
            self.assertEqual(clipped.status_code, 200)
            self.assertTrue(clipped.get_json()["clipped"])
            self.assertEqual(len(client.created["script_text"].rstrip(".").split()), 20)
            self.assertTrue((Path(directory) / "review.json").is_file())

    def test_three_prompting_stages_run_through_claude(self) -> None:
        replies = [
            '{"description": "A short lesson on momentum, shown with a Newton\'s cradle."}',
            '{"actions": ['
            '{"step": 1, "board_text": "p = m x v", "pointing_action": "Point to the formula."},'
            '{"step": 2, "board_text": "The cradle", "pointing_action": "Point to the swinging balls."}]}',
            '{"steps": ['
            '{"index": 1, "text": "momentum is mass times velocity", "cue": "smile slightly", "title": "Momentum", "lines": ["p = m x v"]},'
            '{"index": 2, "text": "the cradle passes it along", "cue": "slow down", "title": "Cradle", "lines": ["momentum moves"],'
            ' "props": [{"kind": "newtons_cradle"}]}]}',
        ]
        post = MagicMock(side_effect=[_claude_reply(text) for text in replies])
        client = FakeClient()
        seen = {}

        def assembler(paths, steps, dest, **kwargs):
            seen.update(kwargs)
            dest.write_bytes(b"lesson")
            return {"placed": []}

        with tempfile.TemporaryDirectory() as directory:
            director = SceneDirector("sk-test", session=MagicMock(post=post))
            app = create_app(self._settings(Path(directory)), director=director, client=client, assembler=assembler)
            http = app.test_client()

            described = http.post("/api/describe", json={"brief": "momentum"})
            self.assertEqual(described.status_code, 200)
            description = described.get_json()["description"]
            self.assertIn("Newton's cradle", description)

            suggested = http.post("/api/suggest-actions", json={"description": description})
            self.assertEqual(suggested.status_code, 200)
            actions_text = suggested.get_json()["actions_text"]
            self.assertEqual(
                actions_text,
                "Step 1: p = m x v — Point to the formula.\nStep 2: The cradle — Point to the swinging balls.",
            )

            refined = http.post(
                "/api/refine", json={"description": description, "actions_text": actions_text, "max_seconds": 15}
            ).get_json()
            self.assertEqual(refined["source"], "claude")
            self.assertEqual(refined["max_seconds"], 15)
            self.assertEqual([s["text"] for s in refined["steps"]], ["momentum is mass times velocity", "the cradle passes it along"])
            self.assertIn("smile slightly", refined["steps"][0]["motion"])
            self.assertIn("anatomically normal", refined["steps"][0]["motion"])

            sent = [call.kwargs["json"]["messages"][0]["content"] for call in post.call_args_list]
            self.assertIn("<lesson>", sent[0])
            self.assertIn("momentum", sent[0])
            self.assertIn(description, sent[1])
            self.assertIn("<actions>", sent[2])
            self.assertIn("p = m x v", sent[2])
            self.assertIn("Word budget", sent[2])

            # The user empties step 1 and edits step 2's board, so step 2 becomes the only step.
            scene = refined["scene"]
            scene["steps"][1]["title"] = "Edited"
            job = http.post(
                "/api/generate",
                json={
                    "original_prompt": description,
                    "steps": [
                        {"index": 1, "text": "  ", "cue": "smile slightly"},
                        {"index": 2, "text": "Step 2 the cradle passes it along", "cue": "slow down"},
                    ],
                    "scene": scene,
                    "max_seconds": 15,
                },
            )
            self.assertEqual(job.status_code, 200)
            self.assertEqual(len(client.calls), 1)
            self.assertEqual(client.created["script_text"], "First, the cradle passes it along.")
            self.assertIn("slow down", client.created["motion_prompt"])
            http.get(f"/api/videos/{job.get_json()['id']}")
            self.assertEqual([(s["index"], s["title"]) for s in seen["scene"]["steps"]], [(1, "Edited")])

    def test_writing_help_without_a_key_asks_the_user_to_write_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            http = create_app(self._settings(Path(directory)), director=SceneDirector("")).test_client()
            for url, payload in (("/api/describe", {"brief": "momentum"}), ("/api/suggest-actions", {"description": "momentum"})):
                response = http.post(url, json=payload)
                self.assertEqual(response.status_code, 503)
                self.assertIn("yourself", response.get_json()["error"])
                self.assertNotIn("ANTHROPIC", response.get_json()["error"])
            self.assertEqual(http.post("/api/describe", json={"brief": " "}).status_code, 400)
            refused = http.post("/api/describe", json={"brief": "a sexual scene with a child"})
            self.assertEqual(refused.status_code, 400)

    def test_offline_refine_uses_the_planned_actions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            http = create_app(self._settings(Path(directory)), director=SceneDirector("")).test_client()
            refined = http.post(
                "/api/refine",
                json={
                    "description": "Momentum with a cradle.",
                    "actions_text": "Step 1: p = m - v — Point to the formula.\nStep 2: F = ma – Point to force.",
                },
            ).get_json()
            self.assertEqual([s["text"] for s in refined["steps"]], ["p = m - v", "F = ma"])
            bad_length = http.post("/api/refine", json={"description": "Momentum.", "max_seconds": 500})
            self.assertEqual(bad_length.status_code, 400)


if __name__ == "__main__":
    unittest.main()
