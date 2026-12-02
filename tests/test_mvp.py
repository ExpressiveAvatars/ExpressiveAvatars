"""Tests for prompt review and the HeyGen request."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from expressive_avatars.bert_prompt import ActionIdentifier
from expressive_avatars.catalog import ACTIONS
from expressive_avatars.config import SAMPLE_AVATAR_ID, SAMPLE_VOICE_ID, Settings
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.blackboard import draw_blackboard
from expressive_avatars.composite import (
    assemble_lesson,
    keyed_filter,
    pointing_tip,
    resting_fingertip,
    text_origin,
    walk_overlay,
)
from expressive_avatars.heygen_client import PLATE_GREEN
from expressive_avatars.scripting import SAMPLE_PROMPT, PromptRejected, clip_script, lesson_steps, point_motion, speak_equation
from expressive_avatars.web import create_app


class OrthogonalEmbedder:
    """Gives every distinct string its own axis, so only explicit words match."""

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}

    def tokenize(self, text: str) -> list[str]:
        return text.split()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            if text not in self._ids:
                self._ids[text] = len(self._ids)
            vector = [0.0] * 128
            vector[self._ids[text] % 128] = 1.0
            vectors.append(vector)
        return vectors


class AlignedEmbedder:
    """Puts one sentence and one prototype on the same axis."""

    def __init__(self, aligned: set[str]) -> None:
        self.aligned = aligned

    def tokenize(self, text: str) -> list[str]:
        return text.split()

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0, 0.0]
            vector[0 if text in self.aligned else 1] = 1.0
            vectors.append(vector)
        return vectors


class PromptTests(unittest.TestCase):
    def test_lesson_prompt_becomes_a_spoken_script(self) -> None:
        identifier = ActionIdentifier(OrthogonalEmbedder(), model_name="orthogonal")
        review = identifier.analyze(SAMPLE_PROMPT)
        labels = {item["label"] for item in review["actions"]}
        objects = {item["label"] for item in review["objects"]}
        self.assertIn("point", labels)
        self.assertIn("blackboard", objects)
        self.assertNotIn("walk", labels)
        self.assertNotIn("write", labels)
        self.assertNotIn("demonstrate", labels)
        self.assertEqual(
            review["overlay_text"],
            [
                "Step 1: momentum is mass times velocity",
                "Step 2: force changes momentum",
                "Step 3: the cradle keeps moving",
            ],
        )
        self.assertEqual(len(review["steps"]), 3)
        self.assertIn("Step 1. momentum is mass times velocity.", review["script_text"])
        self.assertIn("Step 2. force changes momentum.", review["script_text"])
        self.assertIn("Step 3. the cradle keeps moving.", review["script_text"])
        self.assertNotIn("I'll write", review["script_text"])
        self.assertNotIn("F = ma", review["script_text"])
        self.assertEqual(review["direction_notes"][0], review["steps"][0]["motion"])
        self.assertIn("close to your chest", review["steps"][0]["motion"])
        self.assertIn("close to your chest", review["steps"][1]["motion"])
        self.assertIn("close to your chest", review["steps"][2]["motion"])

    def test_paraphrase_matches_by_embedding(self) -> None:
        sentence = "The instructor approaches the slate and marks the relation."
        phrase = ACTIONS["write"][0]
        identifier = ActionIdentifier(
            AlignedEmbedder({sentence, phrase}),
            action_threshold=0.35,
            model_name="aligned",
        )
        review = identifier.analyze(sentence)
        self.assertEqual(review["script_text"], sentence)
        self.assertNotIn("write", {item["label"] for item in review["actions"]})
        self.assertNotIn("<", review["script_text"])

    def test_special_characters_stay_plain_text(self) -> None:
        identifier = ActionIdentifier(OrthogonalEmbedder(), model_name="orthogonal")
        review = identifier.analyze("Compare a < b & c.")
        self.assertIn("a < b & c.", review["script_text"])

    def test_equation_is_spoken_letter_by_letter(self) -> None:
        self.assertEqual(speak_equation("F = ma"), "F equals m a")

    def test_blocked_prompt_is_refused(self) -> None:
        identifier = ActionIdentifier(OrthogonalEmbedder(), model_name="orthogonal")
        with self.assertRaises(PromptRejected):
            identifier.analyze("a sexual scene with a child")

    def test_empty_prompt_is_rejected(self) -> None:
        identifier = ActionIdentifier(OrthogonalEmbedder(), model_name="orthogonal")
        with self.assertRaises(ValueError):
            identifier.analyze("   ")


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

    def test_point_adds_a_gesture_prompt(self) -> None:
        motion = point_motion([{"label": "point"}], [{"label": "blackboard"}, {"label": "newton's cradle"}])
        self.assertEqual(motion, "Point with an open hand toward the newton's cradle at the side of the frame.")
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
            self.assertIn("close to your chest", scene_input["motion_prompt"])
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

    def test_walk_path_slides_the_plate_to_its_rest_position(self) -> None:
        path = {"enter": (-0.35, 1.0), "rest": (0.5, 1.0), "walk_seconds": 2.0, "scale": 0.5, "bob": 6}
        x, y, width, height = walk_overlay(path)
        self.assertEqual((width, height), (960, 540))
        ease = "min(t/2,1)*min(t/2,1)*(3-2*min(t/2,1))"
        self.assertEqual(x, f"-1152+1632*{ease}")
        self.assertEqual(y, f"540+0*{ease}-6*abs(sin(PI*1.6*t))*lt(t,2)")
        still_x, still_y, _, _ = walk_overlay({**path, "walk_seconds": 0})
        self.assertEqual((still_x, still_y), ("480", "540"))
        self.assertIn("overlay=0:0", keyed_filter(None)[0])
        self.assertIn(f"overlay=x='-1152+1632*{ease}'", keyed_filter(path)[0])

    def test_fingertip_follows_the_scaled_plate(self) -> None:
        path = {"rest": (0.5, 1.0), "scale": 0.5}
        self.assertEqual(resting_fingertip((0.5, 0.5), path), (0.5, 0.75))
        self.assertEqual(resting_fingertip((0.7, 0.4), None), (0.7, 0.4))
        self.assertIsNone(resting_fingertip(None, path))

    def test_walking_plate_lands_beside_the_board_text(self) -> None:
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
                    "color=c=red:s=320x180:d=1",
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
            step = {
                "index": 1,
                "text": "momentum",
                "path": {"enter": (-0.35, 1.0), "rest": (0.5, 1.0), "walk_seconds": 0.3, "scale": 0.5},
            }
            assemble_lesson([plate], [step], lesson, fingertip_at=lambda path, work: (0.7, 0.4))
            self.assertTrue(lesson.is_file())
            frame = folder / "frame.png"
            subprocess.run(
                ["ffmpeg", "-y", "-ss", "0.8", "-i", str(lesson), "-frames:v", "1", str(frame)],
                check=True,
                capture_output=True,
            )
            from PIL import Image

            image = Image.open(frame).convert("RGB")
            # After the walk the red plate rests at x 480-1440, y 540-1080; outside it the board shows.
            self.assertGreater(image.getpixel((960, 800))[0], 150)
            self.assertLess(image.getpixel((8, 8))[0], 80)

    def test_script_is_clipped_to_about_ten_seconds(self) -> None:
        words = " ".join(f"word{index}" for index in range(40))
        clipped, did_clip = clip_script(words, 10)
        self.assertTrue(did_clip)
        self.assertEqual(len(clipped.rstrip(".").split()), 20)
        short, unchanged = clip_script("Momentum is mass times velocity.", 10)
        self.assertFalse(unchanged)
        self.assertEqual(short, "Momentum is mass times velocity.")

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
            bert_model="fake",
            action_threshold=0.35,
            object_threshold=0.35,
            bert_device="cpu",
            port=5000,
            output_dir=directory,
        )

    def test_refine_and_generate_round_trip(self) -> None:
        class Identifier:
            def analyze(self, prompt: str) -> dict:
                return {
                    "original_prompt": prompt,
                    "model": "fake",
                    "tokens": ["hello"],
                    "actions": [],
                    "objects": [],
                    "interactions": [],
                    "overlay_text": [],
                    "script_text": "Hello from the review.",
                    "direction_notes": [],
                    "limitations": ["Personal avatars speak the script."],
                }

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
                identifier=Identifier(),
                client=client,
                assembler=assembler,
            )
            http = app.test_client()
            page = http.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"Refine with BERT", page.data)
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
            self.assertEqual(refined.get_json()["script_text"], "Hello from the review.")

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
            self.assertIn("close to your chest", client.created["motion_prompt"])
            self.assertIn(b"green-screen", page.data)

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


if __name__ == "__main__":
    unittest.main()
