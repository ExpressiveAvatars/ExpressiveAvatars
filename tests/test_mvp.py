"""Tests for prompt review and the HeyGen request."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from expressive_avatars.archive import archive_lesson, archive_record
from expressive_avatars.bert_prompt import ActionIdentifier
from expressive_avatars.catalog import ACTIONS
from expressive_avatars.config import SAMPLE_AVATAR_ID, SAMPLE_VOICE_ID, Settings
from expressive_avatars.heygen_client import POINT_EXPRESSIVENESS, HeyGenClient, HeyGenError
from expressive_avatars.blackboard import FALLBACK_SLOTS, draw_blackboard
from expressive_avatars.composite import assemble_lesson, detect_fingertips, layout_lines, pointing_tip, text_origin
from expressive_avatars.heygen_client import PLATE_GREEN
from expressive_avatars.scripting import (
    POINT_MOTION,
    SAMPLE_PROMPT,
    PromptRejected,
    clip_script,
    lesson_steps,
    point_motion,
    speak_equation,
)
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
        motions = [step["motion"] for step in review["steps"]]
        self.assertEqual(review["direction_notes"], motions)
        self.assertEqual(
            motions,
            [
                "Right index finger aimed at the upper left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the upper left.",
                "Right index finger aimed at the middle left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the middle left.",
                "Right index finger aimed at the lower left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the lower left.",
            ],
        )
        self.assertNotIn("close to your chest", motions[0])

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
        self.assertEqual(
            motion,
            "Right index finger aimed at the newton's cradle on the left of the frame, arm extended to that spot. "
            "IMPORTANT: Ensure the arm is aimed towards the newton's cradle on the left.",
        )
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
        self.assertEqual(payload["expressiveness"], POINT_EXPRESSIVENESS)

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
        for index, scene in enumerate(payload["scenes"]):
            scene_input = scene["input"]
            self.assertEqual(scene["type"], "avatar_video")
            self.assertEqual(scene_input["engine"], {"type": "avatar_iv"})
            self.assertEqual(scene_input["expressiveness"], POINT_EXPRESSIVENESS)
            self.assertEqual(scene_input["motion_prompt"], steps[index]["motion"])
            self.assertTrue(scene_input["remove_background"])
            self.assertEqual(scene_input["background"]["source"]["asset_id"], "asset-1")
            motions.append(scene_input["motion_prompt"])
        self.assertEqual(
            motions,
            [
                "Right index finger aimed at the upper left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the upper left.",
                "Right index finger aimed at the middle left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the middle left.",
                "Right index finger aimed at the lower left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the lower left.",
            ],
        )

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
        self.assertEqual(payload["expressiveness"], POINT_EXPRESSIVENESS)
        self.assertEqual(payload["script"], "Step 1. Momentum.")

    def test_board_image_is_the_background(self) -> None:
        with patch("expressive_avatars.heygen_client.requests.request") as request:
            request.return_value.status_code = 201
            request.return_value.json.return_value = {"video_id": "v_board", "status": "waiting"}
            HeyGenClient("test-key").create_video(
                script_text="Step 1. Momentum.",
                avatar_id=SAMPLE_AVATAR_ID,
                title="Lesson",
                motion_prompt=POINT_MOTION,
                remove_background=True,
                background_asset_id="asset-1",
            )
        payload = request.call_args.kwargs["json"]
        self.assertEqual(payload["background"], {"type": "image", "asset_id": "asset-1"})
        self.assertTrue(payload["remove_background"])
        self.assertNotIn("value", payload["background"])

    def test_text_sits_beside_the_fingertip(self) -> None:
        left, top = text_origin((0.70, 0.45), 400, 120)
        self.assertLess(left + 400, int(0.70 * 1920))
        self.assertGreater(top, 36)
        fallback_left, _fallback_top = text_origin(None, 400, 120)
        self.assertEqual(fallback_left, 72)

    def test_lines_stack_when_the_hand_stays_put(self) -> None:
        steps = [{"index": index, "text": "momentum"} for index in (1, 2, 3)]
        placed = layout_lines(steps, [(0.7, 0.4), (0.7, 0.4), (0.7, 0.4)])
        self.assertLess(placed[0]["top"], placed[1]["top"])
        self.assertLess(placed[1]["top"], placed[2]["top"])
        self.assertLessEqual(placed[0]["top"] + placed[0]["height"], placed[1]["top"])
        self.assertLessEqual(placed[1]["top"] + placed[1]["height"], placed[2]["top"])

    def test_fingertip_detector_accepts_the_work_folder(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            tips = detect_fingertips(Path(directory) / "plate.mp4", Path(directory), 3)
        self.assertEqual(tips, [None, None, None])

    def test_missing_hand_uses_the_left_slot(self) -> None:
        placed = layout_lines([{"index": 1, "text": "momentum"}], [None])
        self.assertEqual(placed[0]["left"], FALLBACK_SLOTS[0][0])
        self.assertEqual(placed[0]["top"], FALLBACK_SLOTS[0][1])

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
            steps = [
                {"index": 1, "text": "momentum"},
                {"index": 2, "text": "force"},
                {"index": 3, "text": "cradle"},
            ]
            assemble_lesson(
                plate,
                steps,
                lesson,
                fingertips_at=lambda path, work, count: [(0.75, 0.22), (0.75, 0.50), (0.75, 0.78)][:count],
            )
            self.assertTrue(lesson.is_file())
            frame = folder / "frame.png"
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(lesson), "-frames:v", "1", str(frame)],
                check=True,
                capture_output=True,
            )
            from PIL import Image

            image = Image.open(frame).convert("RGB")
            pixel = image.getpixel((8, 8))
            self.assertLess(pixel[1], 80)
            width, height = image.size
            for top, bottom in ((0, height // 3), (height // 3, 2 * height // 3), (2 * height // 3, height)):
                crop = image.crop((0, top, width, bottom))
                chalk = sum(1 for red, green, blue in crop.getdata() if red > 180 and green > 160 and blue > 140)
                self.assertGreater(chalk, 20)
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
            port=5001,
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

            def upload_image(self, image: bytes) -> str:
                self.uploaded = image
                return "asset-1"

            def create_lesson(self, **kwargs):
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
            self.assertEqual(body["video_id"], "plate-1")
            self.assertNotIn("plates", body)
            self.assertEqual(len(client.calls), 1)
            self.assertEqual(client.created["steps"][0]["speech"], "Hello from the edited script.")
            self.assertEqual(client.created["avatar_id"], SAMPLE_AVATAR_ID)
            self.assertEqual(client.created["voice_id"], SAMPLE_VOICE_ID)
            self.assertEqual(client.created["engine"], "avatar_iv")
            self.assertEqual(client.created["steps"][0]["motion"], POINT_MOTION)
            self.assertEqual(client.created["asset_id"], "asset-1")
            self.assertTrue(client.uploaded.startswith(b"\x89PNG"))
            self.assertNotIn(b"green-screen", page.data)

            finished = http.get(f"/api/videos/{body['id']}")
            self.assertEqual(finished.status_code, 200)
            self.assertEqual(finished.get_json()["local_url"], f"/downloads/{body['id']}.mp4")

            triple = http.post(
                "/api/generate",
                json={"script_text": SAMPLE_PROMPT, "original_prompt": SAMPLE_PROMPT},
            )
            self.assertEqual(triple.status_code, 200)
            self.assertEqual(len(client.calls), 2)
            self.assertEqual(triple.get_json()["video_id"], "plate-2")
            speeches = [step["speech"] for step in client.created["steps"]]
            self.assertIn("Step 1. momentum is mass times velocity.", speeches[0])
            self.assertIn("Step 2. force changes momentum.", speeches[1])
            self.assertIn("Step 3. the cradle keeps moving.", speeches[2])
            self.assertEqual(
                [step["motion"] for step in client.created["steps"]],
                [
                    "Right index finger aimed at the upper left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the upper left.",
                    "Right index finger aimed at the middle left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the middle left.",
                    "Right index finger aimed at the lower left of the frame, arm extended to that spot. IMPORTANT: Ensure the arm is aimed towards the lower left.",
                ],
            )

            long_script = " ".join(f"word{index}" for index in range(40))
            clipped = http.post(
                "/api/generate",
                json={"script_text": long_script, "original_prompt": "Explain momentum."},
            )
            self.assertEqual(clipped.status_code, 200)
            self.assertTrue(clipped.get_json()["clipped"])
            self.assertEqual(len(client.created["steps"][0]["speech"].rstrip(".").split()), 20)
            self.assertTrue((Path(directory) / "review.json").is_file())
            history = Path(directory) / "history"
            reviews = sorted(history.glob("*-review.json"))
            lessons = sorted(history.glob("*-lesson.mp4"))
            self.assertEqual(len(reviews), 4)
            self.assertEqual(len(lessons), 1)
            self.assertTrue(reviews[0].name[:19] <= reviews[-1].name[:19])
            note = json.loads(lessons[0].with_suffix(".json").read_text())
            self.assertIn("saved_at", note)
            self.assertEqual(note["file"], lessons[0].name)
            self.assertEqual(note["script_text"], "Hello from the edited script.")
            self.assertEqual(note["video_id"], "plate-1")
            self.assertEqual(note["motion"], POINT_MOTION)
            again = http.get(f"/api/videos/{body['id']}")
            self.assertEqual(again.status_code, 200)
            self.assertEqual(len(list(history.glob("*-lesson.mp4"))), 1)


class ArchiveTests(unittest.TestCase):
    def test_same_second_keeps_both_copies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source = folder / "lesson.mp4"
            source.write_bytes(b"mp4")
            with patch("expressive_avatars.archive.timestamp", return_value="2026-12-04T17-58-00"):
                first = archive_lesson(folder, source, {"script_text": "First.", "motion": "Point."})
                second = archive_lesson(folder, source, {"script_text": "Second.", "motion": "Point lower."})
                review = archive_record(folder, "review", {"script_text": "Notes."})
            self.assertEqual(first.name, "2026-12-04T17-58-00-lesson.mp4")
            self.assertEqual(second.name, "2026-12-04T17-58-00-2-lesson.mp4")
            self.assertEqual(first.read_bytes(), b"mp4")
            sidecar = json.loads(second.with_suffix(".json").read_text())
            self.assertEqual(sidecar["script_text"], "Second.")
            self.assertEqual(sidecar["file"], second.name)
            self.assertTrue(sidecar["saved_at"])
            self.assertEqual(review.name, "2026-12-04T17-58-00-review.json")
            self.assertEqual(json.loads(review.read_text())["script_text"], "Notes.")


if __name__ == "__main__":
    unittest.main()
