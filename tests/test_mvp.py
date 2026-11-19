"""Tests for prompt review, footage checks, and the Synthesia request."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from expressive_avatars.bert_prompt import ActionIdentifier
from expressive_avatars.catalog import ACTIONS
from expressive_avatars.config import Settings
from expressive_avatars.footage import validate_footage
from expressive_avatars.scripting import PromptRejected, speak_equation
from expressive_avatars.synthesia_client import SynthesiaClient, SynthesiaError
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
        review = identifier.analyze(
            "Walk to the blackboard and write the equation F = ma. "
            "Momentum is mass times velocity. "
            "Then demonstrate a Newton's cradle."
        )
        labels = {item["label"] for item in review["actions"]}
        objects = {item["label"] for item in review["objects"]}
        self.assertIn("walk", labels)
        self.assertIn("write", labels)
        self.assertIn("demonstrate", labels)
        self.assertIn("blackboard", objects)
        self.assertIn("newton's cradle", objects)
        self.assertEqual(review["overlay_text"], ["F = ma"])
        self.assertIn('alias="F equals m a"', review["script_text"])
        self.assertIn("Let me show you the newton's cradle.", review["script_text"])
        self.assertNotIn("Walk to the blackboard", review["script_text"])
        self.assertIn("Momentum is mass times velocity.", review["script_text"])
        self.assertTrue(review["direction_notes"])

    def test_paraphrase_matches_by_embedding(self) -> None:
        sentence = "The instructor approaches the slate and marks the relation."
        phrase = ACTIONS["write"][0]
        identifier = ActionIdentifier(
            AlignedEmbedder({sentence, phrase}),
            action_threshold=0.35,
            model_name="aligned",
        )
        review = identifier.analyze(sentence)
        self.assertEqual([item["label"] for item in review["actions"]], ["write"])
        self.assertFalse(review["actions"][0]["lexical"])
        self.assertIn(sentence, review["script_text"])
        self.assertIn('<break time="1s"/>', review["script_text"])

    def test_special_characters_are_escaped(self) -> None:
        identifier = ActionIdentifier(OrthogonalEmbedder(), model_name="orthogonal")
        review = identifier.analyze("Compare a < b & c.")
        self.assertIn("a &lt; b &amp; c.", review["script_text"])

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


class FootageTests(unittest.TestCase):
    def test_valid_clip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.mp4"
            path.write_bytes(b"not-a-real-video")
            report = validate_footage(path, probe=lambda _path: 125)
        self.assertTrue(report.ok)
        self.assertEqual(report.errors, [])
        self.assertTrue(report.warnings)

    def test_short_clip_and_bad_extension(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.txt"
            path.write_bytes(b"hello")
            report = validate_footage(path, probe=lambda _path: 12, max_bytes=4)
        self.assertFalse(report.ok)
        self.assertTrue(any("mp4" in error for error in report.errors))
        self.assertTrue(any("1 to 5 minutes" in error for error in report.errors))
        self.assertTrue(any("2 GB" in error for error in report.errors))

    def test_missing_duration_is_a_warning(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.mov"
            path.write_bytes(b"clip")
            report = validate_footage(path, probe=lambda _path: None)
        self.assertTrue(report.ok)
        self.assertTrue(any("ffprobe" in warning for warning in report.warnings))


class SynthesiaTests(unittest.TestCase):
    def test_create_video_payload(self) -> None:
        with patch("expressive_avatars.synthesia_client.requests.request") as request:
            request.return_value.status_code = 201
            request.return_value.json.return_value = {"id": "vid-1", "status": "in_progress"}
            video = SynthesiaClient("test-key").create_video(
                script_text="Hello there.",
                avatar_id="avatar-1",
                background="white_studio",
                title="Momentum",
            )
        self.assertEqual(video["id"], "vid-1")
        _, kwargs = request.call_args
        self.assertEqual(kwargs["headers"]["Authorization"], "test-key")
        clip = kwargs["json"]["input"][0]
        self.assertEqual(clip["avatar"], "avatar-1")
        self.assertEqual(clip["scriptText"], "Hello there.")
        self.assertNotIn("avatarSettings", clip)
        self.assertTrue(kwargs["json"]["test"])

    def test_api_error_is_raised(self) -> None:
        with patch("expressive_avatars.synthesia_client.requests.request") as request:
            request.return_value.status_code = 403
            request.return_value.json.return_value = {"error": "Forbidden", "context": "wrong key"}
            with self.assertRaises(SynthesiaError) as caught:
                SynthesiaClient("bad").retrieve_video("missing")
        self.assertIn("Forbidden", str(caught.exception))
        self.assertIn("wrong key", str(caught.exception))

    def test_missing_key_does_not_call_the_network(self) -> None:
        with patch("expressive_avatars.synthesia_client.requests.request") as request:
            with self.assertRaises(SynthesiaError):
                SynthesiaClient("").create_video(
                    script_text="Hello",
                    avatar_id="avatar-1",
                    background="white_studio",
                    title="Lesson",
                )
        request.assert_not_called()

    def test_download_does_not_send_the_api_key(self) -> None:
        with patch("expressive_avatars.synthesia_client.requests.get") as get:
            get.return_value.__enter__.return_value.status_code = 200
            get.return_value.__enter__.return_value.iter_content.return_value = [b"mp4"]
            with tempfile.TemporaryDirectory() as directory:
                SynthesiaClient("secret").download("https://cdn.example/video", Path(directory) / "clip.mp4")
        _, kwargs = get.call_args
        self.assertNotIn("headers", kwargs)


class WebTests(unittest.TestCase):
    def _settings(self, directory: Path) -> Settings:
        return Settings(
            api_key="",
            avatar_id="avatar-1",
            background="white_studio",
            test=True,
            visibility="private",
            aspect_ratio="16:9",
            voice="",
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
                self.created = None

            def create_video(self, **kwargs):
                self.created = kwargs
                return {"id": "vid-1", "status": "in_progress"}

            def retrieve_video(self, video_id: str) -> dict:
                return {"id": video_id, "status": "in_progress"}

        with tempfile.TemporaryDirectory() as directory:
            client = Client()
            app = create_app(self._settings(Path(directory)), identifier=Identifier(), client=client)
            http = app.test_client()
            page = http.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"Refine with BERT", page.data)

            refined = http.post("/api/refine", json={"prompt": "Explain momentum."})
            self.assertEqual(refined.status_code, 200)
            self.assertEqual(refined.get_json()["script_text"], "Hello from the review.")

            generated = http.post(
                "/api/generate",
                json={"script_text": "Hello from the edited script.", "original_prompt": "Explain momentum."},
            )
            self.assertEqual(generated.status_code, 200)
            self.assertEqual(generated.get_json()["id"], "vid-1")
            self.assertEqual(client.created["script_text"], "Hello from the edited script.")
            self.assertTrue((Path(directory) / "review.json").is_file())


if __name__ == "__main__":
    unittest.main()
