"""Tests for the motion planner, TTS, renderers, jobs, and lip-sync proxy."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from expressive_avatars.jobs import Job, JobStore, JobWorker, input_cache_key
from expressive_avatars.lipsync import apply_lipsync
from expressive_avatars.motion import dwpose_image, export_pose_video, plan_motion, skeleton_image
from expressive_avatars.motion.planner import minimum_jerk, two_bone_ik
from expressive_avatars.renderers import get_renderer
from expressive_avatars.renderers.base import RenderRequest
from expressive_avatars.replicate_mimic import ReplicateMimicClient, ReplicateMimicError
from expressive_avatars.runpod_mimic import RunPodMimicClient, RunPodMimicError, _encode_media
from expressive_avatars.scripting import SAMPLE_PROMPT, build_steps, lesson_steps
from expressive_avatars.timeline import build_timeline
from expressive_avatars.tts import synthesize


class MotionPlannerTests(unittest.TestCase):
    def test_minimum_jerk_endpoints(self) -> None:
        self.assertAlmostEqual(minimum_jerk(0), 0.0)
        self.assertAlmostEqual(minimum_jerk(1), 1.0)
        self.assertGreater(minimum_jerk(0.5), 0.4)

    def test_ik_reaches_toward_target(self) -> None:
        elbow, wrist = two_bone_ik((100, 100), (40, 40), upper=50, lower=50)
        self.assertLess(wrist[0], 100)
        self.assertLess(wrist[1], 100)
        self.assertTrue(elbow)

    def test_plan_motion_has_frames_and_pointing(self) -> None:
        steps, _ = lesson_steps(SAMPLE_PROMPT, 10)
        timeline = build_timeline(steps, duration=3.0)
        track = plan_motion(timeline, width=320, height=180, fps=10.0, targets={1: (0.2, 0.3)})
        self.assertGreaterEqual(track.frame_count, 25)
        image = skeleton_image(track.joints[0], 320, 180)
        self.assertEqual(image.shape, (180, 320, 3))
        pose_map = dwpose_image(track.joints[0], 320, 180)
        self.assertEqual(pose_map.shape, (180, 320, 3))
        self.assertGreater(int(pose_map.max()), 0)

    def test_export_pose_video(self) -> None:
        steps, _ = lesson_steps(SAMPLE_PROMPT, 6)
        timeline = build_timeline(steps, duration=1.0)
        track = plan_motion(timeline, width=160, height=90, fps=8.0, targets={1: (0.25, 0.35)})
        with tempfile.TemporaryDirectory() as tmp:
            path = export_pose_video(track, Path(tmp) / "pose.mp4", style="dwpose")
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 100)

    def test_script_cleanup_midword_and_casing(self) -> None:
        steps, _ = build_steps(
            [
                {"index": 1, "text": "Let's measure momentum. When objects colli", "cue": ""},
                {"index": 2, "text": "force changes velocity", "cue": ""},
            ],
            20,
        )
        self.assertTrue(steps[0]["speech"].startswith("First, let's"))
        self.assertNotIn("colli", steps[0]["speech"].lower())
        self.assertIn("momentum", steps[0]["speech"].lower())


class ReplicateMimicClientTests(unittest.TestCase):
    def test_client_requires_token(self) -> None:
        with self.assertRaises(ReplicateMimicError):
            ReplicateMimicClient(api_token="")

    def test_render_writes_plate_from_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            appearance = Path(tmp) / "a.png"
            motion = Path(tmp) / "m.mp4"
            appearance.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
            motion.write_bytes(b"fake-mp4")
            dest = Path(tmp) / "out.mp4"
            client = ReplicateMimicClient(api_token="test-token", timeout_seconds=5)

            def fake_create(payload):
                return {
                    "id": "pred_1",
                    "status": "succeeded",
                    "output": "https://example.com/out.mp4",
                }

            def fake_get(url, headers=None, timeout=60):
                class _Resp:
                    status_code = 200
                    content = b"replicate-plate"

                    def json(self):
                        return {}

                return _Resp()

            client._create_prediction = fake_create  # type: ignore[method-assign]
            client._resolve_version = lambda: "fake-version"  # type: ignore[method-assign]
            client.upload_file = lambda path: f"https://example.com/{path.name}"  # type: ignore[method-assign]
            with patch("expressive_avatars.replicate_mimic.requests.get", side_effect=fake_get):
                out = client.render(
                    appearance_image=appearance,
                    motion_video=motion,
                    dest=dest,
                )
            self.assertEqual(out.read_bytes(), b"replicate-plate")

    def test_resolve_version_from_model(self) -> None:
        client = ReplicateMimicClient(api_token="test-token")

        class _Resp:
            status_code = 200

            def json(self):
                return {"latest_version": {"id": "abc123version"}}

        with patch("expressive_avatars.replicate_mimic.requests.get", return_value=_Resp()):
            self.assertEqual(client._resolve_version(), "abc123version")


class RunPodMimicClientTests(unittest.TestCase):
    def test_encode_media_data_uri(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ref.png"
            path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
            encoded = _encode_media(path)
            self.assertTrue(encoded.startswith("data:image/png;base64,"))

    def test_client_requires_keys(self) -> None:
        with self.assertRaises(RunPodMimicError):
            RunPodMimicClient(api_key="", endpoint_id="abc")

    def test_render_writes_plate_from_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            appearance = Path(tmp) / "a.png"
            pose = Path(tmp) / "p.mp4"
            appearance.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
            pose.write_bytes(b"fake-mp4")
            dest = Path(tmp) / "out.mp4"
            client = RunPodMimicClient(api_key="test-key", endpoint_id="ep123", timeout_seconds=5)

            class _Resp:
                status_code = 200

                def json(self):
                    import base64

                    return {
                        "status": "COMPLETED",
                        "output": {"video_base64": base64.b64encode(b"mimic-plate").decode("ascii")},
                    }

            original = client._runsync
            client._runsync = lambda payload: client._parse_job(_Resp())  # type: ignore[method-assign]
            try:
                out = client.render(
                    appearance_image=appearance,
                    pose_video=pose,
                    dest=dest,
                    sync=True,
                )
            finally:
                client._runsync = original  # type: ignore[method-assign]
            self.assertEqual(out.read_bytes(), b"mimic-plate")


class TtsAndRendererTests(unittest.TestCase):
    def test_silent_tts_and_pose_renderer(self) -> None:
        steps, _ = lesson_steps(SAMPLE_PROMPT, 6)
        timeline = build_timeline(steps, duration=2.0)
        with tempfile.TemporaryDirectory() as tmp:
            speech = synthesize(timeline.script_text, Path(tmp) / "speech.wav", backend="silent")
            self.assertTrue(speech.path.is_file())
            self.assertGreater(speech.duration, 0.5)
            pose = plan_motion(timeline, width=320, height=180, fps=8.0)
            renderer = get_renderer("pose")
            result = renderer.render(
                RenderRequest(
                    script_text=timeline.script_text,
                    audio_path=speech.path,
                    timeline=timeline,
                    pose_track=pose,
                    work_dir=Path(tmp) / "render",
                )
            )
            self.assertTrue(result.plate.is_file())
            synced = apply_lipsync(result.plate, speech.path, Path(tmp) / "lipsync.mp4")
            self.assertTrue(synced.path.is_file())
            self.assertEqual(synced.backend, "proxy")


class JobWorkerTests(unittest.TestCase):
    def test_cache_key_stable_and_worker_completes(self) -> None:
        key_a = input_cache_key(
            script_text="hello", avatar_id="a", motion_prompt="m", scene=None, timeline=None, resolution="720p"
        )
        key_b = input_cache_key(
            script_text="hello", avatar_id="a", motion_prompt="m", scene=None, timeline=None, resolution="720p"
        )
        self.assertEqual(key_a, key_b)

        with tempfile.TemporaryDirectory() as tmp:
            store = JobStore(Path(tmp))
            done = []

            def render_fn(job: Job) -> Path:
                path = Path(tmp) / "plate.mp4"
                path.write_bytes(b"fake")
                return path

            def composite_fn(plate: Path, job: Job) -> dict:
                dest = Path(tmp) / f"{job.id}.mp4"
                dest.write_bytes(plate.read_bytes())
                done.append(job.id)
                return {"dest": dest, "quality": [{"ok": True}]}

            worker = JobWorker(store, render_fn=render_fn, composite_fn=composite_fn)
            job = Job(id="abc123", script_text="hi", steps=[{"index": 1, "text": "hi"}])
            worker.enqueue(job)
            # Wait briefly for the daemon thread.
            import time

            for _ in range(50):
                loaded = store.load("abc123")
                if loaded and loaded.status == "completed":
                    break
                time.sleep(0.05)
            loaded = store.load("abc123")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.status, "completed")
            self.assertTrue((Path(tmp) / "abc123.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
