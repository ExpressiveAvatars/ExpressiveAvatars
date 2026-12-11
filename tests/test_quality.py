"""Tests for Phase 0 quality metrics and the lesson timeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from expressive_avatars.quality import (
    av_offset_ms,
    evaluate_video,
    StreamTiming,
)
from expressive_avatars.scripting import SAMPLE_PROMPT, lesson_steps
from expressive_avatars.timeline import (
    build_timeline,
    continuous_script,
    estimate_word_timestamps,
    LessonTimeline,
)


class AvOffsetTests(unittest.TestCase):
    def test_offset_and_mismatch(self) -> None:
        timing = StreamTiming(
            has_video=True,
            has_audio=True,
            video_start=0.021,
            audio_start=0.0,
            video_duration=10.5,
            audio_duration=10.6,
        )
        offset, mismatch = av_offset_ms(timing)
        self.assertAlmostEqual(offset, 21.0, places=1)
        self.assertAlmostEqual(mismatch, 100.0, places=1)


class TimelineTests(unittest.TestCase):
    def test_estimate_word_timestamps_cover_duration(self) -> None:
        stamps = estimate_word_timestamps("one two three four", 4.0)
        self.assertEqual(len(stamps), 4)
        self.assertGreaterEqual(stamps[0].start, 0.0)
        self.assertLessEqual(stamps[-1].end, 4.0)

    def test_build_timeline_emits_step_and_board_events(self) -> None:
        steps, _ = lesson_steps(SAMPLE_PROMPT, 10)
        timeline = build_timeline(steps, duration=9.0)
        self.assertAlmostEqual(timeline.duration, 9.0)
        kinds = {e.kind for e in timeline.events}
        self.assertIn("step_start", kinds)
        self.assertIn("board_write", kinds)
        self.assertIn("point", kinds)
        self.assertEqual(timeline.active_step_at(0.0), 1)
        self.assertEqual(timeline.active_step_at(timeline.duration), steps[-1]["index"])

    def test_continuous_script_strips_step_labels(self) -> None:
        steps = [
            {"index": 1, "speech": "Step 1. Momentum equals mass times velocity."},
            {"index": 2, "speech": "Step 2. Force changes momentum."},
        ]
        script = continuous_script(steps)
        self.assertNotIn("Step 1.", script)
        self.assertIn("Momentum equals", script)

    def test_timeline_round_trip(self) -> None:
        steps, _ = lesson_steps(SAMPLE_PROMPT, 10)
        timeline = build_timeline(steps, duration=6.0)
        restored = LessonTimeline.from_dict(timeline.to_dict())
        self.assertEqual(restored.duration, timeline.duration)
        self.assertEqual(len(restored.events), len(timeline.events))
        self.assertEqual(len(restored.words), len(timeline.words))


class EvaluateVideoTests(unittest.TestCase):
    def test_missing_file_is_flagged(self) -> None:
        report = evaluate_video(Path("/tmp/does-not-exist-ea.mp4"))
        self.assertTrue(report.flagged)
        self.assertTrue(report.warnings)

    def test_synthetic_plate_produces_report(self) -> None:
        from expressive_avatars.scene.synthetic import make_plate

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "plate.mp4"
            make_plate(dest, seconds=1.0, width=320, height=180, fps=10)
            report = evaluate_video(dest)
            self.assertEqual(report.path, str(dest))
            self.assertIn("has_video", report.streams)
            # Silent synthetic audio may yield a low or null lip score; just ensure it runs.
            self.assertIn(report.lip_sync_method, {"proxy", "unavailable", "syncnet"})


if __name__ == "__main__":
    unittest.main()
