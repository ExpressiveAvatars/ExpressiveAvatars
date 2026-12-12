"""Lesson timeline: every board, speech, and motion event with an exact time.

The board compositor, motion planner, and avatar renderer all read from the same
timeline so chalk write-ons, pointing, and speech stay locked together.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


@dataclass
class WordStamp:
    word: str
    start: float
    end: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TimelineEvent:
    """A timed event on the lesson timeline."""

    kind: str  # step_start | board_write | board_highlight | prop_appear | point | stress
    t: float
    step_index: int = 1
    payload: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "t": self.t, "step_index": self.step_index, "payload": self.payload}


@dataclass
class LessonTimeline:
    """Continuous schedule for one lesson take."""

    duration: float
    script_text: str
    words: list[WordStamp] = field(default_factory=list)
    events: list[TimelineEvent] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "duration": self.duration,
            "script_text": self.script_text,
            "words": [w.to_dict() for w in self.words],
            "events": [e.to_dict() for e in self.events],
            "steps": self.steps,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> LessonTimeline:
        words = [
            WordStamp(word=w["word"], start=float(w["start"]), end=float(w["end"]))
            for w in raw.get("words") or []
            if isinstance(w, dict) and "word" in w
        ]
        events = [
            TimelineEvent(
                kind=e["kind"],
                t=float(e["t"]),
                step_index=int(e.get("step_index") or 1),
                payload=dict(e.get("payload") or {}),
            )
            for e in raw.get("events") or []
            if isinstance(e, dict) and "kind" in e
        ]
        return cls(
            duration=float(raw.get("duration") or 0.0),
            script_text=str(raw.get("script_text") or ""),
            words=words,
            events=events,
            steps=list(raw.get("steps") or []),
        )

    def events_of(self, kind: str) -> list[TimelineEvent]:
        return [e for e in self.events if e.kind == kind]

    def active_step_at(self, t: float) -> int:
        """Step index active at time t (1-based)."""
        starts = sorted(self.events_of("step_start"), key=lambda e: e.t)
        current = starts[0].step_index if starts else 1
        for event in starts:
            if event.t <= t:
                current = event.step_index
            else:
                break
        return current

    def stressed_words_near(self, t: float, window: float = 0.15) -> list[WordStamp]:
        return [w for w in self.words if abs((w.start + w.end) / 2 - t) <= window]


def estimate_word_timestamps(script: str, duration: float) -> list[WordStamp]:
    """Uniform word timing when force-alignment is unavailable."""
    words = [w for w in (script or "").split() if w]
    if not words or duration <= 0:
        return []
    # Leave a short lead-in and tail so speech doesn't slam into the cut.
    lead = min(0.25, duration * 0.05)
    usable = max(duration - 2 * lead, duration * 0.85)
    slot = usable / len(words)
    stamps = []
    for i, word in enumerate(words):
        start = lead + i * slot
        end = start + slot * 0.85
        stamps.append(WordStamp(word=word, start=round(start, 3), end=round(min(end, duration), 3)))
    return stamps


def force_align_words(script: str, audio_path, duration: float | None = None) -> list[WordStamp]:
    """Force-align `script` to audio. Falls back to uniform timing.

    Tries faster-whisper word timestamps when installed; otherwise estimates.
    """
    from pathlib import Path

    path = Path(audio_path) if audio_path is not None else None
    if path is not None and path.is_file():
        aligned = _whisper_align(script, path)
        if aligned:
            return aligned
    dur = duration
    if dur is None and path is not None and path.is_file():
        dur = _audio_duration(path)
    return estimate_word_timestamps(script, float(dur or 0.0))


def _audio_duration(path) -> float:
    import json
    import subprocess

    completed = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "json", str(path),
        ],
        capture_output=True, text=True, check=False,
    )
    try:
        return float(json.loads(completed.stdout)["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return 0.0


def _whisper_align(script: str, path) -> list[WordStamp] | None:
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return None
    try:
        model = WhisperModel("tiny", device="cpu", compute_type="int8")
        segments, _info = model.transcribe(str(path), word_timestamps=True)
        stamps: list[WordStamp] = []
        for segment in segments:
            for word in getattr(segment, "words", None) or []:
                text = (getattr(word, "word", "") or "").strip()
                if not text:
                    continue
                stamps.append(
                    WordStamp(
                        word=text,
                        start=float(getattr(word, "start", 0.0) or 0.0),
                        end=float(getattr(word, "end", 0.0) or 0.0),
                    )
                )
        return stamps or None
    except Exception:
        return None


def build_timeline(
    steps: list[dict],
    *,
    duration: float | None = None,
    words: list[WordStamp] | None = None,
    script_text: str | None = None,
    scene: dict | None = None,
) -> LessonTimeline:
    """Build a continuous lesson timeline from step speech and optional word stamps.

    When `duration` / `words` are missing, times are estimated from word counts
    at WORDS_PER_SECOND so a preview timeline exists before the plate returns.
    """
    from expressive_avatars.scripting import WORDS_PER_SECOND

    script = script_text if script_text is not None else " ".join(
        step.get("speech") or step.get("text") or "" for step in steps
    )
    script = " ".join(script.split())

    if words is None:
        # Provisional durations from word counts.
        step_durations = []
        for step in steps:
            speech = step.get("speech") or step.get("text") or ""
            n = max(1, len(speech.split()))
            step_durations.append(n / WORDS_PER_SECOND)
        total = sum(step_durations)
        duration = float(duration if duration is not None else total)
        if total > 0 and duration != total:
            scale = duration / total
            step_durations = [d * scale for d in step_durations]
        words = estimate_word_timestamps(script, duration)
    else:
        duration = float(duration if duration is not None else (words[-1].end if words else 0.0))
        # Split duration across steps by speech word share.
        step_durations = []
        for step in steps:
            speech = step.get("speech") or step.get("text") or ""
            n = max(1, len(speech.split()))
            step_durations.append(n)
        total_words = sum(step_durations) or 1
        step_durations = [duration * (n / total_words) for n in step_durations]

    events: list[TimelineEvent] = []
    t = 0.0
    scene_steps = {s.get("index"): s for s in (scene or {}).get("steps", []) if isinstance(s, dict)}

    for i, (step, step_dur) in enumerate(zip(steps, step_durations)):
        index = int(step.get("index") or (i + 1))
        events.append(TimelineEvent(kind="step_start", t=round(t, 3), step_index=index))
        # Board text begins writing shortly after the step starts.
        events.append(
            TimelineEvent(
                kind="board_write",
                t=round(t + min(0.2, step_dur * 0.1), 3),
                step_index=index,
                payload={"title": (scene_steps.get(index) or {}).get("title", f"Step {index}")},
            )
        )
        events.append(
            TimelineEvent(
                kind="board_highlight",
                t=round(t + min(0.45, step_dur * 0.25), 3),
                step_index=index,
                payload={"highlight": (scene_steps.get(index) or {}).get("highlight", 0)},
            )
        )
        events.append(
            TimelineEvent(
                kind="point",
                t=round(t + min(0.55, step_dur * 0.3), 3),
                step_index=index,
                payload={"hold": min(1.2, step_dur * 0.4)},
            )
        )
        plan_step = scene_steps.get(index) or {}
        for pi, prop in enumerate(plan_step.get("props") or []):
            events.append(
                TimelineEvent(
                    kind="prop_appear",
                    t=round(t + step_dur * (0.22 if pi == 0 else 0.38), 3),
                    step_index=index,
                    payload={"kind": prop.get("kind"), "index": pi},
                )
            )
        t += step_dur

    # Stress events on content words (skip tiny glue words).
    glue = {"a", "an", "the", "to", "of", "and", "or", "is", "are", "on", "in", "for", "with"}
    for word in words:
        cleaned = word.word.strip(".,!?;:\"'").lower()
        if cleaned and cleaned not in glue and len(cleaned) > 2:
            events.append(
                TimelineEvent(
                    kind="stress",
                    t=round((word.start + word.end) / 2, 3),
                    payload={"word": word.word},
                )
            )

    events.sort(key=lambda e: (e.t, e.kind))
    return LessonTimeline(
        duration=round(float(duration), 3),
        script_text=script,
        words=words,
        events=events,
        steps=list(steps),
    )


def continuous_script(steps: list[dict], *, labeled: bool = False) -> str:
    """Join step speech into one continuous narration without spoken 'Step N.' markers."""
    parts = []
    for step in steps:
        text = (step.get("speech") or step.get("text") or "").strip()
        # Strip a leading "Step N." if a labeled builder put one there.
        if not labeled:
            import re
            text = re.sub(r"^step\s+\d+\.\s*", "", text, flags=re.IGNORECASE).strip()
        if text:
            parts.append(text)
    return " ".join(parts)
