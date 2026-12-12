"""Audio-first TTS so word timestamps exist before any video render (Phase 2).

Backends:
- elevenlabs (when ELEVENLABS_API_KEY is set)
- heygen voice is deferred to the plate itself; this module then force-aligns
- offline: silent WAV sized from word count (for tests / draft preview)
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from expressive_avatars.scripting import WORDS_PER_SECOND
from expressive_avatars.timeline import WordStamp, estimate_word_timestamps, force_align_words


@dataclass
class SpeechAudio:
    path: Path
    duration: float
    words: list[WordStamp]
    backend: str


def synthesize(
    script: str,
    dest: Path,
    *,
    voice_id: str = "",
    backend: str | None = None,
) -> SpeechAudio:
    """Write speech audio for `script` to `dest` and return word timestamps."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    chosen = (backend or _default_backend()).lower()
    if chosen == "elevenlabs":
        return _elevenlabs(script, dest, voice_id=voice_id)
    if chosen == "silent":
        return _silent(script, dest)
    # Default offline path used when no paid TTS is configured.
    return _silent(script, dest)


def _default_backend() -> str:
    if os.getenv("ELEVENLABS_API_KEY", "").strip() and not os.getenv("ELEVENLABS_API_KEY", "").startswith("your-"):
        return "elevenlabs"
    return "silent"


def _silent(script: str, dest: Path) -> SpeechAudio:
    words = [w for w in (script or "").split() if w]
    duration = max(1.0, len(words) / WORDS_PER_SECOND)
    rate = 24000
    n = int(rate * duration)
    # Soft tone bursts on word onsets so lip-sync proxies have something to correlate.
    stamps = estimate_word_timestamps(script, duration)
    samples = []
    for i in range(n):
        t = i / rate
        amp = 0.0
        for stamp in stamps:
            if stamp.start <= t <= stamp.end:
                # Quiet voiced-ish tone during each word.
                amp = 0.12 * math.sin(2 * math.pi * 180 * t)
                break
        samples.append(int(max(-32767, min(32767, amp * 32767))))
    with wave.open(str(dest), "w") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    return SpeechAudio(path=dest, duration=duration, words=stamps, backend="silent")


def _elevenlabs(script: str, dest: Path, *, voice_id: str) -> SpeechAudio:
    import requests

    api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    voice = voice_id or os.getenv("ELEVENLABS_VOICE_ID", "").strip() or "21m00Tcm4TlvDq8ikWAM"
    response = requests.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice}",
        headers={"xi-api-key": api_key, "Accept": "audio/mpeg", "Content-Type": "application/json"},
        json={"text": script, "model_id": "eleven_multilingual_v2"},
        timeout=120,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"ElevenLabs TTS failed with HTTP {response.status_code}.")
    mp3 = dest.with_suffix(".mp3")
    mp3.write_bytes(response.content)
    # Transcode to wav for alignment.
    wav = dest if dest.suffix.lower() == ".wav" else dest.with_suffix(".wav")
    completed = subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3), "-ac", "1", "-ar", "24000", str(wav)],
        capture_output=True, check=False,
    )
    if completed.returncode != 0 or not wav.is_file():
        raise RuntimeError("ffmpeg could not decode ElevenLabs audio.")
    duration = _duration(wav)
    words = force_align_words(script, wav, duration=duration)
    return SpeechAudio(path=wav, duration=duration, words=words, backend="elevenlabs")


def _duration(path: Path) -> float:
    completed = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=False,
    )
    try:
        return float(json.loads(completed.stdout)["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return 0.0


def mux_audio_onto_video(video: Path, audio: Path, dest: Path) -> Path:
    """Replace (or add) the audio track on `video` with `audio`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video), "-i", str(audio),
            "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-c:a", "aac",
            "-shortest",
            str(dest),
        ],
        capture_output=True, check=False,
    )
    if completed.returncode != 0 or not dest.is_file():
        detail = (completed.stderr or b"").decode("utf-8", errors="replace")[-400:]
        raise RuntimeError(detail or "ffmpeg could not mux audio onto video.")
    return dest
