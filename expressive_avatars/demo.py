"""Lightweight Railway demo: prompt in → sample lesson video out."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_from_directory

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
DEMO_VIDEO = STATIC / "demo" / "lesson.mp4"

# In-memory demo jobs (enough for a public demo; no external APIs).
_JOBS: dict[str, dict] = {}
_DEMO_SECONDS = 4.0


def create_demo_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(ROOT / "templates"),
        static_folder=str(STATIC),
        static_url_path="/static",
    )
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    @app.get("/")
    def index():
        return render_template("demo.html")

    @app.get("/health")
    def health():
        return jsonify({"ok": True, "demo_video": DEMO_VIDEO.is_file()})

    @app.post("/api/demo/generate")
    def generate():
        payload = request.get_json(silent=True) or {}
        prompt = (payload.get("prompt") or payload.get("brief") or "").strip()
        if len(prompt) < 3:
            return jsonify({"error": "Describe a lesson first."}), 400
        if len(prompt) > 800:
            return jsonify({"error": "Keep the lesson under 800 characters."}), 400
        if not DEMO_VIDEO.is_file():
            return jsonify({"error": "Demo video is missing on the server."}), 500

        job_id = uuid.uuid4().hex
        _JOBS[job_id] = {
            "id": job_id,
            "status": "processing",
            "prompt": prompt,
            "started": time.monotonic(),
            "video_url": "/static/demo/lesson.mp4",
            "title": _title_from_prompt(prompt),
        }
        return jsonify({"id": job_id, "status": "processing", "detail": "Storyboarding your lesson…"})

    @app.get("/api/demo/status/<job_id>")
    def status(job_id: str):
        job = _JOBS.get(job_id)
        if job is None:
            return jsonify({"error": "Unknown job."}), 404
        elapsed = time.monotonic() - float(job["started"])
        if elapsed < _DEMO_SECONDS:
            detail = _progress_detail(elapsed / _DEMO_SECONDS)
            return jsonify(
                {
                    "id": job_id,
                    "status": "processing",
                    "detail": detail,
                    "progress": min(0.95, elapsed / _DEMO_SECONDS),
                }
            )
        job["status"] = "completed"
        return jsonify(
            {
                "id": job_id,
                "status": "completed",
                "detail": "Your lesson is ready.",
                "progress": 1,
                "video_url": job["video_url"],
                "title": job["title"],
                "prompt": job["prompt"],
            }
        )

    @app.get("/demo-video")
    def demo_video():
        if not DEMO_VIDEO.is_file():
            return jsonify({"error": "Missing demo video."}), 404
        return send_from_directory(DEMO_VIDEO.parent, DEMO_VIDEO.name, mimetype="video/mp4")

    return app


def _title_from_prompt(prompt: str) -> str:
    words = [w for w in prompt.replace("\n", " ").split(" ") if w][:8]
    title = " ".join(words).rstrip(".,;:")
    return title[:72] or "Your lesson"


def _progress_detail(t: float) -> str:
    if t < 0.25:
        return "Planning the board and talking points…"
    if t < 0.5:
        return "Blocking avatar gestures…"
    if t < 0.75:
        return "Rendering the lesson plate…"
    return "Compositing the final cut…"
