"""Local review page for the sample-avatar MVP."""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from expressive_avatars.archive import archive_lesson, archive_record, now_iso
from expressive_avatars.bert_prompt import PromptRejected, get_identifier
from expressive_avatars.blackboard import draw_blackboard
from expressive_avatars.config import Settings
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.scripting import ensure_allowed, lesson_steps, video_title

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_DOWNLOADS = threading.Lock()


def create_app(settings: Settings | None = None, identifier=None, client=None, assembler=None) -> Flask:
    settings = settings or Settings.from_env()
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024

    def model():
        if identifier is not None:
            return identifier
        return get_identifier(
            model_name=settings.bert_model,
            device=settings.bert_device,
            action_threshold=settings.action_threshold,
            object_threshold=settings.object_threshold,
        )

    def api():
        if client is not None:
            return client
        return HeyGenClient(settings.api_key)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/config")
    def public_config():
        return jsonify(
            {
                "avatar_id": settings.avatar_id,
                "avatar_name": settings.avatar_name,
                "voice_id": settings.voice_id,
                "engine": settings.engine,
                "max_seconds": settings.max_seconds,
                "background": settings.background,
                "aspect_ratio": settings.aspect_ratio,
                "resolution": settings.resolution,
                "model": settings.bert_model,
            }
        )

    @app.post("/api/refine")
    def refine():
        payload = request.get_json(silent=True) or {}
        try:
            review = model().analyze(payload.get("prompt", ""))
        except PromptRejected as exc:
            return jsonify({"error": str(exc)}), 400
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"error": str(exc)}), 500
        _write_review(settings.output_dir, review)
        return jsonify(review)

    @app.post("/api/generate")
    def generate():
        payload = request.get_json(silent=True) or {}
        script = (payload.get("script_text") or "").strip()
        if not script:
            return jsonify({"error": "Refine a prompt and keep a script before generating."}), 400
        try:
            ensure_allowed(script)
            original = payload.get("original_prompt") or script
            ensure_allowed(original)
        except PromptRejected as exc:
            return jsonify({"error": str(exc)}), 400

        steps, clipped = lesson_steps(script, settings.max_seconds)
        if not steps:
            return jsonify({"error": "The script has no text to put on the blackboard."}), 400
        script = " ".join(step["speech"] for step in steps)
        review = {
            "original_prompt": original,
            "script_text": script,
            "direction_notes": [step["motion"] for step in steps],
            "overlay_text": [step["board"] for step in steps],
            "steps": steps,
            "actions": payload.get("actions") or [],
            "objects": payload.get("objects") or [],
        }
        _write_review(settings.output_dir, review)
        title = payload.get("title") or video_title(original)
        try:
            asset_id = api().upload_image(draw_blackboard(steps))
            created = api().create_lesson(
                steps=steps,
                avatar_id=settings.avatar_id,
                voice_id=settings.voice_id,
                title=title,
                asset_id=asset_id,
                aspect_ratio=settings.aspect_ratio,
                resolution=settings.resolution,
                engine=settings.engine,
            )
        except HeyGenError as exc:
            return jsonify(_render_meta(script, clipped, settings.max_seconds, error=str(exc))), 400
        video_id = created.get("id")
        if not video_id:
            return jsonify(
                _render_meta(
                    script,
                    clipped,
                    settings.max_seconds,
                    error="HeyGen did not return a video id.",
                )
            ), 400
        job_id = uuid.uuid4().hex
        _write_job(
            settings.output_dir,
            {
                "id": job_id,
                "status": "processing",
                "steps": steps,
                "video_id": video_id,
                "script_text": script,
                "clipped": clipped,
            },
        )
        return jsonify(
            {
                "id": job_id,
                "status": "processing",
                "video_id": video_id,
                **_render_meta(script, clipped, settings.max_seconds),
            }
        )

    @app.get("/api/videos/<video_id>")
    def video_status(video_id: str):
        if _VIDEO_ID.fullmatch(video_id) is None:
            abort(404)
        job = _read_job(settings.output_dir, video_id)
        if job is not None:
            return jsonify(_lesson_status(settings, api(), job))
        try:
            video = api().retrieve_video(video_id)
        except HeyGenError as exc:
            return jsonify({"error": str(exc)}), 400
        download_url = video.get("video_url")
        if video.get("status") == "completed" and download_url:
            destination = settings.output_dir / f"{video_id}.mp4"
            with _DOWNLOADS:
                if not destination.exists():
                    try:
                        api().download(download_url, destination)
                    except HeyGenError as exc:
                        return jsonify({"error": str(exc), "id": video_id, "status": "completed"}), 502
                    archive_lesson(
                        settings.output_dir,
                        destination,
                        {"video_id": video_id, "status": video.get("status")},
                    )
            video = dict(video)
            video["local_url"] = f"/downloads/{video_id}.mp4"
        return jsonify(video)

    @app.get("/downloads/<name>")
    def saved_video(name: str):
        if Path(name).name != name or not name.endswith(".mp4") or _VIDEO_ID.fullmatch(name[:-4]) is None:
            abort(404)
        if not (settings.output_dir / name).is_file():
            abort(404)
        return send_from_directory(settings.output_dir, name)

    return app


def _lesson_status(settings: Settings, client, job: dict) -> dict:
    job_id = job["id"]
    destination = settings.output_dir / f"{job_id}.mp4"
    if job.get("status") == "completed" and destination.is_file():
        return {"id": job_id, "status": "completed", "local_url": f"/downloads/{job_id}.mp4"}
    if job.get("status") == "failed":
        return {"id": job_id, "status": "failed", "failure_message": job.get("error") or "The lesson failed."}
    video_id = job.get("video_id")
    if not video_id:
        return {"id": job_id, "status": "failed", "failure_message": "The lesson has no video."}
    try:
        video = client.retrieve_video(video_id)
    except HeyGenError as exc:
        return {"id": job_id, "status": "failed", "error": str(exc), "failure_message": str(exc)}
    status = video.get("status")
    if status == "failed":
        message = video.get("failure_message") or "HeyGen marked the lesson as failed."
        job["status"] = "failed"
        job["error"] = message
        _write_job(settings.output_dir, job)
        return {"id": job_id, "status": "failed", "failure_message": message}
    if status != "completed" or not video.get("video_url"):
        return {
            "id": job_id,
            "status": "processing",
            "detail": "The lesson is still rendering.",
        }

    with _DOWNLOADS:
        if destination.is_file():
            return {"id": job_id, "status": "completed", "local_url": f"/downloads/{job_id}.mp4"}
        try:
            client.download(video["video_url"], destination)
        except (HeyGenError, OSError, RuntimeError) as exc:
            return {"id": job_id, "status": "processing", "detail": str(exc)}
        archive_lesson(settings.output_dir, destination, _lesson_meta(job))
    job["status"] = "completed"
    job["saved_at"] = now_iso()
    _write_job(settings.output_dir, job)
    return {"id": job_id, "status": "completed", "local_url": f"/downloads/{job_id}.mp4"}


def _job_path(output_dir: Path, job_id: str) -> Path:
    return output_dir / "jobs" / f"{job_id}.json"


def _write_job(output_dir: Path, job: dict) -> None:
    path = _job_path(output_dir, job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(job, indent=2) + "\n")


def _read_job(output_dir: Path, job_id: str) -> dict | None:
    path = _job_path(output_dir, job_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _lesson_meta(job: dict) -> dict:
    steps = job.get("steps") or []
    motion = ""
    if steps and isinstance(steps[0], dict):
        motion = steps[0].get("motion") or ""
    return {
        "job_id": job.get("id"),
        "video_id": job.get("video_id"),
        "script_text": job.get("script_text"),
        "motion": motion,
        "steps": steps,
    }


def _write_review(output_dir: Path, review: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    archive_record(output_dir, "review", review)


def _render_meta(script: str, clipped: bool, max_seconds: int, error: str | None = None) -> dict:
    meta = {"script_text": script, "clipped": clipped, "max_seconds": max_seconds}
    if error:
        meta["error"] = error
    return meta
