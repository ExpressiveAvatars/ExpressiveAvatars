"""Local 3-stage prototype web app backed by GPT-6 Luna and HeyGen Avatar IV."""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from expressive_avatars.composite import CompositeError, assemble_lesson
from expressive_avatars.config import Settings
from expressive_avatars.frontier_prompt import FrontierPrompter, OpenAIPromptError
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.scripting import (
    PromptRejected,
    ensure_allowed,
    lesson_steps,
    normalize_steps,
    video_title,
)

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_DOWNLOADS = threading.Lock()


def create_app(settings: Settings | None = None, prompter=None, client=None, assembler=None) -> Flask:
    settings = settings or Settings.from_env()
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024

    def frontier() -> FrontierPrompter:
        if prompter is not None:
            return prompter
        return FrontierPrompter(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            reasoning_effort=settings.openai_reasoning_effort,
        )

    def api():
        if client is not None:
            return client
        return HeyGenClient(settings.api_key)

    def handle_prompt_call(fn):
        try:
            return jsonify(fn())
        except (PromptRejected, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        except OpenAIPromptError as exc:
            return jsonify({"error": str(exc)}), 502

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
                "openai_model": settings.openai_model,
            }
        )

    @app.post("/api/describe")
    def describe():
        payload = request.get_json(silent=True) or {}
        brief = payload.get("brief") or payload.get("description") or ""
        return handle_prompt_call(lambda: frontier().expand_description(brief))

    @app.post("/api/suggest-actions")
    def suggest_actions():
        payload = request.get_json(silent=True) or {}
        description = payload.get("description") or ""
        return handle_prompt_call(lambda: frontier().suggest_actions(description))

    @app.post("/api/build-prompt")
    def build_prompt():
        payload = request.get_json(silent=True) or {}
        description = payload.get("description") or ""
        actions_text = payload.get("actions_text") or ""
        try:
            max_seconds = _parse_max_seconds(payload.get("max_seconds"), settings.max_seconds)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        def run():
            plan = frontier().build_video_prompt(
                description,
                actions_text,
                max_seconds=max_seconds,
            )
            _write_review(settings.output_dir, plan)
            return plan

        return handle_prompt_call(run)

    @app.post("/api/generate")
    def generate():
        payload = request.get_json(silent=True) or {}
        try:
            max_seconds = _parse_max_seconds(payload.get("max_seconds"), settings.max_seconds)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        description = (payload.get("description") or payload.get("original_prompt") or "").strip()
        actions_text = (payload.get("actions_text") or "").strip()
        video_prompt = (payload.get("video_prompt") or "").strip()
        raw_steps = payload.get("steps")
        script = (payload.get("script_text") or "").strip()

        try:
            for field_text in (description, actions_text, video_prompt, script):
                if field_text:
                    ensure_allowed(field_text)
            if isinstance(raw_steps, list):
                for item in raw_steps:
                    if isinstance(item, dict):
                        for key in ("board", "text", "speech", "motion"):
                            value = item.get(key)
                            if isinstance(value, str) and value:
                                ensure_allowed(value)
        except PromptRejected as exc:
            return jsonify({"error": str(exc)}), 400

        if isinstance(raw_steps, list) and raw_steps:
            steps, clipped = normalize_steps(raw_steps, max_seconds)
        elif script:
            steps, clipped = lesson_steps(script, max_seconds)
        else:
            return jsonify({"error": "Generate and review a video prompt before submitting."}), 400

        if not steps:
            return jsonify({"error": "The prompt has no blackboard steps or spoken text to render."}), 400

        script = " ".join(step["speech"] for step in steps)
        original = description or video_prompt or script
        review = {
            "model": settings.openai_model,
            "title": payload.get("title") or video_title(original),
            "description": description,
            "actions_text": actions_text,
            "video_prompt": video_prompt,
            "original_prompt": original,
            "script_text": script,
            "direction_notes": [step["motion"] for step in steps],
            "overlay_text": [step["board"] for step in steps],
            "steps": steps,
            "max_seconds": max_seconds,
        }
        _write_review(settings.output_dir, review)
        title = review["title"]
        plates = []
        try:
            for step in steps:
                created = api().create_plate(
                    script_text=step["speech"],
                    avatar_id=settings.avatar_id,
                    voice_id=settings.voice_id,
                    title=f"{title} step {step['index']}",
                    aspect_ratio=settings.aspect_ratio,
                    resolution=settings.resolution,
                    engine=settings.engine,
                    motion_prompt=step["motion"],
                )
                if not created.get("id"):
                    raise HeyGenError(0, "HeyGen did not return a video id for a green-screen plate.")
                plates.append({"video_id": created["id"], "index": step["index"]})
        except HeyGenError as exc:
            return jsonify(_render_meta(script, clipped, max_seconds, steps=steps, error=str(exc))), 400

        job_id = uuid.uuid4().hex
        _write_job(
            settings.output_dir,
            {
                "id": job_id,
                "status": "processing",
                "steps": steps,
                "plates": plates,
                "script_text": script,
                "clipped": clipped,
            },
        )
        return jsonify(
            {
                "id": job_id,
                "status": "processing",
                "plates": [plate["video_id"] for plate in plates],
                **_render_meta(script, clipped, max_seconds, steps=steps),
            }
        )

    @app.get("/api/videos/<video_id>")
    def video_status(video_id: str):
        if _VIDEO_ID.fullmatch(video_id) is None:
            abort(404)
        job = _read_job(settings.output_dir, video_id)
        if job is not None:
            return jsonify(_lesson_status(settings, api(), job, assembler or assemble_lesson))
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


def _parse_max_seconds(raw, default: int) -> int:
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("Duration limit must be a whole number of seconds.") from exc
    if value < 1 or value > 120:
        raise ValueError("Duration limit must be between 1 and 120 seconds.")
    return value


def _lesson_status(settings: Settings, client, job: dict, assembler) -> dict:
    job_id = job["id"]
    destination = settings.output_dir / f"{job_id}.mp4"
    if job.get("status") == "completed" and destination.is_file():
        return {"id": job_id, "status": "completed", "local_url": f"/downloads/{job_id}.mp4"}
    if job.get("status") == "failed":
        return {"id": job_id, "status": "failed", "failure_message": job.get("error") or "A plate failed."}

    plates = []
    ready = 0
    for plate in job["plates"]:
        try:
            video = client.retrieve_video(plate["video_id"])
        except HeyGenError as exc:
            return {"id": job_id, "status": "failed", "error": str(exc), "failure_message": str(exc)}
        plates.append(video)
        status = video.get("status")
        if status == "failed":
            message = video.get("failure_message") or "HeyGen marked a plate as failed."
            job["status"] = "failed"
            job["error"] = message
            _write_job(settings.output_dir, job)
            return {"id": job_id, "status": "failed", "failure_message": message}
        if status == "completed" and video.get("video_url"):
            ready += 1
    if ready < len(job["plates"]):
        return {
            "id": job_id,
            "status": "processing",
            "detail": f"Green-screen plate {ready + 1} of {len(job['plates'])} is still rendering.",
        }

    with _DOWNLOADS:
        if destination.is_file():
            return {"id": job_id, "status": "completed", "local_url": f"/downloads/{job_id}.mp4"}
        try:
            paths = []
            for plate, video in zip(job["plates"], plates):
                path = settings.output_dir / f"{plate['video_id']}.mp4"
                if not path.is_file():
                    client.download(video["video_url"], path)
                paths.append(path)
            assembler(paths, job["steps"], destination)
        except (HeyGenError, CompositeError, OSError) as exc:
            return {"id": job_id, "status": "processing", "detail": str(exc)}
    job["status"] = "completed"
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


def _write_review(output_dir: Path, review: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "review.json").write_text(json.dumps(review, indent=2) + "\n")


def _render_meta(
    script: str,
    clipped: bool,
    max_seconds: int,
    *,
    steps: list[dict] | None = None,
    error: str | None = None,
) -> dict:
    meta: dict = {"script_text": script, "clipped": clipped, "max_seconds": max_seconds}
    if steps is not None:
        meta["steps"] = steps
    if error:
        meta["error"] = error
    return meta
