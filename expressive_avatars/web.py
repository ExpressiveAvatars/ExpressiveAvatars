"""Local review page for the sample-avatar MVP."""

from __future__ import annotations

import json
import re
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from expressive_avatars.bert_prompt import PromptRejected, get_identifier
from expressive_avatars.composite import CompositeError, assemble_lesson
from expressive_avatars.config import Settings
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.scene.director import SceneDirector
from expressive_avatars.scene.plan import fallback_plan, validate_plan
from expressive_avatars.scene.render import integrate_lesson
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

    def director():
        return SceneDirector(settings.anthropic_api_key, settings.anthropic_model)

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
                "scene_integration": settings.scene_integration,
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
        if settings.scene_integration and review.get("steps"):
            # One Claude call per refine (offline rules without a key). The plan is shown in the
            # review step so the user sees the board and props before any HeyGen credits are spent.
            labels = [item.get("label", "") for item in review.get("objects") or [] if isinstance(item, dict)]
            review["scene"] = director().plan(review["steps"], labels, review.get("original_prompt", ""))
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
        scene = None
        if settings.scene_integration and payload.get("scene_integration", True):
            # The browser sends the plan back, so it is untrusted. Re-validate against the real steps.
            try:
                scene = validate_plan(payload.get("scene"), steps, source=(payload.get("scene") or {}).get("source", "offline"))
            except (ValueError, AttributeError):
                scene = fallback_plan(steps, [item.get("label", "") for item in review["objects"] if isinstance(item, dict)])
            review["scene"] = scene
        _write_review(settings.output_dir, review)
        title = payload.get("title") or video_title(original)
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
            return jsonify(_render_meta(script, clipped, settings.max_seconds, error=str(exc))), 400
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
                "scene": scene,
            },
        )
        return jsonify(
            {
                "id": job_id,
                "status": "processing",
                "plates": [plate["video_id"] for plate in plates],
                **_render_meta(script, clipped, settings.max_seconds),
            }
        )

    @app.get("/api/videos/<video_id>")
    def video_status(video_id: str):
        if _VIDEO_ID.fullmatch(video_id) is None:
            abort(404)
        job = _read_job(settings.output_dir, video_id)
        if job is not None:
            return jsonify(_lesson_status(settings, api(), job, assembler))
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


def _write_review(output_dir: Path, review: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
def _lesson_status(settings: Settings, client, job: dict, assembler) -> dict:
    job_id = job["id"]
    destination = settings.output_dir / f"{job_id}.mp4"
    if job.get("status") == "completed" and destination.is_file():
        return {"id": job_id, "status": "completed", "local_url": f"/downloads/{job_id}.mp4", "quality": job.get("quality", [])}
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
            if assembler is not None:
                chosen = assembler
            else:
                chosen = integrate_lesson if job.get("scene") else assemble_lesson
            extra = {"scene": job["scene"]} if job.get("scene") else {}
            result = chosen(paths, job["steps"], destination, **extra)
            if isinstance(result, dict) and result.get("quality"):
                job["quality"] = result["quality"]
        except (HeyGenError, CompositeError, OSError) as exc:
            return {"id": job_id, "status": "processing", "detail": str(exc)}
    job["status"] = "completed"
    _write_job(settings.output_dir, job)
    return {"id": job_id, "status": "completed", "local_url": f"/downloads/{job_id}.mp4", "quality": job.get("quality", [])}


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


def _render_meta(script: str, clipped: bool, max_seconds: int, error: str | None = None) -> dict:
    meta = {"script_text": script, "clipped": clipped, "max_seconds": max_seconds}
    if error:
        meta["error"] = error
    return meta
