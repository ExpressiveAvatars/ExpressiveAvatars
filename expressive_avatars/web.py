"""Local web app: three Claude prompt stages, expressive green-screen plates, and the chalk-board scene."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from expressive_avatars.archive import archive_lesson, archive_record, now_iso
from expressive_avatars.composite import CompositeError, assemble_lesson
from expressive_avatars.config import Settings
from expressive_avatars.frontier_prompt import FrontierPrompter, FrontierPromptError
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.scene.director import SceneDirector
from expressive_avatars.scene.plan import fallback_plan, validate_plan
from expressive_avatars.scene.render import integrate_lesson
from expressive_avatars.scripting import (
    PromptRejected,
    ensure_allowed,
    lesson_steps,
    normalize_steps,
    video_title,
)

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_DOWNLOADS = threading.Lock()
_MAX_COMPOSITE_ATTEMPTS = 3


def create_app(
    settings: Settings | None = None,
    prompter=None,
    client=None,
    assembler=None,
    scene_director=None,
) -> Flask:
    settings = settings or Settings.from_env()
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    jobs_lock = threading.Lock()
    active_jobs: dict[str, threading.Thread] = {}
    job_details: dict[str, str] = {}

    def frontier() -> FrontierPrompter:
        if prompter is not None:
            return prompter
        return FrontierPrompter(settings.anthropic_api_key, model=settings.anthropic_model)

    def api():
        if client is not None:
            return client
        return HeyGenClient(settings.api_key)

    def director():
        if scene_director is not None:
            return scene_director
        return SceneDirector(settings.anthropic_api_key, settings.anthropic_model)

    def handle_prompt_call(fn):
        try:
            return jsonify(fn())
        except (PromptRejected, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        except FrontierPromptError as exc:
            return jsonify({"error": str(exc)}), 502

    @app.get("/")
    def home():
        return render_template("home.html")

    @app.get("/studio")
    def studio():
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
                "model": settings.anthropic_model,
                "claude_enabled": bool(getattr(frontier(), "enabled", True)),
                "scene_integration": settings.scene_integration,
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
            plan = frontier().build_video_prompt(description, actions_text, max_seconds=max_seconds)
            if settings.scene_integration and plan.get("steps"):
                # One Claude call plans the board and props (offline rules without a key). It is
                # shown in the review so the user sees the scene before any HeyGen credits are spent.
                plan["scene"] = director().plan(plan["steps"], [], description)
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
            "model": settings.anthropic_model,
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
        scene = None
        if settings.scene_integration and payload.get("scene_integration", True):
            # The browser sends the plan back, so it is untrusted. Re-validate against the real steps.
            try:
                scene = validate_plan(
                    payload.get("scene"), steps, source=(payload.get("scene") or {}).get("source", "offline")
                )
            except (ValueError, AttributeError):
                scene = fallback_plan(steps, [])
            review["scene"] = scene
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
                "title": title,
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
                **_render_meta(script, clipped, max_seconds, steps=steps),
            }
        )

    @app.get("/api/videos/<video_id>")
    def video_status(video_id: str):
        if _VIDEO_ID.fullmatch(video_id) is None:
            abort(404)
        job = _read_job(settings.output_dir, video_id)
        if job is not None:
            return jsonify(
                _lesson_status(
                    settings,
                    api(),
                    job,
                    assembler,
                    jobs_lock=jobs_lock,
                    active_jobs=active_jobs,
                    job_details=job_details,
                )
            )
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


def _completed_payload(job_id: str, job: dict) -> dict:
    return {
        "id": job_id,
        "status": "completed",
        "local_url": f"/downloads/{job_id}.mp4",
        "quality": job.get("quality", []),
    }


def _failed_payload(job_id: str, job: dict) -> dict:
    return {
        "id": job_id,
        "status": "failed",
        "failure_message": job.get("error") or "A plate failed.",
    }


def _run_composite(
    settings: Settings,
    client,
    job: dict,
    plates: list[dict],
    assembler,
    *,
    jobs_lock: threading.Lock,
    active_jobs: dict[str, threading.Thread],
    job_details: dict[str, str],
) -> None:
    job_id = job["id"]
    destination = settings.output_dir / f"{job_id}.mp4"
    try:
        with _DOWNLOADS:
            if not destination.is_file():
                with jobs_lock:
                    job_details[job_id] = "Downloading green-screen plates..."
                paths = []
                for plate, video in zip(job["plates"], plates):
                    path = settings.output_dir / f"{plate['video_id']}.mp4"
                    if not path.is_file():
                        client.download(video["video_url"], path)
                    paths.append(path)
                with jobs_lock:
                    job_details[job_id] = f"Compositing {len(paths)} step(s) onto the chalkboard..."
                if assembler is not None:
                    chosen = assembler
                else:
                    chosen = integrate_lesson if job.get("scene") else assemble_lesson
                extra = {"scene": job["scene"]} if job.get("scene") else {}
                result = chosen(paths, job["steps"], destination, **extra)
                if isinstance(result, dict) and result.get("quality"):
                    job["quality"] = result["quality"]
                try:
                    archive_lesson(settings.output_dir, destination, _lesson_meta(job))
                except OSError:
                    pass  # The history copy is a convenience. The lesson itself is already saved.
        job["status"] = "completed"
        job["saved_at"] = now_iso()
        _write_job(settings.output_dir, job)
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc) or "Lesson compositing failed."
        _write_job(settings.output_dir, job)
    finally:
        with jobs_lock:
            active_jobs.pop(job_id, None)
            job_details.pop(job_id, None)


def _lesson_status(
    settings: Settings,
    client,
    job: dict,
    assembler,
    *,
    jobs_lock: threading.Lock | None = None,
    active_jobs: dict[str, threading.Thread] | None = None,
    job_details: dict[str, str] | None = None,
) -> dict:
    job_id = job["id"]
    destination = settings.output_dir / f"{job_id}.mp4"
    if job.get("status") == "completed" and destination.is_file():
        return _completed_payload(job_id, job)
    if job.get("status") == "failed":
        return _failed_payload(job_id, job)

    jobs_lock = jobs_lock or threading.Lock()
    active_jobs = active_jobs if active_jobs is not None else {}
    job_details = job_details if job_details is not None else {}

    with jobs_lock:
        worker = active_jobs.get(job_id)
        if worker is not None and worker.is_alive():
            return {
                "id": job_id,
                "status": "processing",
                "detail": job_details.get(job_id, "Compositing lesson onto the chalkboard..."),
            }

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

    with jobs_lock:
        worker = active_jobs.get(job_id)
        if worker is not None and worker.is_alive():
            return {
                "id": job_id,
                "status": "processing",
                "detail": job_details.get(job_id, "Compositing lesson onto the chalkboard..."),
            }
        latest = _read_job(settings.output_dir, job_id) or job
        if latest.get("status") == "completed" and destination.is_file():
            return _completed_payload(job_id, latest)
        if latest.get("status") == "failed":
            return _failed_payload(job_id, latest)

        attempts = int(latest.get("composite_attempts", 0))
        if attempts >= _MAX_COMPOSITE_ATTEMPTS:
            latest["status"] = "failed"
            latest["error"] = (
                "Compositing stopped after repeated server restarts (likely out of memory). "
                "Try HEYGEN_RESOLUTION=720p or fewer steps."
            )
            _write_job(settings.output_dir, latest)
            return _failed_payload(job_id, latest)

        latest["composite_attempts"] = attempts + 1
        _write_job(settings.output_dir, latest)
        job_details[job_id] = "Starting background composite..."
        worker = threading.Thread(
            target=_run_composite,
            args=(settings, client, latest, plates, assembler),
            kwargs={
                "jobs_lock": jobs_lock,
                "active_jobs": active_jobs,
                "job_details": job_details,
            },
            daemon=True,
        )
        active_jobs[job_id] = worker
        worker.start()

    # Let fast local/mocked composites finish in the same request while returning promptly for
    # multi-step ffmpeg renders so proxy timeouts cannot pile up duplicate requests.
    worker.join(timeout=0.5)
    latest = _read_job(settings.output_dir, job_id) or latest
    if latest.get("status") == "completed" and destination.is_file():
        return _completed_payload(job_id, latest)
    if latest.get("status") == "failed":
        return _failed_payload(job_id, latest)
    with jobs_lock:
        detail = job_details.get(job_id, "Compositing lesson onto the chalkboard...")
    return {"id": job_id, "status": "processing", "detail": detail}


def _lesson_meta(job: dict) -> dict:
    return {
        "job_id": job.get("id"),
        "title": job.get("title"),
        "plates": [plate.get("video_id") for plate in job.get("plates") or []],
        "script_text": job.get("script_text"),
        "steps": job.get("steps") or [],
        "scene": job.get("scene"),
        "quality": job.get("quality", []),
    }


def _job_path(output_dir: Path, job_id: str) -> Path:
    return output_dir / "jobs" / f"{job_id}.json"


def _write_job(output_dir: Path, job: dict) -> None:
    path = _job_path(output_dir, job["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(job, indent=2) + "\n")
    os.replace(tmp, path)


def _read_job(output_dir: Path, job_id: str) -> dict | None:
    path = _job_path(output_dir, job_id)
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _write_review(output_dir: Path, review: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "review.json").write_text(json.dumps(review, indent=2) + "\n")
    archive_record(output_dir, "review", review)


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
