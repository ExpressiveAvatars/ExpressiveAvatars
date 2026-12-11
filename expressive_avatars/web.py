"""Local review page for the sample-avatar MVP."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory

from expressive_avatars.composite import CompositeError, assemble_lesson
from expressive_avatars.config import Settings
from expressive_avatars.heygen_client import HeyGenClient, HeyGenError
from expressive_avatars.refine import refine_prompt
from expressive_avatars.scene.director import MAX_CUE_CHARS, DirectorUnavailable, SceneDirector
from expressive_avatars.scene.plan import MAX_STEPS, clean_text, fallback_plan, validate_plan
from expressive_avatars.scene.render import integrate_lesson
from expressive_avatars.scripting import (
    PromptRejected,
    build_steps,
    ensure_allowed,
    lesson_steps,
    strip_step_marks,
    video_title,
)
from expressive_avatars.timeline import build_timeline, continuous_script
from expressive_avatars.jobs import Job, JobStore, JobWorker, input_cache_key
from expressive_avatars.pipeline import build_pipeline_fns

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_DOWNLOADS = threading.Lock()
_ASSEMBLE = threading.Lock()
_log = logging.getLogger(__name__)

MAX_VIDEO_SECONDS = 120
MAX_EDITED_STEP_CHARS = 400
_PIPELINE_RENDERERS = frozenset({"mimic", "pose", "synthetic", "pose_video"})


def create_app(settings: Settings | None = None, director=None, client=None, assembler=None) -> Flask:
    settings = settings or Settings.from_env()
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024
    store = JobStore(settings.output_dir)
    # Assembly runs on a background thread once plates are ready (Phase 3).
    _assembling: set[str] = set()
    # Pose / MimicMotion path owns the full render→composite pipeline.
    render_fn, lipsync_fn, composite_fn, qa_fn = build_pipeline_fns(settings, client=client)
    pipeline_worker = JobWorker(
        store,
        render_fn=render_fn,
        lipsync_fn=lipsync_fn,
        composite_fn=composite_fn,
        qa_fn=qa_fn,
    )

    def api():
        if client is not None:
            return client
        return HeyGenClient(settings.api_key)

    def planner():
        if director is not None:
            return director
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
                "model": settings.anthropic_model,
                "scene_integration": settings.scene_integration,
                "expressiveness": settings.expressiveness,
                "avatar_kind": settings.avatar_kind,
                "continuous_take": settings.continuous_take,
                "renderer": settings.renderer,
            }
        )

    @app.post("/api/describe")
    def describe():
        payload = request.get_json(silent=True) or {}
        brief = (payload.get("brief") or "").strip()
        if not brief:
            return jsonify({"error": "Write a topic first."}), 400
        try:
            ensure_allowed(brief)
            description = planner().describe(brief)
        except PromptRejected as exc:
            return jsonify({"error": str(exc)}), 400
        except DirectorUnavailable as exc:
            _log.warning("Description help unavailable: %s", exc)
            return jsonify({"error": "Writing help isn't available right now. You can write the description yourself."}), 503
        return jsonify({"description": description})

    @app.post("/api/suggest-actions")
    def suggest_actions():
        payload = request.get_json(silent=True) or {}
        description = (payload.get("description") or "").strip()
        if not description:
            return jsonify({"error": "Describe your lesson first."}), 400
        try:
            ensure_allowed(description)
            actions = planner().suggest_actions(description)
        except PromptRejected as exc:
            return jsonify({"error": str(exc)}), 400
        except DirectorUnavailable as exc:
            _log.warning("Action suggestions unavailable: %s", exc)
            return jsonify({"error": "Suggestions aren't available right now. You can write the steps yourself."}), 503
        lines = [
            f"Step {a['step']}: {a['board_text']}" + (f" — {a['pointing_action']}" if a["pointing_action"] else "")
            for a in actions
        ]
        return jsonify({"actions": actions, "actions_text": "\n".join(lines)})

    @app.post("/api/refine")
    def refine():
        payload = request.get_json(silent=True) or {}
        try:
            max_seconds = _parse_max_seconds(payload.get("max_seconds"), settings.max_seconds)
            # One Claude call per refine (offline rules without a key). The plan is shown in the
            # review step so the user sees the board and props before any HeyGen credits are spent.
            review = refine_prompt(
                payload.get("description") or payload.get("prompt") or "",
                planner(),
                max_seconds=max_seconds,
                scene_integration=settings.scene_integration,
                actions=payload.get("actions_text") or "",
            )
        except (PromptRejected, ValueError) as exc:
            return jsonify({"error": str(exc)}), 400
        _write_review(settings.output_dir, review)
        return jsonify(review)

    @app.post("/api/draft")
    def draft_preview():
        """Free synthetic draft: TTS + pose skeleton avatar, no HeyGen credits."""
        payload = request.get_json(silent=True) or {}
        try:
            max_seconds = _parse_max_seconds(payload.get("max_seconds"), min(8, settings.max_seconds))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        edited, _renumber = _edited_steps(payload.get("steps"))
        if not edited:
            return jsonify({"error": "Add what the presenter should say first."}), 400
        try:
            for step in edited:
                ensure_allowed(f"{step['text']} {step['cue']}")
            steps, _clipped = build_steps(edited, max_seconds)
        except PromptRejected as exc:
            return jsonify({"error": str(exc)}), 400
        scene = None
        if settings.scene_integration:
            try:
                scene = validate_plan(payload.get("scene"), steps, source="draft")
            except (ValueError, AttributeError):
                scene = fallback_plan(steps)
        script = continuous_script(steps)
        timeline = build_timeline(steps, scene=scene)
        job_id = uuid.uuid4().hex
        work = settings.output_dir / f"{job_id}-draft"
        work.mkdir(parents=True, exist_ok=True)
        try:
            from expressive_avatars.motion import plan_motion
            from expressive_avatars.renderers.pose_video import PoseVideoRenderer
            from expressive_avatars.renderers.base import RenderRequest
            from expressive_avatars.tts import synthesize

            speech = synthesize(script, work / "speech.wav", backend="silent")
            timeline = build_timeline(
                steps, duration=min(speech.duration, float(max_seconds)), words=speech.words, scene=scene
            )
            targets = {s.get("index", i + 1): (0.28, 0.40) for i, s in enumerate(steps)}
            pose = plan_motion(timeline, width=640, height=360, fps=12.0, targets=targets)
            result = PoseVideoRenderer(backend="synthetic").render(
                RenderRequest(
                    script_text=script,
                    audio_path=speech.path,
                    timeline=timeline,
                    pose_track=pose,
                    work_dir=work,
                )
            )
            dest = settings.output_dir / f"{job_id}.mp4"
            dest.write_bytes(result.plate.read_bytes())
        except Exception as exc:  # noqa: BLE001
            _log.warning("Draft preview failed: %s", exc)
            return jsonify({"error": "Draft preview failed. Please try again."}), 500
        return jsonify(
            {
                "id": job_id,
                "status": "completed",
                "local_url": f"/downloads/{job_id}.mp4",
                "timeline": timeline.to_dict(),
                "draft": True,
            }
        )

    @app.post("/api/generate")
    def generate():
        payload = request.get_json(silent=True) or {}
        try:
            max_seconds = _parse_max_seconds(payload.get("max_seconds"), settings.max_seconds)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        script = (payload.get("script_text") or "").strip()
        edited, renumber = _edited_steps(payload.get("steps"))
        if not edited and not script:
            return jsonify({"error": "Add what the presenter should say before creating the video."}), 400
        try:
            for text in [script] + [f"{step['text']} {step['cue']}" for step in edited]:
                ensure_allowed(text)
            original = payload.get("original_prompt") or script or " ".join(step["text"] for step in edited)
            ensure_allowed(original)
        except PromptRejected as exc:
            return jsonify({"error": str(exc)}), 400

        client_scene = payload.get("scene")
        if edited:
            steps, clipped = build_steps(edited, max_seconds)
            client_scene = _renumber_scene(client_scene, renumber)
        else:
            steps, clipped = lesson_steps(script, max_seconds)
        if not steps:
            return jsonify({"error": "Add what the presenter should say before creating the video."}), 400
        script = continuous_script(steps)
        motion = steps[0]["motion"] if steps else ""
        provisional = build_timeline(steps, scene=None)
        review = {
            "original_prompt": original,
            "script_text": script,
            "direction_notes": [motion],
            "overlay_text": [step["board"] for step in steps],
            "steps": steps,
            "max_seconds": max_seconds,
            "timeline": provisional.to_dict(),
        }
        scene = None
        if settings.scene_integration and payload.get("scene_integration", True):
            # The browser sends the plan back, so it is untrusted. Re-validate against the real steps.
            try:
                scene = validate_plan(client_scene, steps, source=(client_scene or {}).get("source", "offline"))
            except (ValueError, AttributeError):
                scene = fallback_plan(steps)
            review["scene"] = scene
            review["timeline"] = build_timeline(steps, scene=scene).to_dict()
        _write_review(settings.output_dir, review)
        title = payload.get("title") or video_title(original)
        job_id = uuid.uuid4().hex
        cache_key = input_cache_key(
            script_text=script,
            avatar_id=settings.avatar_id,
            motion_prompt=motion,
            scene=scene,
            timeline=review.get("timeline"),
            resolution=settings.resolution,
            renderer=settings.renderer,
            appearance_image=settings.mimic_appearance_image,
        )
        hit = store.cache_hit(cache_key)
        if hit is not None:
            dest = settings.output_dir / f"{job_id}.mp4"
            dest.write_bytes(hit.read_bytes())
            _write_job(
                settings.output_dir,
                {
                    "id": job_id,
                    "status": "completed",
                    "steps": steps,
                    "plates": [],
                    "script_text": script,
                    "clipped": clipped,
                    "scene": scene,
                    "timeline": review.get("timeline"),
                    "continuous": settings.continuous_take,
                    "renderer": settings.renderer,
                    "cache_key": cache_key,
                    "detail": "Served from cache.",
                },
            )
            return jsonify(
                {
                    "id": job_id,
                    "status": "completed",
                    "local_url": f"/downloads/{job_id}.mp4",
                    "cached": True,
                    "renderer": settings.renderer,
                    **_render_meta(script, clipped, max_seconds),
                }
            )

        # MimicMotion / synthetic pose path: plan IK poses and render via JobWorker.
        if settings.renderer in _PIPELINE_RENDERERS:
            if settings.renderer == "mimic":
                backend = (settings.mimic_backend or "replicate").strip().lower()
                if backend == "runpod":
                    if not settings.runpod_api_key or not settings.runpod_mimic_endpoint_id:
                        return jsonify(
                            _render_meta(
                                script,
                                clipped,
                                max_seconds,
                                error=(
                                    "MimicMotion (RunPod) needs RUNPOD_API_KEY and "
                                    "RUNPOD_MIMIC_ENDPOINT_ID in .env."
                                ),
                            )
                        ), 400
                elif not settings.replicate_api_token:
                    return jsonify(
                        _render_meta(
                            script,
                            clipped,
                            max_seconds,
                            error=(
                                "MimicMotion needs REPLICATE_API_TOKEN in .env "
                                "(get one at https://replicate.com/account/api-tokens)."
                            ),
                        )
                    ), 400
            job = Job(
                id=job_id,
                status="queued",
                steps=steps,
                scene=scene,
                timeline=review.get("timeline"),
                script_text=script,
                plates=[],
                continuous=True,
                renderer=settings.renderer,
                cache_key=cache_key,
                detail="Planning pointing poses…",
            )
            pipeline_worker.enqueue(job)
            return jsonify(
                {
                    "id": job_id,
                    "status": "processing",
                    "plates": [],
                    "renderer": settings.renderer,
                    "detail": "Rendering MimicMotion plate with aimed pointing…",
                    **_render_meta(script, clipped, max_seconds),
                }
            )

        plates = []
        try:
            if settings.continuous_take:
                # One continuous green-screen take for the whole lesson.
                created = api().create_plate(
                    script_text=script,
                    avatar_id=settings.avatar_id,
                    voice_id=settings.voice_id,
                    title=title,
                    aspect_ratio=settings.aspect_ratio,
                    resolution=settings.resolution,
                    engine=settings.engine,
                    motion_prompt=motion,
                    expressiveness=settings.expressiveness,
                )
                if not created.get("id"):
                    raise HeyGenError(0, "HeyGen did not return a video id for a green-screen plate.")
                plates.append({"video_id": created["id"], "index": 0})
            else:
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
                        expressiveness=settings.expressiveness,
                    )
                    if not created.get("id"):
                        raise HeyGenError(0, "HeyGen did not return a video id for a green-screen plate.")
                    plates.append({"video_id": created["id"], "index": step["index"]})
        except HeyGenError as exc:
            _log.warning("Video request failed: %s", exc)
            error = "We couldn't start your video. Please try again."
            return jsonify(_render_meta(script, clipped, max_seconds, error=error)), 400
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
                "timeline": review.get("timeline"),
                "continuous": settings.continuous_take,
                "renderer": "heygen",
                "cache_key": cache_key,
            },
        )
        return jsonify(
            {
                "id": job_id,
                "status": "processing",
                "plates": [plate["video_id"] for plate in plates],
                "renderer": "heygen",
                **_render_meta(script, clipped, max_seconds),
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
                    settings, api(), job, assembler, assembling=_assembling, store=store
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
        raise ValueError("Video length must be a whole number of seconds.") from exc
    if not 1 <= value <= MAX_VIDEO_SECONDS:
        raise ValueError(f"Video length must be between 1 and {MAX_VIDEO_SECONDS} seconds.")
    return value


def _edited_steps(raw) -> tuple[list[dict], dict[int, int]]:
    """Steps as edited on the review screen, numbered 1..n, and a map from their old numbers."""
    edited: list[dict] = []
    renumber: dict[int, int] = {}
    for position, item in enumerate(raw if isinstance(raw, list) else [], start=1):
        if not isinstance(item, dict):
            continue
        text = strip_step_marks(clean_text(item.get("text"), MAX_EDITED_STEP_CHARS))
        if not text:
            continue
        old = item.get("index") if isinstance(item.get("index"), int) else position
        renumber[old] = len(edited) + 1
        edited.append({"index": len(edited) + 1, "text": text, "cue": clean_text(item.get("cue"), MAX_CUE_CHARS)})
        if len(edited) == MAX_STEPS:
            break
    return edited, renumber


def _renumber_scene(scene, renumber: dict[int, int]):
    """Keep the board plan lined up with the steps when an emptied step was dropped."""
    if not isinstance(scene, dict) or not isinstance(scene.get("steps"), list):
        return scene
    kept = [
        {**item, "index": renumber[item["index"]]}
        for item in scene["steps"]
        if isinstance(item, dict) and isinstance(item.get("index"), int) and item["index"] in renumber
    ]
    return {**scene, "steps": kept}


def _lesson_status(settings: Settings, client, job: dict, assembler, *, assembling=None, store=None) -> dict:
    job_id = job["id"]
    destination = settings.output_dir / f"{job_id}.mp4"
    # Prefer the on-disk job file so MimicMotion pipeline status stays fresh.
    if store is not None:
        loaded = store.load(job_id)
        if loaded is not None:
            job = loaded.to_dict()
    else:
        refreshed = _read_job(settings.output_dir, job_id)
        if refreshed is not None:
            job = refreshed

    if job.get("status") == "completed" and destination.is_file():
        return {
            "id": job_id,
            "status": "completed",
            "local_url": f"/downloads/{job_id}.mp4",
            "quality": job.get("quality", []),
            "renderer": job.get("renderer") or settings.renderer,
        }
    if job.get("status") == "failed":
        return {
            "id": job_id,
            "status": "failed",
            "failure_message": job.get("error") or "A plate failed.",
            "renderer": job.get("renderer") or settings.renderer,
        }

    # Pose / MimicMotion jobs never poll HeyGen plates.
    if (job.get("renderer") or "") in _PIPELINE_RENDERERS or (
        job.get("status") in {"queued", "rendering", "lipsync", "compositing", "qa"}
        and not (job.get("plates") or [])
    ):
        mimic_detail = (
            "Calling RunPod MimicMotion… cold start + inference can take several minutes."
            if (settings.mimic_backend or "replicate").strip().lower() == "runpod"
            else "Calling Replicate MimicMotion… inference can take several minutes."
        )
        detail = job.get("detail") or {
            "queued": "Waiting to start…",
            "rendering": mimic_detail,
            "lipsync": "Applying lip-sync…",
            "compositing": "Compositing board and props…",
            "qa": "Running quality checks…",
        }.get(job.get("status") or "", "Finishing your video…")
        # Rewrite stale RunPod copy from jobs started before the Replicate switch.
        if (
            (job.get("renderer") or settings.renderer) == "mimic"
            and (settings.mimic_backend or "replicate").strip().lower() != "runpod"
            and isinstance(detail, str)
            and "RunPod" in detail
        ):
            detail = mimic_detail
        return {
            "id": job_id,
            "status": "processing",
            "detail": detail,
            "renderer": job.get("renderer") or settings.renderer,
        }

    if job.get("status") in {"compositing", "lipsync", "qa"}:
        return {"id": job_id, "status": "processing", "detail": job.get("detail") or "Finishing your video…"}

    plates = []
    ready = 0
    plate_list = job.get("plates") or []
    for plate in plate_list:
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
    if ready < len(plate_list):
        detail = (
            "Rendering continuous take…"
            if job.get("continuous") and len(plate_list) == 1
            else f"Creating step {ready + 1} of {len(plate_list)}…"
        )
        return {"id": job_id, "status": "processing", "detail": detail}

    if destination.is_file():
        return {"id": job_id, "status": "completed", "local_url": f"/downloads/{job_id}.mp4", "quality": job.get("quality", [])}

    # Tests inject a fast assembler — run it inline. Production uses a background thread.
    assembling = assembling if assembling is not None else set()
    if assembler is not None:
        _assemble_job(settings, client, job, assembler, plates, store, assembling)
        job = _read_job(settings.output_dir, job_id) or job
        if job.get("status") == "completed" and destination.is_file():
            return {
                "id": job_id,
                "status": "completed",
                "local_url": f"/downloads/{job_id}.mp4",
                "quality": job.get("quality", []),
            }
        return {"id": job_id, "status": job.get("status", "failed"), "failure_message": job.get("error")}

    with _ASSEMBLE:
        if job_id not in assembling:
            assembling.add(job_id)
            thread = threading.Thread(
                target=_assemble_job,
                args=(settings, client, job, assembler, plates, store, assembling),
                daemon=True,
            )
            thread.start()
    return {"id": job_id, "status": "processing", "detail": job.get("detail") or "Compositing board and props…"}


def _assemble_job(settings, client, job, assembler, plates, store, assembling) -> None:
    job_id = job["id"]
    destination = settings.output_dir / f"{job_id}.mp4"
    try:
        job["status"] = "compositing"
        job["detail"] = "Compositing board and props…"
        _write_job(settings.output_dir, job)
        with _DOWNLOADS:
            if destination.is_file():
                job["status"] = "completed"
                _write_job(settings.output_dir, job)
                return
            paths = []
            for plate, video in zip(job["plates"], plates):
                path = settings.output_dir / f"{plate['video_id']}.mp4"
                if not path.is_file():
                    client.download(video["video_url"], path)
                paths.append(path)
            if assembler is not None:
                chosen = assembler
            else:
                chosen = integrate_lesson if job.get("scene") or job.get("continuous") else assemble_lesson
            extra = {}
            if job.get("scene"):
                extra["scene"] = job["scene"]
            # Do not pass the provisional timeline — integrate_lesson re-aligns
            # from the finished plate duration and (when available) word stamps.
            job["status"] = "qa"
            job["detail"] = "Running quality checks…"
            _write_job(settings.output_dir, job)
            result = chosen(paths, job["steps"], destination, **extra)
            if isinstance(result, dict) and result.get("quality"):
                job["quality"] = result["quality"]
            # Append Phase 0 report on the finished file.
            try:
                from expressive_avatars.quality import evaluate_video

                report = evaluate_video(destination).to_dict()
                job.setdefault("quality", []).append(report)
            except Exception:  # noqa: BLE001
                pass
            if store is not None and job.get("cache_key") and destination.is_file():
                store.cache_store(job["cache_key"], destination)
        job["status"] = "completed"
        job["detail"] = "Done."
        _write_job(settings.output_dir, job)
    except (HeyGenError, CompositeError, OSError) as exc:
        _log.warning("Lesson %s could not be assembled: %s", job_id, exc)
        job["status"] = "failed"
        job["error"] = str(exc)
        job["detail"] = str(exc)
        _write_job(settings.output_dir, job)
    finally:
        assembling.discard(job_id)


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
