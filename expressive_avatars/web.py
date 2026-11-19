"""Local review page for the personal-avatar MVP."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from expressive_avatars.bert_prompt import PromptRejected, get_identifier
from expressive_avatars.config import Settings
from expressive_avatars.footage import validate_footage
from expressive_avatars.scripting import ensure_allowed, video_description, video_title
from expressive_avatars.synthesia_client import SynthesiaClient, SynthesiaError

_VIDEO_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_DOWNLOADS = threading.Lock()


def create_app(settings: Settings | None = None, identifier=None, client=None) -> Flask:
    settings = settings or Settings.from_env()
    app = Flask(__name__, template_folder=str(Path(__file__).parent / "templates"))
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024 + 1024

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
        return SynthesiaClient(settings.api_key)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/config")
    def public_config():
        return jsonify(
            {
                "avatar_id": settings.avatar_id,
                "background": settings.background,
                "test": settings.test,
                "aspect_ratio": settings.aspect_ratio,
                "visibility": settings.visibility,
                "model": settings.bert_model,
            }
        )

    @app.post("/api/footage")
    def upload_footage():
        upload = request.files.get("footage")
        if upload is None or not upload.filename:
            return jsonify({"ok": False, "errors": ["Choose a footage file."], "warnings": []}), 400
        filename = secure_filename(upload.filename)
        if not filename:
            return jsonify({"ok": False, "errors": ["The file name is not usable."], "warnings": []}), 400
        destination_dir = settings.output_dir / "footage"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / filename
        upload.save(destination)
        return jsonify(validate_footage(destination).to_dict())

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

        notes = _string_list(payload.get("direction_notes"))
        overlays = _string_list(payload.get("overlay_text"))
        review = {
            "original_prompt": original,
            "script_text": script,
            "direction_notes": notes,
            "overlay_text": overlays,
            "actions": payload.get("actions") or [],
            "objects": payload.get("objects") or [],
        }
        _write_review(settings.output_dir, review)
        try:
            video = api().create_video(
                script_text=script,
                avatar_id=(payload.get("avatar_id") or settings.avatar_id).strip(),
                background=(payload.get("background") or settings.background).strip(),
                title=(payload.get("title") or video_title(original)),
                description=video_description(notes, overlays),
                test=_as_bool(payload.get("test"), settings.test),
                visibility=settings.visibility,
                aspect_ratio=settings.aspect_ratio,
                voice=settings.voice,
            )
        except SynthesiaError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(video)

    @app.get("/api/videos/<video_id>")
    def video_status(video_id: str):
        if _VIDEO_ID.fullmatch(video_id) is None:
            abort(404)
        try:
            video = api().retrieve_video(video_id)
        except SynthesiaError as exc:
            return jsonify({"error": str(exc)}), 400
        download_url = video.get("download")
        if video.get("status") == "complete" and download_url:
            destination = settings.output_dir / f"{video_id}.mp4"
            with _DOWNLOADS:
                if not destination.exists():
                    try:
                        api().download(download_url, destination)
                    except SynthesiaError as exc:
                        return jsonify({"error": str(exc), "id": video_id, "status": "complete"}), 502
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
    (output_dir / "review.json").write_text(json.dumps(review, indent=2) + "\n")


def _string_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
