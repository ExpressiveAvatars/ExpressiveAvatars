"""Background job worker with a clear state machine (Phase 3).

States: queued -> rendering -> lipsync -> compositing -> qa -> completed | failed

Compositing no longer runs inside the status GET; the worker owns the pipeline.
Results are cached by a hash of (audio, pose, avatar, scene) inputs.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

_log = logging.getLogger(__name__)

STATES = ("queued", "rendering", "lipsync", "compositing", "qa", "completed", "failed")


@dataclass
class Job:
    id: str
    status: str = "queued"
    detail: str = ""
    steps: list = field(default_factory=list)
    scene: dict | None = None
    timeline: dict | None = None
    script_text: str = ""
    plates: list = field(default_factory=list)
    quality: list = field(default_factory=list)
    error: str | None = None
    cache_key: str | None = None
    continuous: bool = True
    renderer: str = "heygen"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> Job:
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


def input_cache_key(
    *,
    script_text: str,
    avatar_id: str,
    motion_prompt: str,
    scene: dict | None,
    timeline: dict | None,
    resolution: str,
    renderer: str = "heygen",
    appearance_image: str = "",
) -> str:
    payload = json.dumps(
        {
            "script": script_text,
            "avatar": avatar_id,
            "motion": motion_prompt,
            "scene": scene,
            "timeline": timeline,
            "resolution": resolution,
            "renderer": renderer,
            "appearance": appearance_image,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class JobStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.jobs_dir = self.root / "jobs"
        self.cache_dir = self.root / "cache"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def path(self, job_id: str) -> Path:
        return self.jobs_dir / f"{job_id}.json"

    def save(self, job: Job) -> None:
        job.updated_at = time.time()
        with self._lock:
            self.path(job.id).write_text(json.dumps(job.to_dict(), indent=2) + "\n")

    def load(self, job_id: str) -> Job | None:
        path = self.path(job_id)
        if not path.is_file():
            return None
        return Job.from_dict(json.loads(path.read_text()))

    def cache_hit(self, key: str) -> Path | None:
        path = self.cache_dir / f"{key}.mp4"
        return path if path.is_file() else None

    def cache_store(self, key: str, video: Path) -> Path:
        dest = self.cache_dir / f"{key}.mp4"
        if video.resolve() != dest.resolve():
            shutil.copyfile(video, dest)
        return dest


class JobWorker:
    """Runs one lesson pipeline on a background thread."""

    def __init__(
        self,
        store: JobStore,
        *,
        render_fn: Callable[[Job], Path] | None = None,
        lipsync_fn: Callable[[Path, Job], Path] | None = None,
        composite_fn: Callable[[Path, Job], dict] | None = None,
        qa_fn: Callable[[Path, Job], list] | None = None,
    ) -> None:
        self.store = store
        self.render_fn = render_fn
        self.lipsync_fn = lipsync_fn
        self.composite_fn = composite_fn
        self.qa_fn = qa_fn
        self._threads: dict[str, threading.Thread] = {}

    def enqueue(self, job: Job) -> Job:
        job.status = "queued"
        job.detail = "Waiting to start…"
        self.store.save(job)
        # Cache short-circuit.
        if job.cache_key:
            hit = self.store.cache_hit(job.cache_key)
            if hit is not None:
                dest = self.store.root / f"{job.id}.mp4"
                shutil.copyfile(hit, dest)
                job.status = "completed"
                job.detail = "Served from cache."
                self.store.save(job)
                return job
        thread = threading.Thread(target=self._run, args=(job.id,), daemon=True)
        self._threads[job.id] = thread
        thread.start()
        return job

    def _run(self, job_id: str) -> None:
        job = self.store.load(job_id)
        if job is None:
            return
        try:
            if (job.renderer or "") == "mimic":
                from expressive_avatars.config import Settings

                backend = (Settings.from_env().mimic_backend or "replicate").strip().lower()
                if backend == "runpod":
                    render_detail = (
                        "Calling RunPod MimicMotion… cold start + inference can take several minutes."
                    )
                else:
                    render_detail = (
                        "Calling Replicate MimicMotion… inference can take several minutes."
                    )
            else:
                render_detail = "Rendering avatar plate…"

            plate = self._transition(job, "rendering", render_detail, self.render_fn)
            plate = self._transition(job, "lipsync", "Applying lip-sync…", lambda j: self.lipsync_fn(plate, j) if self.lipsync_fn else plate)
            result = self._transition(
                job, "compositing", "Compositing board and props…",
                lambda j: self.composite_fn(plate, j) if self.composite_fn else {"dest": plate},
            )
            dest = Path(result["dest"]) if isinstance(result, dict) and "dest" in result else plate
            if isinstance(result, dict) and result.get("quality"):
                job.quality = result["quality"]
            quality = self._transition(
                job, "qa", "Running quality checks…",
                lambda j: self.qa_fn(dest, j) if self.qa_fn else job.quality,
            )
            if isinstance(quality, list):
                job.quality = quality
            final = self.store.root / f"{job.id}.mp4"
            if dest.resolve() != final.resolve():
                shutil.copyfile(dest, final)
            if job.cache_key:
                self.store.cache_store(job.cache_key, final)
            job.status = "completed"
            job.detail = "Done."
            self.store.save(job)
        except Exception as exc:  # noqa: BLE001 - surface any pipeline failure on the job
            _log.exception("Job %s failed", job_id)
            job = self.store.load(job_id) or job
            job.status = "failed"
            job.error = str(exc)
            job.detail = str(exc)
            self.store.save(job)

    def _transition(self, job: Job, status: str, detail: str, fn: Callable | None):
        job.status = status
        job.detail = detail
        self.store.save(job)
        if fn is None:
            return None
        return fn(job)
