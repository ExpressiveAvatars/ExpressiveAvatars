"""End-to-end lesson pipeline used by the background worker."""

from __future__ import annotations

from pathlib import Path

from expressive_avatars.jobs import Job
from expressive_avatars.lipsync import apply_lipsync
from expressive_avatars.motion import plan_motion
from expressive_avatars.quality import evaluate_video
from expressive_avatars.renderers import get_renderer
from expressive_avatars.renderers.base import RenderRequest
from expressive_avatars.scene.render import integrate_lesson
from expressive_avatars.timeline import LessonTimeline, build_timeline
from expressive_avatars.tts import synthesize


def build_pipeline_fns(settings, client=None):
    """Return render/lipsync/composite/qa callables bound to settings."""

    output = settings.output_dir

    def render_fn(job: Job) -> Path:
        work = output / f"{job.id}-build"
        work.mkdir(parents=True, exist_ok=True)
        timeline = LessonTimeline.from_dict(job.timeline) if job.timeline else build_timeline(job.steps)
        speech = synthesize(job.script_text or timeline.script_text, work / "speech.wav")
        # Refresh timeline with real word stamps when silent/ElevenLabs returns them.
        timeline = build_timeline(
            job.steps,
            duration=speech.duration,
            words=speech.words,
            script_text=job.script_text,
            scene=job.scene,
        )
        job.timeline = timeline.to_dict()

        targets = _point_targets(job.scene, job.steps)
        # MimicMotion prefers portrait-ish plates; keep 16:9 for compositor compatibility.
        width, height, fps = 1280, 720, 25.0
        if (getattr(settings, "renderer", None) or "") == "mimic":
            width, height, fps = 1024, 576, 15.0
        pose = plan_motion(timeline, width=width, height=height, fps=fps, targets=targets)
        renderer_name = getattr(job, "renderer", None) or getattr(settings, "renderer", None) or "heygen"
        # Prefer pose renderer when continuous synthetic draft is requested.
        if job.to_dict().get("draft"):
            renderer_name = "pose"

        if renderer_name == "heygen" and client is not None:
            from expressive_avatars.renderers.heygen import HeyGenRenderer

            renderer = HeyGenRenderer(
                client=client,
                poll_seconds=settings.poll_seconds,
                timeout_seconds=settings.timeout_seconds,
            )
            result = renderer.render(
                RenderRequest(
                    script_text=job.script_text,
                    title=f"lesson-{job.id[:8]}",
                    audio_path=speech.path,
                    timeline=timeline,
                    motion_prompt=(job.steps[0].get("motion") if job.steps else ""),
                    expressiveness=settings.expressiveness,
                    aspect_ratio=settings.aspect_ratio,
                    resolution=settings.resolution,
                    avatar_id=settings.avatar_id,
                    voice_id=settings.voice_id,
                    engine=settings.engine,
                    work_dir=work,
                )
            )
        else:
            backend = "mimic" if renderer_name == "mimic" else "synthetic"
            renderer = get_renderer(backend, settings=settings)
            extra = {}
            appearance = getattr(settings, "mimic_appearance_image", "") or ""
            if appearance:
                extra["appearance_image"] = appearance
            result = renderer.render(
                RenderRequest(
                    script_text=job.script_text,
                    audio_path=speech.path,
                    timeline=timeline,
                    pose_track=pose,
                    work_dir=work,
                    extra=extra,
                )
            )
        # Stash plate path on the job for later stages.
        job.plates = [{"video_id": result.video_id or work.name, "path": str(result.plate)}]
        return result.plate

    def lipsync_fn(plate: Path, job: Job) -> Path:
        work = output / f"{job.id}-build"
        audio = work / "speech.wav"
        dest = work / "lipsync.mp4"
        if not audio.is_file():
            return plate
        result = apply_lipsync(plate, audio, dest)
        return result.path

    def composite_fn(plate: Path, job: Job) -> dict:
        dest = output / f"{job.id}.mp4"
        timeline = LessonTimeline.from_dict(job.timeline) if job.timeline else None
        result = integrate_lesson(
            [plate],
            job.steps,
            dest,
            scene=job.scene,
            timeline=timeline,
            work=output / f"{job.id}-build",
        )
        result["dest"] = dest
        return result

    def qa_fn(dest: Path, job: Job) -> list:
        report = evaluate_video(dest, render_seconds=None)
        data = report.to_dict()
        # Merge with compositor quality if present.
        existing = list(job.quality or [])
        existing.append(data)
        return existing

    return render_fn, lipsync_fn, composite_fn, qa_fn


def _point_targets(scene: dict | None, steps: list | None) -> dict[int, tuple[float, float]]:
    """Normalized board-line aim points for the IK planner (left board column)."""
    targets: dict[int, tuple[float, float]] = {}
    scene_steps = (scene or {}).get("steps") or []
    by_index = {
        int(step.get("index")): step
        for step in scene_steps
        if isinstance(step, dict) and isinstance(step.get("index"), int)
    }
    indices = [s.get("index", i + 1) for i, s in enumerate(steps or [])]
    if not indices and by_index:
        indices = sorted(by_index)
    for position, index in enumerate(indices):
        idx = int(index or position + 1)
        # Stack aim points down the left text column so each step points lower.
        y = 0.30 + 0.08 * position
        targets[idx] = (0.26, min(0.52, y))
    return targets
