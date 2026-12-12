"""Turn a lesson description (and planned pointing actions) into a reviewable script and scene plan."""

from __future__ import annotations

from expressive_avatars.scene.director import SceneDirector
from expressive_avatars.scripting import AVATAR_LIMIT, ensure_allowed
from expressive_avatars.timeline import build_timeline, continuous_script


def refine_prompt(
    prompt: str,
    director: SceneDirector,
    *,
    max_seconds: int,
    scene_integration: bool = True,
    actions: str = "",
) -> dict:
    """The review shown before any HeyGen credits are spent. Raises ValueError or PromptRejected."""
    text = (prompt or "").strip()
    planned = (actions or "").strip()
    if not text:
        raise ValueError("Write a lesson first.")
    ensure_allowed(text)
    ensure_allowed(planned)
    steps, plan = director.refine(text, max_seconds, planned)
    script = continuous_script(steps)
    timeline = build_timeline(steps, scene=plan if scene_integration else None)
    review = {
        "original_prompt": text,
        "actions_text": planned,
        "source": plan["source"],
        "model": plan["model"],
        "notes": plan["notes"],
        "max_seconds": max_seconds,
        "steps": steps,
        "overlay_text": [step["board"] for step in steps],
        "script_text": script,
        "direction_notes": [steps[0]["motion"]] if steps else [],
        "limitations": [AVATAR_LIMIT],
        "timeline": timeline.to_dict(),
    }
    if scene_integration:
        review["scene"] = plan
    return review
