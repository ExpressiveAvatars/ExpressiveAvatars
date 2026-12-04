"""The scene plan: what goes on the board and which props appear for each lesson step.

A plan can come from Claude (director.py) or from the offline rules below. Either way it
passes through `validate_plan` before the renderer sees it. The renderer only ever draws
things this file allows: a fixed list of prop kinds, short text lines, and clamped numbers.
That keeps model output (and anything typed into the lesson prompt) from steering the video
in ways we did not plan for.
"""

from __future__ import annotations

import re
from typing import Any

from expressive_avatars.scripting import PromptRejected, ensure_allowed

# Every prop the renderer knows how to draw. props.py has one drawing function per name.
PROP_KINDS = ("newtons_cradle", "wrench", "ball", "book", "vector_arrow")

# "auto" lets layout.py choose a free spot beside the avatar. The other values force a side.
SLOTS = ("auto", "left", "right")

# "behind" draws the prop under the avatar. "front" draws it over the avatar.
LAYERS = ("behind", "front")

MAX_STEPS = 3
MAX_LINES = 3
MAX_LINE_CHARS = 30
MAX_TITLE_CHARS = 24
MAX_PROPS_PER_STEP = 2
MAX_LABEL_CHARS = 8

# The chalk font has no glyph for these, so they are swapped for plain text.
_GLYPH_FALLBACK = {"→": "->", "←": "<-", "Δ": "d", "Σ": "sum", "·": "*", " ": " "}

# Catalog labels from the BERT stage (catalog.OBJECTS) and the prop each one maps to.
OBJECT_TO_PROP = {
    "newton's cradle": "newtons_cradle",
    "wrench": "wrench",
    "ball": "ball",
    "book": "book",
}

# Words in a step that suggest a prop when no BERT object label covers it.
_KEYWORD_TO_PROP = (
    (re.compile(r"\b(?:newton'?s?\s+cradle|cradle|pendulum)\b", re.I), "newtons_cradle"),
    (re.compile(r"\b(?:wrench|spanner)\b", re.I), "wrench"),
    (re.compile(r"\b(?:ball|balls|sphere)\b", re.I), "ball"),
    (re.compile(r"\b(?:textbook|book)\b", re.I), "book"),
    (re.compile(r"\b(?:velocity|force|vector|acceleration)\b", re.I), "vector_arrow"),
)

_ARROW_LABELS = (
    (re.compile(r"\bvelocity\b", re.I), "v"),
    (re.compile(r"\bforce\b", re.I), "F"),
    (re.compile(r"\bacceleration\b", re.I), "a"),
    (re.compile(r"\bmomentum\b", re.I), "p"),
)


def clean_text(value: Any, limit: int) -> str:
    """One line of board text: plain characters, collapsed spaces, cut to `limit`."""
    text = value if isinstance(value, str) else ""
    for old, new in _GLYPH_FALLBACK.items():
        text = text.replace(old, new)
    text = re.sub(r"[\x00-\x1f\x7f]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit].rstrip()


def _clamp(value: Any, low: float, high: float, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(low, min(high, number))


def _clean_prop(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    kind = raw.get("kind")
    if kind not in PROP_KINDS:
        return None
    slot = raw.get("slot") if raw.get("slot") in SLOTS else "auto"
    layer = raw.get("layer") if raw.get("layer") in LAYERS else "behind"
    return {
        "kind": kind,
        "slot": slot,
        "layer": layer,
        "scale": round(_clamp(raw.get("scale"), 0.5, 1.4, 1.0), 2),
        "label": clean_text(raw.get("label"), MAX_LABEL_CHARS),
    }


def validate_plan(raw: Any, steps: list[dict], *, source: str = "claude", model: str = "") -> dict:
    """Turn untrusted plan JSON into a plan the renderer can use.

    Raises ValueError when nothing usable is left, so the caller can fall back to the offline
    rules. Steps are matched by index to the lesson steps, so the plan can never add a step
    the lesson does not have.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list):
        raise ValueError("The scene plan has no steps list.")
    by_index = {
        item.get("index"): item
        for item in raw["steps"]
        if isinstance(item, dict) and isinstance(item.get("index"), int)
    }
    if not any(step["index"] in by_index for step in steps[:MAX_STEPS]):
        raise ValueError("The scene plan matched none of the lesson steps.")
    cleaned: list[dict] = []
    for step in steps[:MAX_STEPS]:
        item = by_index.get(step["index"], {})
        lines = [
            clean_text(line, MAX_LINE_CHARS)
            for line in (item.get("lines") if isinstance(item.get("lines"), list) else [])
        ]
        lines = [line for line in lines if line][:MAX_LINES]
        title = clean_text(item.get("title"), MAX_TITLE_CHARS) or f"Step {step['index']}"
        if not lines:
            lines = default_lines(step.get("text") or "")
        props = []
        for prop in (item.get("props") if isinstance(item.get("props"), list) else []):
            kept = _clean_prop(prop)
            if kept and all(kept["kind"] != existing["kind"] for existing in props):
                props.append(kept)
            if len(props) == MAX_PROPS_PER_STEP:
                break
        cleaned.append(
            {
                "index": step["index"],
                "title": title,
                "lines": lines,
                "highlight": int(_clamp(item.get("highlight"), -1, len(lines) - 1, -1)),
                "props": props,
                "connector": bool(item.get("connector", True)),
            }
        )
    plan = {"source": source, "model": model, "theme": "chalkboard", "steps": cleaned, "notes": []}
    # The same safety filter the prompt goes through also covers text the model wrote.
    try:
        ensure_allowed(" ".join([item["title"] + " " + " ".join(item["lines"]) for item in cleaned]))
    except PromptRejected as exc:
        raise ValueError(str(exc)) from exc
    return plan


def default_lines(text: str) -> list[str]:
    """Split a step into up to three short board lines at word boundaries."""
    words = clean_text(text, 200).split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = f"{current} {word}".strip()
        if len(trial) > MAX_LINE_CHARS and current:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines[:MAX_LINES]


def props_for_step(step_text: str, object_labels: list[str]) -> list[dict]:
    """Offline prop choice: BERT object labels first, then keywords in the step text."""
    kinds: list[str] = []
    for label in object_labels:
        kind = OBJECT_TO_PROP.get(label)
        if kind and kind not in kinds:
            kinds.append(kind)
    for pattern, kind in _KEYWORD_TO_PROP:
        if pattern.search(step_text) and kind not in kinds:
            kinds.append(kind)
    # A cradle or wrench is the lesson's subject, so it outranks the generic arrow.
    kinds.sort(key=lambda kind: kind == "vector_arrow")
    props = []
    for kind in kinds[:MAX_PROPS_PER_STEP]:
        label = ""
        if kind == "vector_arrow":
            label = next((letter for pattern, letter in _ARROW_LABELS if pattern.search(step_text)), "")
        props.append({"kind": kind, "slot": "auto", "layer": "behind", "scale": 1.0, "label": label})
    return props


def fallback_plan(steps: list[dict], object_labels: list[str] | None = None, note: str = "") -> dict:
    """The plan used when no API key is set or the model call fails. No network."""
    labels = object_labels or []
    out = []
    for step in steps[:MAX_STEPS]:
        text = step.get("text") or ""
        out.append(
            {
                "index": step["index"],
                "title": f"Step {step['index']}",
                "lines": default_lines(text) or [clean_text(text, MAX_LINE_CHARS)],
                "highlight": -1,
                "props": props_for_step(text, labels),
                "connector": True,
            }
        )
    notes = [note] if note else []
    return {"source": "offline", "model": "", "theme": "chalkboard", "steps": out, "notes": notes}


def step_scene(plan: dict | None, index: int) -> dict | None:
    """The plan entry for one lesson step, or None."""
    if not plan:
        return None
    for item in plan.get("steps", []):
        if item.get("index") == index:
            return item
    return None
