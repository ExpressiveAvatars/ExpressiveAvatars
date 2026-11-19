"""Turn extracted actions into a spoken script Synthesia can read."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from expressive_avatars.catalog import PHYSICAL_ACTIONS

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_EQUATION = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_^]*\s*=\s*[A-Za-z0-9_^.+\-*/()]{1,32})\b"
)
_BLOCKED = re.compile(
    r"\b(?:child|children|kid|minor|underage|preteen)s?\b(?:\W+\w+){0,6}\W+\b(?:sex|sexual|nude|naked|porn)\b"
    r"|\b(?:sex|sexual|nude|naked|porn)\b(?:\W+\w+){0,6}\W+\b(?:child|children|kid|minor|underage|preteen)s?\b",
    re.IGNORECASE,
)

_BOARD = {"blackboard", "whiteboard"}
_NOT_A_PROP = _BOARD | {"equation", "chalk"}

SYNTHESIA_LIMIT = (
    "A Synthesia personal avatar speaks this script and uses the gestures it learned "
    "from the reference footage. It will not walk, write, or handle objects. "
    "Direction notes record those actions. Put equations on screen as graphics after the render."
)


class PromptRejected(ValueError):
    """The prompt filter refused the text before any API call."""


@dataclass
class Match:
    label: str
    score: float
    sentence: str
    lexical: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SentencePlan:
    text: str
    actions: list[Match] = field(default_factory=list)
    objects: list[Match] = field(default_factory=list)
    equations: list[str] = field(default_factory=list)
    is_direction: bool = False


def ensure_allowed(text: str) -> None:
    if _BLOCKED.search(text or ""):
        raise PromptRejected("This prompt was refused by the safety filter.")


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text.strip()) if part.strip()]


def find_equations(text: str) -> list[str]:
    found = []
    for match in _EQUATION.finditer(text):
        equation = re.sub(r"\s+", " ", match.group(1)).strip()
        if equation not in found:
            found.append(equation)
    return found


def speak_equation(equation: str) -> str:
    left, right = equation.split("=", 1)

    def speak_side(side: str) -> str:
        spoken = side.strip()
        spoken = spoken.replace("^2", " squared").replace("^3", " cubed")
        spoken = spoken.replace("*", " times ").replace("/", " divided by ")
        spoken = re.sub(
            r"[A-Za-z]+",
            lambda token: " ".join(token.group(0)) if len(token.group(0)) <= 3 else token.group(0),
            spoken,
        )
        return re.sub(r"\s+", " ", spoken).strip()

    return f"{speak_side(left)} equals {speak_side(right)}"


def escape_script(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def equation_tag(equation: str) -> str:
    return (
        f'<sub alias="{escape_script(speak_equation(equation))}">'
        f"{escape_script(equation.strip())}</sub>"
    )


def _with_equation_tags(text: str, equations: list[str]) -> str:
    rendered = escape_script(text)
    for equation in equations:
        rendered = rendered.replace(escape_script(equation), equation_tag(equation), 1)
    return rendered


def _first(labels: list[str], choices: set[str]) -> str | None:
    for label in labels:
        if label in choices:
            return label
    return None


def compose_cue(actions: list[Match], objects: list[Match], equations: list[str]) -> str:
    action_labels = [match.label for match in actions]
    object_labels = [match.label for match in objects]
    board = _first(object_labels, _BOARD)
    prop = _first(object_labels, set(object_labels) - _NOT_A_PROP)
    target = board or prop
    parts: list[str] = []

    if "write" in action_labels and equations:
        parts.append(f"I'll write {equation_tag(equations[0])}")
    elif "write" in action_labels and board:
        parts.append(f"I'll write this on the {board}")
    elif "write" in action_labels:
        parts.append("I'll write this down")
    elif "draw" in action_labels:
        parts.append("I'll sketch this")
    elif "demonstrate" in action_labels and prop:
        parts.append(f"Let me show you the {prop}")
    elif "hold" in action_labels and prop:
        parts.append(f"Here is the {prop}")
    elif "walk" in action_labels and target:
        parts.append(f"I'll step over to the {target}")
    elif "walk" in action_labels:
        parts.append("I'll step over here")
    elif "point" in action_labels and target:
        parts.append(f"Look at the {target}")
    elif "lean" in action_labels:
        parts.append("Let me lean in on this point")
    elif "wave" in action_labels:
        parts.append("Hello")
    elif "turn" in action_labels and board:
        parts.append(f"Turning to the {board}")
    elif "turn" in action_labels:
        parts.append("Turning to the next part")
    elif "sit" in action_labels:
        parts.append("I'll sit with this for a moment")
    elif "stand" in action_labels:
        parts.append("I'll stand for this part")
    else:
        parts.append("Here is the next step")

    if (
        "demonstrate" in action_labels
        and prop
        and all("show you" not in part for part in parts)
    ):
        parts.append(f"then show you the {prop}")

    spoken = parts[0] if len(parts) == 1 else f"{parts[0]}, {parts[1]}"
    if not spoken.endswith("."):
        spoken += "."
    return spoken


def render_script(plans: list[SentencePlan]) -> tuple[str, list[str]]:
    """Return the spoken script and the stage directions it replaced."""
    spoken_parts: list[str] = []
    notes: list[str] = []
    for plan in plans:
        physical = [match for match in plan.actions if match.label in PHYSICAL_ACTIONS]
        if plan.is_direction:
            spoken_parts.append(compose_cue(plan.actions, plan.objects, plan.equations))
            spoken_parts.append('<break time="1s"/>')
            notes.append(plan.text)
            continue
        spoken_parts.append(_with_equation_tags(plan.text, plan.equations))
        if physical:
            spoken_parts.append('<break time="1s"/>')
            notes.append(plan.text)
    script = " ".join(part for part in spoken_parts if part).strip()
    script = re.sub(r"\s+", " ", script)
    return script, notes


def video_title(prompt: str) -> str:
    cleaned = re.sub(r"\s+", " ", prompt or "").strip()
    return (cleaned or "Expressive avatar lesson")[:80]


def video_description(notes: list[str], overlays: list[str]) -> str:
    parts = []
    if notes:
        parts.append("Directions: " + " ".join(notes))
    if overlays:
        parts.append("Overlay after render: " + ", ".join(overlays))
    return " ".join(parts)[:500]


def dedupe_matches(matches: list[Match]) -> list[Match]:
    best: dict[str, Match] = {}
    for match in matches:
        current = best.get(match.label)
        if current is None or match.score > current.score:
            best[match.label] = match
    return sorted(best.values(), key=lambda item: item.score, reverse=True)
