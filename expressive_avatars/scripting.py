"""Turn extracted actions into a spoken script a HeyGen avatar can read."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from expressive_avatars.catalog import PHYSICAL_ACTIONS
from expressive_avatars.staging import point_direction, walk_paths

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

AVATAR_LIMIT = (
    "Each step is a green-screen plate. The pointing hand stays close to his chest. "
    "After the render, that step's line is drawn beside the fingertip. "
    "When the prompt asks the avatar to walk, it glides across the board once, midway through the lesson, and is cropped at the waist; its legs do not move. "
    "The avatar does not write, demonstrate, or read an equation."
)

SAMPLE_PROMPT = (
    "Point to step 1 on the blackboard: momentum is mass times velocity. "
    "Then point to step 2: force changes momentum. "
    "Then point to step 3: the cradle keeps moving."
)

_STEP_MARK = re.compile(r"\bstep\s+(1|2|3|one|two|three)\b", re.IGNORECASE)
_STEP_INDEX = {"1": 1, "one": 1, "2": 2, "two": 2, "3": 3, "three": 3}

# Slow narration, so a clipped script stays within the billed length.
_WORDS_PER_SECOND = 2.0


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


def _with_spoken_equations(text: str, equations: list[str]) -> str:
    rendered = text
    for equation in equations:
        rendered = rendered.replace(equation, speak_equation(equation), 1)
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
        parts.append(f"I'll write {speak_equation(equations[0])}")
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
            notes.append(plan.text)
            continue
        spoken_parts.append(_with_spoken_equations(plan.text, plan.equations))
        if physical:
            notes.append(plan.text)
    script = " ".join(part for part in spoken_parts if part).strip()
    script = re.sub(r"\s+", " ", script)
    return script, notes


def extract_steps(text: str) -> list[dict]:
    """Pull up to three 'step N' lines out of a prompt. Empty when none are marked."""
    matches = list(_STEP_MARK.finditer(text or ""))
    steps = []
    seen = set()
    for index, match in enumerate(matches):
        number = _STEP_INDEX[match.group(1).lower()]
        if number in seen:
            continue
        seen.add(number)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[match.end():end]
        body = re.split(r"\bthen\s+point(?:ing)?\s+to\b", body, maxsplit=1, flags=re.IGNORECASE)[0]
        body = re.sub(r"^(?:\s*on the blackboard\b\s*[:.-]*)", "", body, flags=re.IGNORECASE)
        body = body.strip(" \t\n.,:;-")
        body = re.sub(r"\s+", " ", body)
        if body:
            steps.append({"index": number, "text": body})
        if len(steps) == 3:
            break
    return steps


def lesson_steps(text: str, max_seconds: int = 10, walk: bool = False) -> tuple[list[dict], bool]:
    """Board lines, short speech, and a pointing gesture for each step.

    With walk, each step also carries a "path": the avatar walks in for step 1 and
    crosses the board for each step after it.
    """
    parsed = extract_steps(text)
    labeled = bool(parsed)
    cleaned = " ".join((text or "").split())
    if not parsed and cleaned:
        parsed = [{"index": 1, "text": cleaned}]
    if not parsed:
        return [], False
    budget = 10**6 if max_seconds <= 0 else max(1, int(max_seconds * _WORDS_PER_SECOND))
    bodies = [step["text"].split() for step in parsed]
    overhead = 2 if labeled else 0

    def spoken_words() -> int:
        return overhead * len(bodies) + sum(len(words) for words in bodies)

    clipped = False
    while spoken_words() > budget and any(bodies):
        longest = max(range(len(bodies)), key=lambda index: (len(bodies[index]), -index))
        if not bodies[longest]:
            break
        bodies[longest].pop()
        clipped = True
    steps = []
    for step, words in zip(parsed, bodies):
        body = " ".join(words)
        motion = (
            "Point with a small gesture and keep that hand close to your chest, in front of your shirt. "
            "Do not reach outward and do not move the other arm."
        )
        if labeled:
            speech = f"Step {step['index']}. {body}".strip()
            if speech[-1] not in ".!?":
                speech += "."
            board = f"Step {step['index']}: {step['text']}"
        else:
            speech = body
            board = step["text"]
        steps.append(
            {
                "index": step["index"],
                "text": step["text"],
                "board": board,
                "speech": speech,
                "motion": motion,
            }
        )
    if walk:
        for step, path in zip(steps, walk_paths(len(steps))):
            step["path"] = path
            step["motion"] = walking_motion(path["rest"][0])
    return steps, clipped


def walking_motion(spot: float) -> str:
    """Gesture prompt for a step taught from this spot: point at the open board, where the line goes.

    The plate opens with relaxed arms because its first frame is held while the
    avatar walks.
    """
    return (
        "Begin with both arms relaxed at your sides. "
        f"Then point with a small gesture {point_direction(spot)} and keep that hand close to your chest, "
        "in front of your shirt. Do not reach outward and do not move the other arm."
    )


def point_motion(actions, objects) -> str:
    """Gesture prompt for Avatar IV. Empty when the lesson does not ask for a point."""
    action_labels = [_label(item) for item in actions or []]
    if "point" not in action_labels:
        return ""
    object_labels = [_label(item) for item in objects or []]
    target = next((label for label in object_labels if label and label not in _NOT_A_PROP), None)
    if target:
        return f"Point with an open hand toward the {target} at the side of the frame."
    return "Point with an open hand toward the side of the frame."


def _label(item) -> str:
    if isinstance(item, dict):
        value = item.get("label") or ""
        return value if isinstance(value, str) else ""
    if isinstance(item, str):
        return item
    return ""


def clip_script(text: str, max_seconds: int) -> tuple[str, bool]:
    """Keep the spoken script short enough for about max_seconds of speech."""
    cleaned = " ".join((text or "").split())
    if max_seconds <= 0 or not cleaned:
        return cleaned, False
    budget = max(1, int(max_seconds * _WORDS_PER_SECOND))
    words = cleaned.split(" ")
    if len(words) <= budget:
        return cleaned, False
    clipped = " ".join(words[:budget]).rstrip(",;:")
    if clipped[-1:] not in ".!?":
        clipped += "."
    return clipped, True


def video_title(prompt: str) -> str:
    cleaned = re.sub(r"\s+", " ", prompt or "").strip()
    return (cleaned or "Expressive avatar lesson")[:80]


def dedupe_matches(matches: list[Match]) -> list[Match]:
    best: dict[str, Match] = {}
    for match in matches:
        current = best.get(match.label)
        if current is None or match.score > current.score:
            best[match.label] = match
    return sorted(best.values(), key=lambda item: item.score, reverse=True)
