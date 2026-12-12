"""Turn lesson plans and pointing steps into spoken scripts and HeyGen motion prompts."""

from __future__ import annotations

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_EQUATION = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_^]*\s*=\s*[A-Za-z0-9_^.+\-*/()]{1,32})\b"
)
_BLOCKED = re.compile(
    r"\b(?:child|children|kid|minor|underage|preteen)s?\b(?:\W+\w+){0,6}\W+\b(?:sex|sexual|nude|naked|porn)\b"
    r"|\b(?:sex|sexual|nude|naked|porn)\b(?:\W+\w+){0,6}\W+\b(?:child|children|kid|minor|underage|preteen)s?\b",
    re.IGNORECASE,
)

# Expressive pointing from the motions prototype. The gesture comes first and the aim line
# follows so the two stay separate. Each step aims lower on the board than the one before, so
# the right arm sweeps from the top line to the bottom across the lesson.
POINT_MOTION = (
    "Right index finger aimed at the upper left of the frame, arm extended to that spot. "
    "IMPORTANT: Ensure the arm is aimed towards the upper left."
)
_MIDDLE_POINT = (
    "Right index finger aimed at the middle left of the frame, arm extended to that spot. "
    "IMPORTANT: Ensure the arm is aimed towards the middle left."
)
_LOWER_POINT = (
    "Right index finger aimed at the lower left of the frame, arm extended to that spot. "
    "IMPORTANT: Ensure the arm is aimed towards the lower left."
)
DEFAULT_POINT_MOTION = POINT_MOTION

AVATAR_LIMIT = (
    "Each step is a green-screen plate composited onto the chalk board. "
    "The right arm extends toward the board, aiming at the upper left, then the middle left, then the lower left. "
    "The avatar does not walk, write, demonstrate, or read an equation."
)


def step_motions(count: int) -> list[str]:
    """One frame height per step. Two steps stop at the middle. One step stays up high."""
    if count <= 1:
        return [POINT_MOTION]
    if count == 2:
        return [POINT_MOTION, _MIDDLE_POINT]
    motions = [POINT_MOTION, _MIDDLE_POINT, _LOWER_POINT]
    if count <= 3:
        return motions[:count]
    return motions + [_LOWER_POINT] * (count - 3)


SAMPLE_TOPIC = "Explain the concept of momentum in physics using a Newton's cradle."

SAMPLE_PROMPT = (
    "Point to step 1 on the blackboard: momentum is mass times velocity. "
    "Then point to step 2: force changes momentum. "
    "Then point to step 3: the cradle keeps moving."
)

_STEP_MARK = re.compile(r"\bstep\s+(1|2|3|one|two|three)\b", re.IGNORECASE)
_STEP_PREFIX = re.compile(r"^\s*step\s+\d+\s*[:.-]\s*", re.IGNORECASE)
_STEP_INDEX = {"1": 1, "one": 1, "2": 2, "two": 2, "3": 3, "three": 3}

# Slow narration, so a clipped script stays within the billed length.
_WORDS_PER_SECOND = 2.0


class PromptRejected(ValueError):
    """The prompt filter refused the text before any API call."""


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


def word_budget(max_seconds: int) -> int:
    """Maximum spoken words allowed for max_seconds of narration."""
    return 10**6 if max_seconds <= 0 else max(1, int(max_seconds * _WORDS_PER_SECOND))


def _clip_word_lists(word_lists: list[list[str]], budget: int, overhead_per_item: int = 0) -> bool:
    """Trim words from the longest segments until total spoken words fit within budget."""

    def total_words() -> int:
        return overhead_per_item * len(word_lists) + sum(len(words) for words in word_lists)

    clipped = False
    while total_words() > budget and any(word_lists):
        longest = max(range(len(word_lists)), key=lambda index: (len(word_lists[index]), -index))
        if not word_lists[longest]:
            break
        word_lists[longest].pop()
        clipped = True
    return clipped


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


def lesson_steps(text: str, max_seconds: int = 10) -> tuple[list[dict], bool]:
    """Board lines, short speech, and a pointing gesture for each step."""
    parsed = extract_steps(text)
    labeled = bool(parsed)
    cleaned = " ".join((text or "").split())
    if not parsed and cleaned:
        parsed = [{"index": 1, "text": cleaned}]
    if not parsed:
        return [], False
    bodies = [step["text"].split() for step in parsed]
    clipped = _clip_word_lists(bodies, word_budget(max_seconds), overhead_per_item=2 if labeled else 0)
    steps = []
    for step, words in zip(parsed, bodies):
        body = " ".join(words)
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
                "motion": "",
            }
        )
    for step, motion in zip(steps, step_motions(len(steps))):
        step["motion"] = motion
    return steps, clipped


def normalize_steps(raw_steps: list[dict], max_seconds: int = 10) -> tuple[list[dict], bool]:
    """Validate and word-budget structured steps while preserving custom board and motion edits."""
    cleaned_items: list[dict] = []
    for position, raw in enumerate(raw_steps[:3], start=1):
        if not isinstance(raw, dict):
            continue
        raw_index = raw.get("index", position)
        index = raw_index if isinstance(raw_index, int) and 1 <= raw_index <= 3 else position
        board_raw = " ".join(str(raw.get("board") or raw.get("text") or "").split())
        speech_raw = " ".join(str(raw.get("speech") or "").split())
        if not board_raw and not speech_raw:
            continue
        text = _STEP_PREFIX.sub("", board_raw or speech_raw).strip()
        board = board_raw or f"Step {index}: {text}"
        motion = " ".join(str(raw.get("motion") or "").split())
        cleaned_items.append(
            {
                "index": index,
                "text": text,
                "board": board,
                "speech": speech_raw or text,
                "motion": motion,
            }
        )
    if not cleaned_items:
        return [], False
    # A step with no motion of its own gets the expressive point for its place in the lesson.
    for item, motion in zip(cleaned_items, step_motions(len(cleaned_items))):
        item["motion"] = item["motion"] or motion
    speech_words = [item["speech"].split() for item in cleaned_items]
    clipped = _clip_word_lists(speech_words, word_budget(max_seconds))
    steps: list[dict] = []
    for item, words in zip(cleaned_items, speech_words):
        speech = " ".join(words).rstrip(",;:")
        if speech and speech[-1] not in ".!?":
            speech += "."
        steps.append(
            {
                "index": item["index"],
                "text": item["text"],
                "board": item["board"],
                "speech": speech or item["text"],
                "motion": item["motion"],
            }
        )
    return steps, clipped


def clip_script(text: str, max_seconds: int) -> tuple[str, bool]:
    """Keep the spoken script short enough for about max_seconds of speech."""
    cleaned = " ".join((text or "").split())
    if max_seconds <= 0 or not cleaned:
        return cleaned, False
    budget = word_budget(max_seconds)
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
