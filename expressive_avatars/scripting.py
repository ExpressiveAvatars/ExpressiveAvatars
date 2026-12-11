"""Lesson steps, the speech cap, and the prompt filter."""

from __future__ import annotations

import re

_BLOCKED = re.compile(
    r"\b(?:child|children|kid|minor|underage|preteen)s?\b(?:\W+\w+){0,6}\W+\b(?:sex|sexual|nude|naked|porn)\b"
    r"|\b(?:sex|sexual|nude|naked|porn)\b(?:\W+\w+){0,6}\W+\b(?:child|children|kid|minor|underage|preteen)s?\b",
    re.IGNORECASE,
)

AVATAR_LIMIT = (
    "The lesson is one continuous green-screen take. The avatar points while speaking; "
    "board lines write on in sync with the timeline. "
    "The avatar does not walk, write with chalk, demonstrate, or read an equation aloud from symbols."
)

SAMPLE_PROMPT = (
    "Point to step 1 on the blackboard: momentum is mass times velocity. "
    "Then point to step 2: force changes momentum. "
    "Then point to step 3: the cradle keeps moving."
)

_STEP_MARK = re.compile(r"\bstep\s+(1|2|3|one|two|three)\b", re.IGNORECASE)
_STEP_INDEX = {"1": 1, "one": 1, "2": 2, "two": 2, "3": 3, "three": 3}

# "Step 1: p = m x v — Point to the formula." The dash and what follows say where to point.
_POINTING_NOTE = re.compile(r"[ \t]+[—–][ \t]+[^\n]*")

# Slow narration, so a clipped script stays within the billed length.
WORDS_PER_SECOND = 2.0

# Each labeled step is spoken as "Step N." before its text.
STEP_LABEL_WORDS = 2

POINT_MOTION = (
    "Speak naturally to camera with calm, clear hand gestures. Keep both hands fully visible "
    "and anatomically normal — no warped or missing fingers. Prefer a small open-hand emphasis "
    "toward the side of the frame rather than a long reach. Keep the other arm relaxed at your side."
)

# Spoken transitions the director (or offline rules) may prepend instead of "Step N."
STEP_TRANSITIONS = ("First,", "Next,", "Finally,")


class PromptRejected(ValueError):
    """The prompt filter refused the text before any API call."""


def ensure_allowed(text: str) -> None:
    if _BLOCKED.search(text or ""):
        raise PromptRejected("This prompt was refused by the safety filter.")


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


def strip_step_marks(text: str) -> str:
    """Remove 'step N' words, which would split the script into extra steps when it is re-read."""
    cleaned = _STEP_MARK.sub("", text or "")
    return re.sub(r"\s+", " ", cleaned).strip(" \t\n.,:;-")


def strip_pointing_notes(text: str) -> str:
    """Drop the "— point to ..." part of each planned action line, keeping the board text."""
    return _POINTING_NOTE.sub("", text or "")


def lesson_steps(text: str, max_seconds: int = 10) -> tuple[list[dict], bool]:
    """Rule-based steps: split on 'step N' marks, or treat the whole text as one step."""
    parsed = extract_steps(text)
    labeled = bool(parsed)
    cleaned = " ".join((text or "").split())
    if not parsed and cleaned:
        parsed = [{"index": 1, "text": cleaned}]
    if not parsed:
        return [], False
    return build_steps(parsed, max_seconds, labeled=labeled)


def build_steps(parsed: list[dict], max_seconds: int = 10, *, labeled: bool = True) -> tuple[list[dict], bool]:
    """Board lines, short speech, and a pointing gesture for each step.

    Speech uses natural transitions ("First,", "Next,") instead of spoken "Step N."
    A step may carry a "cue" (facial expression or pacing) appended to the motion prompt.
    When the word budget is exceeded, whole trailing phrases are dropped — never mid-phrase.
    """
    budget = 10**6 if max_seconds <= 0 else max(1, int(max_seconds * WORDS_PER_SECOND))
    bodies = [list(step["text"].split()) for step in parsed]
    # Transition words count toward the speech budget when labeled.
    overhead = 1 if labeled else 0

    def spoken_words() -> int:
        return overhead * sum(1 for words in bodies if words) + sum(len(words) for words in bodies)

    clipped = False
    while spoken_words() > budget and any(bodies):
        longest = max(range(len(bodies)), key=lambda index: (len(bodies[index]), -index))
        if not bodies[longest]:
            break
        # Drop a trailing phrase (clause after comma/semicolon, or last 3+ words), not one word.
        bodies[longest] = _trim_phrase(bodies[longest])
        clipped = True
    steps = []
    cues: list[str] = []
    for position, (step, words) in enumerate(zip(parsed, bodies)):
        body = _finish_speech(" ".join(words).rstrip(",;:"))
        if labeled:
            transition = STEP_TRANSITIONS[min(position, len(STEP_TRANSITIONS) - 1)]
            # Avoid doubling an existing transition the director already wrote.
            if body.lower().startswith(("first,", "next,", "finally,", "now,", "then,")):
                speech = body
            else:
                speech = f"{transition} {body}".strip() if body else ""
            speech = _normalize_transition_casing(speech)
            if speech and speech[-1] not in ".!?":
                speech += "."
            board = f"Step {step['index']}: {step['text']}"
        else:
            speech = body
            board = step["text"]
        cue = " ".join(str(step.get("cue") or "").split())
        if cue:
            cues.append(cue)
        steps.append(
            {
                "index": step["index"],
                "text": step["text"],
                "board": board,
                "speech": speech,
                "motion": POINT_MOTION,  # filled with combined cues below
                "cue": cue,
            }
        )
    combined_cue = "; ".join(cues)
    motion = f"{POINT_MOTION} {combined_cue}".strip() if combined_cue else POINT_MOTION
    for step in steps:
        step["motion"] = motion
    return steps, clipped


def _trim_phrase(words: list[str]) -> list[str]:
    """Remove one trailing phrase so clipping never ends on a dangling word like 'to'."""
    if not words:
        return words
    # Prefer cutting after the last comma/semicolon clause.
    for i in range(len(words) - 1, 0, -1):
        if words[i - 1].endswith((",", ";", ":")):
            trimmed = words[:i]
            return trimmed if trimmed else words[: max(1, len(words) // 2)]
    # Otherwise drop a short trailing chunk (at least 2 words when possible).
    drop = 2 if len(words) > 3 else 1
    return words[:-drop]


_INCOMPLETE_TAIL = re.compile(
    r"\b(?:colli|conserv|moment|veloc|equat|object|pass|swing|stopp?)$",
    re.IGNORECASE,
)


def _finish_speech(text: str) -> str:
    """Drop a trailing incomplete sentence/word such as 'When objects colli'."""
    cleaned = " ".join((text or "").split()).rstrip(",;:")
    if not cleaned:
        return cleaned
    # If the whole string already ends with sentence punctuation, keep it.
    if cleaned[-1] in ".!?":
        return cleaned
    words = cleaned.split()
    # Truncated final token (director cut mid-word).
    if words and _INCOMPLETE_TAIL.search(words[-1].rstrip(".,!?;:")):
        # Prefer dropping back to the previous finished sentence.
        for i in range(len(words) - 1, 0, -1):
            if words[i - 1].endswith((".", "!", "?")):
                return " ".join(words[:i])
        return " ".join(words[:-1]).rstrip(",;:")
    return cleaned


def _normalize_transition_casing(speech: str) -> str:
    """Fix 'First, Let's' → 'First, let's' after we prepend a transition."""
    return re.sub(
        r"^(First|Next|Finally|Now|Then),\s+([A-Z])",
        lambda m: f"{m.group(1)}, {m.group(2).lower()}",
        speech or "",
        count=1,
    )


def clip_script(text: str, max_seconds: int) -> tuple[str, bool]:
    """Keep the spoken script short enough for about max_seconds of speech.

    Cuts on sentence or clause boundaries when possible so the last spoken words stay grammatical.
    """
    cleaned = " ".join((text or "").split())
    if max_seconds <= 0 or not cleaned:
        return cleaned, False
    budget = max(1, int(max_seconds * WORDS_PER_SECOND))
    words = cleaned.split(" ")
    if len(words) <= budget:
        return cleaned, False
    kept = words[:budget]
    # Prefer ending on a finished sentence within the budget.
    for i in range(len(kept) - 1, 0, -1):
        if kept[i - 1].endswith((".", "!", "?")):
            kept = kept[:i]
            break
    else:
        # Next-best: end on a clause boundary.
        for i in range(len(kept) - 1, 0, -1):
            if kept[i - 1].endswith((",", ";", ":")):
                kept = kept[:i]
                break
        kept = _trim_phrase(kept) if kept and not kept[-1].endswith((".", "!", "?", ",", ";", ":")) else kept
    clipped = " ".join(kept).rstrip(",;:")
    if clipped and clipped[-1:] not in ".!?":
        clipped += "."
    return clipped, True


def video_title(prompt: str) -> str:
    cleaned = re.sub(r"\s+", " ", prompt or "").strip()
    return (cleaned or "Expressive avatar lesson")[:80]
