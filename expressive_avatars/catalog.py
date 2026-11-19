"""Action and object phrases the BERT scorer compares against a lesson prompt."""

from __future__ import annotations

import re

# Phrases are short on purpose. Mean-pooled BERT matches them to a sentence,
# and the aliases catch an explicit verb even when the cosine is low.
ACTIONS: dict[str, list[str]] = {
    "lean": ["leaning forward", "the teacher leans toward the class"],
    "write": ["writing on a blackboard", "the teacher writes an equation"],
    "point": ["pointing at a diagram", "the teacher points to an object"],
    "gesture": ["gesturing with both hands while speaking"],
    "demonstrate": ["demonstrating how an object works", "showing a physical demonstration"],
    "hold": ["holding an object up for the class", "picking up a tool"],
    "walk": ["walking to the blackboard", "walking across the room"],
    "sit": ["sitting down in a chair"],
    "stand": ["standing up from a chair"],
    "turn": ["turning to face the blackboard"],
    "draw": ["drawing a diagram on the board"],
    "wave": ["waving hello to the class"],
    "look": ["looking at an object on the desk"],
    "nod": ["nodding while explaining"],
}

OBJECTS: dict[str, list[str]] = {
    "blackboard": ["a blackboard", "a chalkboard in a classroom"],
    "whiteboard": ["a whiteboard"],
    "equation": ["a math equation", "an equation written in chalk"],
    "wrench": ["a wrench", "a metal wrench"],
    "newton's cradle": ["a Newton's cradle", "swinging metal balls"],
    "diagram": ["a diagram", "a sketched diagram"],
    "desk": ["a classroom desk"],
    "book": ["an open textbook"],
    "screen": ["a display screen"],
    "chalk": ["a piece of chalk"],
    "ball": ["a ball used in a demonstration"],
}

ACTION_ALIASES: dict[str, list[str]] = {
    "lean": ["lean", "leans", "leaning"],
    "write": ["write", "writes", "writing", "wrote"],
    "point": ["point", "points", "pointing"],
    "gesture": ["gesture", "gestures", "gesturing"],
    "demonstrate": ["demonstrate", "demonstrates", "demonstrating", "demo", "show", "shows", "showing"],
    "hold": ["hold", "holds", "holding", "pick", "picks", "grab", "grabs"],
    "walk": ["walk", "walks", "walking"],
    "sit": ["sit", "sits", "sitting"],
    "stand": ["stand", "stands", "standing"],
    "turn": ["turn", "turns", "turning"],
    "draw": ["draw", "draws", "drawing", "sketch", "sketches", "sketching"],
    "wave": ["wave", "waves", "waving"],
    "look": ["look", "looks", "looking"],
    "nod": ["nod", "nods", "nodding"],
}

OBJECT_ALIASES: dict[str, list[str]] = {
    "blackboard": ["blackboard", "black board", "chalkboard", "chalk board"],
    "whiteboard": ["whiteboard", "white board"],
    "equation": ["equation", "formula"],
    "wrench": ["wrench"],
    "newton's cradle": ["newton's cradle", "newtons cradle", "newton cradle"],
    "diagram": ["diagram"],
    "desk": ["desk"],
    "book": ["textbook", "book"],
    "screen": ["screen"],
    "chalk": ["chalk"],
    "ball": ["ball", "balls"],
}

# Actions a talking-head avatar cannot actually perform. These become spoken
# cues plus a direction note, instead of stage directions read aloud.
PHYSICAL_ACTIONS = {
    "lean",
    "write",
    "point",
    "demonstrate",
    "hold",
    "walk",
    "sit",
    "stand",
    "turn",
    "draw",
    "wave",
}

_DIRECTION_START = re.compile(
    r"^(?:(?:please|then|next|and|now|first|second|finally)\s+)*"
    r"(walk|write|lean|point|demonstrate|hold|pick|grab|draw|sketch|turn|sit|stand|wave|show|use)\b",
    re.IGNORECASE,
)


def alias_in(sentence: str, aliases: list[str]) -> bool:
    lowered = sentence.lower()
    return any(re.search(rf"\b{re.escape(alias)}\b", lowered) for alias in aliases)


# Verbs that only count as an action when the sentence opens with them.
# "we use momentum" is narration. "Use the wrench" is a direction.
START_VERB_TO_ACTION = {
    "use": "hold",
    "pick": "hold",
    "grab": "hold",
    "show": "demonstrate",
    "sketch": "draw",
}


def starts_as_direction(sentence: str) -> bool:
    return _DIRECTION_START.match(sentence.strip()) is not None


def opening_action(sentence: str) -> str | None:
    match = _DIRECTION_START.match(sentence.strip())
    if match is None:
        return None
    verb = match.group(1).lower()
    for label, aliases in ACTION_ALIASES.items():
        if verb in aliases:
            return label
    return START_VERB_TO_ACTION.get(verb)
