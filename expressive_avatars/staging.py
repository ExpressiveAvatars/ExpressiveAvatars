"""Blocking for a walking lesson: where the avatar enters, rests, and moves between steps.

Positions are normalized anchors for the bottom-center of the scaled green plate.
The rest height sits below the frame edge so the photo avatar's legs, which never
move, stay out of shot while it glides between spots.

A lesson has one crossing at its midpoint: the first half of the steps are taught
from one side of the board, the rest from the other. At each spot the pointing
hand has to face the open board, where that step's line is drawn. The plan is
written into each step's motion prompt before the render, and checked against the
rendered gesture afterwards (block_lesson), mirroring a plate that points away.
"""

from __future__ import annotations

WALK_MODES = {"auto", "always", "never"}
# Every lesson walks unless AVATAR_WALK says otherwise.
DEFAULT_WALK_MODE = "always"

# Plate scale and the anchor height that crops the plate at Dante's waist.
SCALE = 0.75
GROUND = 1.2
# Bottom-center x of the two resting spots, one each side of the board.
SPOTS = (0.22, 0.78)
# Just far enough off either edge that the avatar (the middle ~30% of the plate) starts unseen.
ENTER_X = -0.2
# A slow teacher's pace: about 0.9 m/s across a board about 4 m wide.
BOARD_METERS = 4.0
WALK_METERS_PER_SECOND = 0.9
SPEED = WALK_METERS_PER_SECOND / BOARD_METERS
MIN_SECONDS = 0.6
MAX_SECONDS = 3.5
# Vertical bob per footstep, in pixels, and footsteps per second at that pace.
BOB = 5.0
CADENCE = 1.6
# A fingertip this far (in plate widths) from the body's center is outside the torso,
# so it counts as pointing to that side. A hand resting in front of the shirt does not.
POINT_OFFSET = 0.08
# An arm reaching this far (in plate widths) past its resting reach, and at least
# REACH_RATIO times as far as the other arm, counts as pointing to its side.
REACH_MIN = 0.08
REACH_RATIO = 2.0
# A hand above this share of the body's height counts as raised.
RAISED_SHARE = 0.6
# Flip a plate whose gesture points away from its line. Turn off for avatars with
# lettering, logos, or a strongly one-sided look that would read wrong in a mirror.
ALLOW_MIRROR = True

DEFAULT_WALK = {
    "enter": (ENTER_X, GROUND),
    "rest": (SPOTS[0], GROUND),
    "walk_seconds": 1.87,
    "scale": SCALE,
    "bob": BOB,
}


def walk_seconds(start: tuple[float, float], end: tuple[float, float]) -> float:
    """How long a move takes at a teacher's pace, clamped so short hops still read as a walk."""
    distance = abs(end[0] - start[0])
    if distance == 0:
        return 0.0
    return round(min(MAX_SECONDS, max(MIN_SECONDS, distance / SPEED)), 2)


def plan_spots(count: int, first: int = 0) -> list[float]:
    """Rest x for each step: the first half from SPOTS[first], the rest from the other spot."""
    half = max(1, count // 2)
    return [SPOTS[first] if index < half else SPOTS[1 - first] for index in range(count)]


def facing(spot: float) -> str:
    """The side of the body the hand must be on at this spot so it points at open board."""
    return "right" if spot < 0.5 else "left"


def point_direction(spot: float) -> str:
    """Motion-prompt wording for pointing toward open board from this spot.

    The avatar faces the camera, so the right of the frame is its own left.
    """
    if facing(spot) == "right":
        return "toward the right side of the frame (your left)"
    return "toward the left side of the frame (your right)"


def paths_for(spots: list[float], mirrors: list[bool] | None = None) -> list[dict]:
    """Chain the spots into paths: enter from the nearer edge, then walk spot to spot."""
    paths = []
    position: tuple[float, float] | None = None
    for index, x in enumerate(spots):
        rest = (x, GROUND)
        if position is None:
            position = (ENTER_X if x < 0.5 else 1 - ENTER_X, GROUND)
        paths.append(
            {
                "enter": list(position),
                "rest": list(rest),
                "walk_seconds": walk_seconds(position, rest),
                "scale": SCALE,
                "bob": BOB,
                "auto": True,
                "mirror": bool(mirrors[index]) if mirrors else False,
            }
        )
        position = rest
    return paths


def walk_paths(count: int) -> list[dict]:
    """The planned paths before rendering: start on the left, cross once at the midpoint.

    Once the plates are rendered, the composite re-checks "auto" paths with
    block_lesson against the gestures HeyGen actually produced.
    """
    return paths_for(plan_spots(count, 0))


def block_lesson(sides: list[str | None]) -> list[dict]:
    """Paths for the rendered plates, keeping one crossing at the midpoint.

    sides holds the side of the body each plate's hand is on ("left", "right", or
    None when unclear). The lesson starts on whichever side lets the most plates
    point at their line as rendered (the planned left start on a tie). Each plate
    still pointing away is mirrored, when ALLOW_MIRROR is on.
    """
    count = len(sides)

    def matches(first: int) -> int:
        return sum(side == facing(spot) for side, spot in zip(sides, plan_spots(count, first)))

    first = 1 if matches(1) > matches(0) else 0
    spots = plan_spots(count, first)
    mirrors = [
        ALLOW_MIRROR and side is not None and side != facing(spot) for side, spot in zip(sides, spots)
    ]
    return paths_for(spots, mirrors)


def pointing_side(
    fingertip: tuple[float, float] | None, silhouette: tuple[float, float, float, float] | None
) -> str | None:
    """Which side of the body the hand is on, in plate coordinates. None when centered or unknown."""
    if fingertip is None or silhouette is None:
        return None
    offset = fingertip[0] - (silhouette[0] + silhouette[2]) / 2
    if abs(offset) < POINT_OFFSET:
        return None
    return "left" if offset < 0 else "right"


def reach_side(reach: tuple[float, float] | None) -> str | None:
    """The side an arm clearly reaches out to, from detect_reach. None when neither stands out."""
    if reach is None:
        return None
    left, right = reach
    if left >= REACH_MIN and left >= REACH_RATIO * right:
        return "left"
    if right >= REACH_MIN and right >= REACH_RATIO * left:
        return "right"
    return None


def gesture_side(
    reach: tuple[float, float] | None,
    fingertip: tuple[float, float] | None,
    silhouette: tuple[float, float, float, float] | None,
) -> str | None:
    """Which side the rendered gesture points to.

    The arm's reach from the green-screen outline decides: it sees the whole arm in
    every frame, even when the hand tracker misses a moving hand. The fingertip is
    the fallback, and only counts when it sits clearly outside the torso.
    """
    return reach_side(reach) or pointing_side(fingertip, silhouette)


def flip_side(side: str | None) -> str | None:
    return {"left": "right", "right": "left"}.get(side)


def hand_raised(
    fingertip: tuple[float, float] | None, silhouette: tuple[float, float, float, float] | None
) -> bool:
    """Whether the hand is high on the body (chest or above), in plate coordinates."""
    if fingertip is None or silhouette is None or silhouette[3] <= silhouette[1]:
        return False
    return (fingertip[1] - silhouette[1]) / (silhouette[3] - silhouette[1]) < RAISED_SHARE


def mirror_point(point: tuple[float, float] | None) -> tuple[float, float] | None:
    return None if point is None else (1 - point[0], point[1])


def mirror_box(
    box: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    return None if box is None else (1 - box[2], box[1], 1 - box[0], box[3])


def wants_walk(mode: str, actions: list | None) -> bool:
    """Walk when asked to always, or in auto mode when the reviewed prompt asked for walking."""
    mode = (mode or "auto").strip().lower()
    if mode == "always":
        return True
    if mode == "never":
        return False
    for action in actions or []:
        label = action.get("label") if isinstance(action, dict) else action
        if label == "walk":
            return True
    return False
