"""Draw the lesson blackboard the avatar points at."""

from __future__ import annotations

import io
import textwrap

from PIL import Image, ImageDraw, ImageFont

from expressive_avatars.config import ROOT

_WIDTH = 1920
_HEIGHT = 1080
CHALK_FONT = ROOT / "fonts" / "Chalk.otf"
# Used when a time slice has no detected hand. Three lines still fit under the chalk sizes.
FALLBACK_SLOTS = ((90, 90), (90, 400), (90, 710))
TITLE_SIZE = 84
BODY_SIZE = 56
HEADING_COLOR = "#f3e6c4"
BODY_COLOR = "#f7f4ee"
# Charcoal, not green. A green board was being copied onto the generated forearm.
BOARD_COLOR = "#242220"


def chalk_font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(CHALK_FONT), size=size)


def draw_blackboard(steps: list[dict]) -> bytes:
    """A left-hand panel of chalk, ending before the avatar, with room for him on the right."""
    image = Image.new("RGB", (_WIDTH, _HEIGHT), BOARD_COLOR)
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 36, 620, 1044), outline="#d7c7a1", width=10)
    title = chalk_font(TITLE_SIZE)
    body = chalk_font(BODY_SIZE)
    for step, (left, top) in zip(steps[:3], FALLBACK_SLOTS):
        draw.text((left, top), f"Step {step['index']}", fill=HEADING_COLOR, font=title)
        wrapped = textwrap.fill(step.get("text") or "", width=14)
        draw.text((left, top + 78), wrapped, fill=BODY_COLOR, font=body, spacing=8)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
