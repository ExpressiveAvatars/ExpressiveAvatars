"""Draw the lesson blackboard the avatar points at."""

from __future__ import annotations

import io
import textwrap

from PIL import Image, ImageDraw, ImageFont

_WIDTH = 1920
_HEIGHT = 1080
_SLOTS = ((90, 90), (90, 400), (90, 710))


def draw_blackboard(steps: list[dict]) -> bytes:
    """A wide board with up to three text lines on the left and room for the avatar on the right."""
    image = Image.new("RGB", (_WIDTH, _HEIGHT), "#16332c")
    draw = ImageDraw.Draw(image)
    draw.rectangle((36, 36, 1180, 1044), outline="#d7c7a1", width=10)
    title = ImageFont.load_default(size=54)
    body = ImageFont.load_default(size=36)
    for step, (left, top) in zip(steps[:3], _SLOTS):
        draw.text((left, top), f"Step {step['index']}", fill="#f3e6c4", font=title)
        wrapped = textwrap.fill(step.get("text") or "", width=34)
        draw.text((left, top + 78), wrapped, fill="#f7f4ee", font=body, spacing=8)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()
