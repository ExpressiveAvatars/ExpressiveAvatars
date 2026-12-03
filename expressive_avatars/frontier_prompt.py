"""Frontier prompt generation and blackboard action planning via OpenAI GPT-6 Luna."""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel, Field

from expressive_avatars.scripting import (
    AVATAR_LIMIT,
    DEFAULT_POINT_MOTION,
    ensure_allowed,
    normalize_steps,
    video_title,
    word_budget,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class OpenAIPromptError(RuntimeError):
    """Raised when the OpenAI frontier prompt request cannot be completed."""


class DetailedDescription(BaseModel, extra="forbid"):
    description: str = Field(
        description=(
            "A clear, engaging educational video description covering the concept, "
            "key takeaways, pacing, and teaching style."
        )
    )


class SuggestedAction(BaseModel, extra="forbid"):
    step: int = Field(description="Sequential step number (1, 2, or 3).")
    board_text: str = Field(
        description="Short concise line or equation to display on the blackboard (under 10 words)."
    )
    pointing_action: str = Field(
        description="What the avatar points at on the blackboard and how it connects to the lesson."
    )


class SuggestedActionList(BaseModel, extra="forbid"):
    actions: list[SuggestedAction] = Field(
        description="Ordered list of 1 to 3 sequential blackboard pointing actions."
    )


class VideoStepPlan(BaseModel, extra="forbid"):
    index: int = Field(description="Sequential step number (1, 2, or 3).")
    board: str = Field(
        description="Concise blackboard text rendered beside the fingertip (e.g. 'Step 1: p = m * v')."
    )
    speech: str = Field(
        description="Short spoken narration for this step so total speech across all steps fits the word budget."
    )
    motion: str = Field(
        description=(
            "HeyGen Avatar IV motion_prompt instructing the avatar to point with a small gesture "
            "while keeping the pointing hand close to the chest."
        )
    )


class VideoPromptPlan(BaseModel, extra="forbid"):
    title: str = Field(description="Short video title (under 80 characters).")
    video_prompt: str = Field(
        description=(
            "Complete, detailed video generation prompt combining lesson narrative, visual blackboard beats, "
            "and avatar delivery guidance."
        )
    )
    steps: list[VideoStepPlan] = Field(
        description="1 to 3 sequential scene plates for HeyGen Avatar IV and blackboard compositing."
    )


class FrontierPrompter:
    """Three-stage frontier prompt assistant backed by OpenAI Responses API (GPT-6 Luna)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "gpt-6-luna",
        reasoning_effort: str = "low",
        client=None,
    ) -> None:
        self.api_key = (api_key or "").strip()
        self.model = (model or "gpt-6-luna").strip()
        self.reasoning_effort = (reasoning_effort or "low").strip()
        self._client = client

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise OpenAIPromptError(
                "OPENAI_API_KEY is empty. Add your OpenAI API key to .env to use GPT-6 Luna."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised only before pip install
            raise OpenAIPromptError(
                "The openai package is not installed. Run: pip install -r requirements.txt"
            ) from exc
        self._client = OpenAI(api_key=self.api_key)
        return self._client

    def _structured_call(
        self,
        *,
        instructions: str,
        user_input: str,
        schema_model: type[SchemaT],
    ) -> SchemaT:
        client = self._get_client()
        try:
            response = client.responses.create(
                model=self.model,
                instructions=instructions,
                input=user_input,
                reasoning={"effort": self.reasoning_effort},
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema_model.__name__,
                        "strict": True,
                        "schema": schema_model.model_json_schema(),
                    }
                },
            )
        except OpenAIPromptError:
            raise
        except Exception as exc:
            raise OpenAIPromptError(f"OpenAI request failed: {exc}") from exc

        raw_text = (getattr(response, "output_text", None) or "").strip()
        if not raw_text:
            raise OpenAIPromptError("OpenAI returned an empty response.")
        try:
            return schema_model.model_validate_json(raw_text)
        except Exception as exc:
            raise OpenAIPromptError(f"OpenAI returned invalid structured output: {exc}") from exc

    def expand_description(self, brief: str) -> dict:
        """Stage 1: Expand a brief topic or rough idea into a detailed educational video description."""
        cleaned = (brief or "").strip()
        if not cleaned:
            raise ValueError("Enter a topic or video description first.")
        ensure_allowed(cleaned)

        instructions = (
            "You are an educational video producer helping a teacher plan a short avatar lesson "
            "in front of a blackboard. Expand the user's brief topic into a detailed, clear video "
            "description (3-5 sentences) specifying: what concept is taught, the logical progression "
            "of ideas, the target audience tone, and what the viewer should understand by the end."
        )
        parsed = self._structured_call(
            instructions=instructions,
            user_input=f"Topic / brief description:\n{cleaned}",
            schema_model=DetailedDescription,
        )
        return {
            "model": self.model,
            "brief": cleaned,
            "description": parsed.description.strip(),
        }

    def suggest_actions(self, description: str, max_steps: int = 3) -> dict:
        """Stage 2: Suggest sequential blackboard pointing actions from the Stage 1 description."""
        cleaned = (description or "").strip()
        if not cleaned:
            raise ValueError("Complete the video description before suggesting blackboard actions.")
        ensure_allowed(cleaned)

        count = max(1, min(3, max_steps))
        instructions = (
            "You are choreographing a short educational avatar video recorded against a blackboard. "
            f"Based on the video description, propose 1 to {count} sequential pointing beats as the "
            "lesson progresses. Each step needs a concise blackboard line (or equation) and a clear "
            "description of what the avatar points at on the board. Keep board lines crisp and visual; "
            "do not ask the avatar to walk away, write with chalk, or handle physical props."
        )
        parsed = self._structured_call(
            instructions=instructions,
            user_input=f"Video description:\n{cleaned}",
            schema_model=SuggestedActionList,
        )
        suggested = []
        lines = []
        for idx, action in enumerate(parsed.actions[:count], start=1):
            board_text = " ".join(action.board_text.split())
            pointing = " ".join(action.pointing_action.split())
            suggested.append({"step": idx, "board_text": board_text, "pointing_action": pointing})
            lines.append(f"Step {idx}: {board_text} — {pointing}")
        return {
            "model": self.model,
            "description": cleaned,
            "actions_text": "\n".join(lines),
            "suggested_steps": suggested,
        }

    def build_video_prompt(
        self,
        description: str,
        actions_text: str,
        *,
        max_seconds: int = 10,
    ) -> dict:
        """Stage 3: Combine description and blackboard actions into a HeyGen-ready prompt plan."""
        cleaned_desc = (description or "").strip()
        cleaned_actions = (actions_text or "").strip()
        if not cleaned_desc:
            raise ValueError("Enter a video description before generating the video prompt.")
        if not cleaned_actions:
            raise ValueError("Enter or suggest blackboard pointing actions first.")
        ensure_allowed(cleaned_desc)
        ensure_allowed(cleaned_actions)

        budget = word_budget(max_seconds)
        budget_note = (
            f"Keep the combined 'speech' across all steps concise and natural, totaling AT MOST {budget} words "
            f"(about {max_seconds} seconds at ~2 words/sec)."
            if max_seconds > 0
            else "Keep each step's 'speech' concise, natural, and well-paced for spoken narration."
        )
        instructions = (
            "You are generating a production-ready video prompt for HeyGen Avatar IV with green-screen "
            "blackboard compositing.\n"
            "Inputs: (1) a detailed video description and (2) blackboard pointing actions.\n"
            "Output:\n"
            "- 'title': short lesson title.\n"
            "- 'video_prompt': a complete, detailed director/generation prompt describing the teaching "
            "goal, visual progression, avatar demeanor, and blackboard synchronization.\n"
            "- 'steps': 1 to 3 sequential plates. For each step:\n"
            "  * 'board': concise text drawn onto the blackboard beside the avatar's fingertip (include 'Step N: ...').\n"
            f"  * 'speech': spoken narration for that plate. {budget_note}\n"
            f"  * 'motion': HeyGen motion_prompt tailored to this beat, always starting with: \"{DEFAULT_POINT_MOTION}\" "
            "followed by subtle facial expression or pacing cues consistent with Avatar IV constraints "
            "(the avatar stays stationary, keeps the pointing hand close to the chest, and does not walk or write)."
        )
        parsed = self._structured_call(
            instructions=instructions,
            user_input=(
                f"Video description:\n{cleaned_desc}\n\n"
                f"Blackboard pointing actions:\n{cleaned_actions}"
            ),
            schema_model=VideoPromptPlan,
        )
        steps, clipped = normalize_steps(
            [step.model_dump() for step in parsed.steps],
            max_seconds=max_seconds,
        )
        return {
            "model": self.model,
            "title": (parsed.title or "").strip() or video_title(cleaned_desc),
            "description": cleaned_desc,
            "actions_text": cleaned_actions,
            "original_prompt": cleaned_desc,
            "video_prompt": (parsed.video_prompt or "").strip(),
            "steps": steps,
            "clipped": clipped,
            "max_seconds": max_seconds,
            "script_text": " ".join(step["speech"] for step in steps),
            "overlay_text": [step["board"] for step in steps],
            "direction_notes": [step["motion"] for step in steps],
            "limitations": [AVATAR_LIMIT],
        }


__all__ = [
    "DetailedDescription",
    "FrontierPrompter",
    "OpenAIPromptError",
    "SuggestedAction",
    "SuggestedActionList",
    "VideoPromptPlan",
    "VideoStepPlan",
]
