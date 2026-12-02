"""BERT tokenization and action identification."""

from __future__ import annotations

import threading
from typing import Protocol

from expressive_avatars.catalog import (
    ACTION_ALIASES,
    ACTIONS,
    OBJECT_ALIASES,
    OBJECTS,
    PHYSICAL_ACTIONS,
    alias_in,
    opening_action,
    starts_as_direction,
)
from expressive_avatars.scripting import (
    AVATAR_LIMIT,
    Match,
    PromptRejected,
    SentencePlan,
    dedupe_matches,
    ensure_allowed,
    lesson_steps,
    split_sentences,
)
from expressive_avatars.vectors import centroid, cosine, normalize, subtract


class Embedder(Protocol):
    def tokenize(self, text: str) -> list[str]:
        """Return the tokens stored with the review."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one vector per text."""


class BertEmbedder:
    """Mean-pooled bert-base-uncased. The checkpoint downloads on first use."""

    def __init__(self, model_name: str = "bert-base-uncased", device: str = "cpu") -> None:
        try:
            import logging

            logging.disable(logging.WARNING)
            try:
                import os

                os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
                import torch
                from transformers import BertModel, BertTokenizer
                from transformers.utils import logging as transformers_logging
            finally:
                logging.disable(logging.NOTSET)
            transformers_logging.set_verbosity_error()
            transformers_logging.disable_progress_bar()
            logging.getLogger("torch").setLevel(logging.ERROR)
        except ImportError as exc:
            raise RuntimeError(
                "BERT dependencies are missing. Install them with: pip install -r requirements.txt"
            ) from exc

        self._torch = torch
        self.device = device
        self.model_name = model_name
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertModel.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()

    def tokenize(self, text: str) -> list[str]:
        return self.tokenizer.tokenize(text)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        torch = self._torch
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=96,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = self.model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)
        return pooled.cpu().tolist()


class ActionIdentifier:
    def __init__(
        self,
        embedder: Embedder,
        *,
        action_threshold: float = 0.42,
        object_threshold: float = 0.42,
        model_name: str = "bert-base-uncased",
    ) -> None:
        self.embedder = embedder
        self.action_threshold = action_threshold
        self.object_threshold = object_threshold
        self.model_name = model_name
        self._action_phrases = _flatten(ACTIONS)
        self._object_phrases = _flatten(OBJECTS)
        action_vectors = embedder.embed([phrase for _, phrase in self._action_phrases])
        object_vectors = embedder.embed([phrase for _, phrase in self._object_phrases])
        self._action_centroid = centroid(action_vectors)
        self._object_centroid = centroid(object_vectors)
        self._action_vectors = [_center(vector, self._action_centroid) for vector in action_vectors]
        self._object_vectors = [_center(vector, self._object_centroid) for vector in object_vectors]

    def analyze(self, prompt: str) -> dict:
        text = (prompt or "").strip()
        if not text:
            raise ValueError("Enter a prompt before refining it.")
        ensure_allowed(text)

        sentences = split_sentences(text)
        sentence_vectors = self.embedder.embed(sentences)
        plans: list[SentencePlan] = []
        for sentence, vector in zip(sentences, sentence_vectors):
            actions = self._score(
                sentence,
                vector,
                self._action_phrases,
                self._action_vectors,
                self._action_centroid,
                self.action_threshold,
                ACTION_ALIASES,
            )
            objects = self._score(
                sentence,
                vector,
                self._object_phrases,
                self._object_vectors,
                self._object_centroid,
                self.object_threshold,
                OBJECT_ALIASES,
            )
            forced = opening_action(sentence)
            if forced and all(match.label != forced for match in actions):
                actions.insert(0, Match(forced, 1.0, sentence, True))
            plans.append(
                SentencePlan(
                    text=sentence,
                    actions=[match for match in actions if match.label not in _UNUSED_ACTIONS],
                    objects=[match for match in objects if match.label not in _UNUSED_OBJECTS],
                    equations=[],
                    is_direction=starts_as_direction(sentence),
                )
            )

        actions = dedupe_matches([match for plan in plans for match in plan.actions])
        objects = dedupe_matches([match for plan in plans for match in plan.objects])
        steps, _clipped = lesson_steps(text)
        script = " ".join(step["speech"] for step in steps)
        limitations = [AVATAR_LIMIT]
        if not any(match.label == "point" for match in actions):
            limitations.append("No pointing was detected. The board still shows the lesson text.")

        return {
            "original_prompt": text,
            "model": self.model_name,
            "tokens": self.embedder.tokenize(text),
            "actions": [match.to_dict() for match in actions],
            "objects": [match.to_dict() for match in objects],
            "interactions": _interactions(plans),
            "overlay_text": [step["board"] for step in steps],
            "steps": steps,
            "script_text": script,
            "direction_notes": [step["motion"] for step in steps],
            "limitations": limitations,
        }

    def _score(
        self,
        sentence: str,
        vector: list[float],
        phrases: list[tuple[str, str]],
        centered_prototypes: list[list[float]],
        center_vector: list[float],
        threshold: float,
        aliases: dict[str, list[str]],
    ) -> list[Match]:
        centered = _center(vector, center_vector)
        best: dict[str, float] = {}
        for (label, _phrase), prototype in zip(phrases, centered_prototypes):
            score = cosine(centered, prototype)
            if label not in best or score > best[label]:
                best[label] = score
        matches = []
        for label, score in best.items():
            lexical = alias_in(sentence, aliases.get(label, []))
            if score >= threshold or lexical:
                matches.append(Match(label, round(score, 4), sentence, lexical))
        matches.sort(key=lambda item: item.score, reverse=True)
        return matches


# The lesson points at blackboard text. These stay out of the review.
# "walk" is kept: in auto mode it turns on the walking composite.
_UNUSED_ACTIONS = {"write", "demonstrate"}
_UNUSED_OBJECTS = {"equation"}


def _flatten(catalog: dict[str, list[str]]) -> list[tuple[str, str]]:
    return [(label, phrase) for label, phrases in catalog.items() for phrase in phrases]


def _center(vector: list[float], center_vector: list[float]) -> list[float]:
    return normalize(subtract(vector, center_vector))


def _interactions(plans: list[SentencePlan]) -> list[str]:
    found: list[str] = []
    for plan in plans:
        for action in plan.actions:
            if action.label not in PHYSICAL_ACTIONS:
                continue
            if plan.objects:
                for obj in plan.objects:
                    text = f"{action.label} {obj.label}"
                    if text not in found:
                        found.append(text)
            elif action.label not in found:
                found.append(action.label)
    return found


_IDENTIFIER: ActionIdentifier | None = None
_LOCK = threading.Lock()


def get_identifier(
    *,
    model_name: str,
    device: str,
    action_threshold: float,
    object_threshold: float,
) -> ActionIdentifier:
    global _IDENTIFIER
    with _LOCK:
        if _IDENTIFIER is None:
            print(
                f"Loading {model_name} on {device}. The first run downloads the weights.",
                flush=True,
            )
            embedder = BertEmbedder(model_name=model_name, device=device)
            _IDENTIFIER = ActionIdentifier(
                embedder,
                action_threshold=action_threshold,
                object_threshold=object_threshold,
                model_name=model_name,
            )
        return _IDENTIFIER


__all__ = ["ActionIdentifier", "BertEmbedder", "Embedder", "PromptRejected", "get_identifier"]
