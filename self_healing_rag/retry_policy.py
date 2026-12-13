"""Decide whether one more bounded graph action can add value."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from .config import Settings
from .guardrails import unsafe_text, valid_text
from .models import FallbackReason


@dataclass(frozen=True)
class RetrievalAction:
    query: str
    depth: int
    strategy: str

    @property
    def key(self) -> tuple:
        return signature(self.query), self.depth


@dataclass(frozen=True)
class Recovery:
    route: Literal["retrieve", "generate"]
    retrieval: RetrievalAction | None = None


def signature(text: str) -> tuple[str, ...]:
    return tuple(sorted(set(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))))


def _valid_rewrite(value: str, settings: Settings) -> bool:
    if (not valid_text(value, settings.max_rewrite_chars) or unsafe_text(value)
            or any(mark in value for mark in "\r\n\t[]{}<>")):
        return False
    terms = re.findall(r"[^\W_]+", value.casefold())
    return bool(terms) and len(terms) <= max(4, 2 * len(set(terms)))


def next_action(
    settings: Settings, history: tuple[RetrievalAction, ...], reason: FallbackReason,
    rewrite: str, *, regenerated: bool, weak_evidence: bool,
) -> Recovery | None:
    if reason == "invalid_output":
        return None if regenerated else Recovery("generate")
    if reason == "model_abstained" and not weak_evidence:
        return None
    if reason not in {"unsupported_claims", "no_evidence", "insufficient_evidence", "model_abstained"}:
        return None
    current = history[-1]
    if len(history) == 1 and reason == "unsupported_claims" and _valid_rewrite(rewrite, settings):
        candidate = RetrievalAction(rewrite.strip(), current.depth, "critic_reformulated_query")
        if candidate.key != current.key:
            return Recovery("retrieve", candidate)
    wider = min(settings.max_top_k, max(current.depth + 1, 2 * current.depth))
    candidate = RetrievalAction(current.query, wider, "increase_retrieval_depth")
    if wider > current.depth and candidate.key not in {action.key for action in history}:
        return Recovery("retrieve", candidate)
    return None
