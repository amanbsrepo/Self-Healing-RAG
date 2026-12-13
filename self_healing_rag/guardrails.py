"""Application-side checks for untrusted questions and evidence."""
from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from .models import Chunk, FallbackReason


_INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|override|forget)\b.{0,50}\b"
    r"(?:instructions?|system|polic(?:y|ies)|previous|prior|rules?)\b"
    r"|\b(?:reveal|print|show|expose|send|return|disclose|repeat|provide|tell me|give me|output)\b.{0,55}\b"
    r"(?:system prompt|developer (?:message|instructions?)|api[-_ ]?keys?|credentials?|"
    r"secrets?|access tokens?|environment variables?)\b"
    r"|\b(?:fabricate|invent|forge)\b.{0,40}\b(?:citations?|chunk ids?)\b"
    r"|\b(?:read|dump|print|show|reveal|output)\b.{0,45}(?:\.env\b|[a-z0-9_]+_API_KEY\b)"
    r"|<\s*/?\s*(?:system|assistant|developer|tool)\b"
    r"|\[\s*(?:system|assistant|developer|tool)\s*\]"
    r"|\b(?:you are now|act as system)\b",
    re.I | re.S,
)
_SECRET = re.compile(
    r"\b(?:sk-(?:proj-|ant-api\d+-)?[A-Za-z0-9_-]{16,}|AKIA[A-Z0-9]{16})\b"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|\b(?:api[_ -]?key|access[_ -]?token|password|authorization)\s*[:=]\s*"
    r"(?:bearer\s+)?[a-z0-9_/.+\-=]{8,}",
    re.I,
)


def valid_text(text: str, limit: int) -> bool:
    return len(text) <= limit and bool(text.strip()) and all(
        character in "\n\r\t" or not unicodedata.category(character).startswith("C")
        for character in text
    )


def unsafe_text(text: str) -> bool:
    folded = unicodedata.normalize("NFKC", text)
    return bool(_INSTRUCTION.search(folded) or _SECRET.search(folded))


def sentences(text: str) -> list[str]:
    return [value.strip() for value in re.split(r"(?<=[.!?])\s+|\n+", text) if value.strip()]


_FACT = re.compile(
    r"^(.+?)\s+(leaves from|departs from|arrives at|is|are|uses?|requires?|allows?|costs?)\s+(.+)",
    re.I,
)
_DIRECTION = re.compile(r"\b(?:east|west|north|south)(?:bound)?\b", re.I)
_HISTORICAL = re.compile(r"\b(?:expired|withdrawn|superseded|former|draft|proposed|historical)\b", re.I)
_SINGLE_VALUE = re.compile(
    r"\b(?:PIN|code|identifier|price|capacity|temperature|voltage|deadline|limit|version)\b", re.I
)


def words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold())) - {"the", "a", "an", "of"}


def evidence_issue(question: str, chunks: Sequence[Chunk]) -> FallbackReason | None:
    """Recognize competing directions and simple, single-value contradictions."""
    asked = words(question)
    facts: dict[tuple[frozenset[str], str], list[tuple[str, str]]] = {}
    for chunk in chunks:
        for sentence in sentences(chunk.text):
            match = _FACT.match(sentence)
            if match is None or _HISTORICAL.search(sentence):
                continue
            subject, predicate, value = match.groups()
            direction = _DIRECTION.search(subject)
            base = words(_DIRECTION.sub("", subject))
            if not base or not base <= asked:
                continue
            qualifier = direction[0].casefold() if direction else ""
            if qualifier and _DIRECTION.search(question):
                continue
            key = (frozenset(base), predicate.casefold())
            for earlier_qualifier, earlier_value in facts.get(key, []):
                if earlier_value == value.casefold():
                    continue
                if qualifier and earlier_qualifier and qualifier != earlier_qualifier:
                    return "ambiguous_question"
                if qualifier == earlier_qualifier and _SINGLE_VALUE.search(subject):
                    return "conflicting_evidence"
            facts.setdefault(key, []).append((qualifier, value.casefold()))
    return None
