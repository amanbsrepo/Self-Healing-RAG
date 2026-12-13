"""Validate model structures, coverage, citations, and extractive support."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from .guardrails import sentences, unsafe_text, valid_text
from .models import Chunk, Claim, EvidenceSpan


_ID = re.compile(r"[A-Za-z0-9_.:@-]{1,180}")
_CITATION = re.compile(r"\[([^\[\]]+)\]")
MAX_CLAIMS = 12
MAX_EVIDENCE = 6


class ValidationError(ValueError):
    """The message is a safe machine-readable code."""


@dataclass(frozen=True)
class DraftClaim:
    text: str
    citations: tuple[str, ...] = ()
    quotes: tuple[str, ...] = ()


@dataclass(frozen=True)
class AnswerDraft:
    answer: str
    claims: tuple[DraftClaim, ...]

    def for_critic(self) -> str:
        return " ".join(
            " ".join((claim.text, *(f"[{chunk_id}]" for chunk_id in claim.citations)))
            for claim in self.claims
        )


def encode_draft(lines: Sequence[tuple[str, str]]) -> str:
    return json.dumps({
        "answer": " ".join(text for text, _ in lines),
        "claims": [
            {"text": text, "evidence": [{"chunk_id": chunk_id, "quote": text}]}
            for text, chunk_id in lines
        ],
    })


def canonical(text: str) -> str:
    return " ".join(text.split())


def json_object(raw: str | dict, limit: int) -> dict:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValidationError("duplicate_json_key")
            result[key] = value
        return result

    try:
        if isinstance(raw, dict):
            raw = json.dumps(raw)
        if not isinstance(raw, str) or len(raw) > limit:
            raise ValidationError("response_size_or_type")
        payload = json.loads(raw, object_pairs_hook=unique)
    except (TypeError, RecursionError, json.JSONDecodeError):
        raise ValidationError("malformed_json") from None
    if not isinstance(payload, dict):
        raise ValidationError("invalid_object")
    return payload


def claim_text(value: Any, limit: int) -> str:
    if (
        not isinstance(value, str) or not valid_text(value, limit)
        or any(mark in value for mark in ("[", "]", "<", ">")) or unsafe_text(value)
        or len(sentences(value)) != 1
    ):
        raise ValidationError("invalid_claim_text")
    return canonical(value)


def citation_ids(values: Any) -> tuple[str, ...]:
    if (not isinstance(values, list) or len(values) > MAX_EVIDENCE
            or any(not isinstance(value, str) or not _ID.fullmatch(value) for value in values)
            or len(set(values)) != len(values)):
        raise ValidationError("invalid_or_duplicate_citations")
    return tuple(values)


def parse_draft(raw: Any, limit: int, *, require_structured: bool = False) -> AnswerDraft:
    if isinstance(raw, str) and not valid_text(raw, limit):
        raise ValidationError("response_size_or_type")
    if require_structured or isinstance(raw, dict) or (
        isinstance(raw, str) and raw.lstrip().startswith(("{", "```", "["))
    ):
        payload = json_object(raw, limit)
        rows = payload.get("claims")
        if (set(payload) != {"answer", "claims"} or not isinstance(rows, list)
                or not 1 <= len(rows) <= MAX_CLAIMS or not isinstance(payload["answer"], str)):
            raise ValidationError("invalid_answer_schema")
        claims = []
        for row in rows:
            if not isinstance(row, dict) or set(row) != {"text", "evidence"}:
                raise ValidationError("invalid_claim_schema")
            evidence = row["evidence"]
            if not isinstance(evidence, list) or not 1 <= len(evidence) <= MAX_EVIDENCE:
                raise ValidationError("missing_evidence")
            if any(not isinstance(entry, dict) or set(entry) != {"chunk_id", "quote"}
                   for entry in evidence):
                raise ValidationError("invalid_evidence_span")
            claims.append(DraftClaim(
                claim_text(row["text"], limit),
                citation_ids([entry["chunk_id"] for entry in evidence]),
                tuple(claim_text(entry["quote"], limit) for entry in evidence),
            ))
        if canonical(payload["answer"]) != " ".join(claim.text for claim in claims):
            raise ValidationError("draft_claim_coverage")
        draft = AnswerDraft(payload["answer"], tuple(claims))
    else:
        if not isinstance(raw, str):
            raise ValidationError("response_size_or_type")
        # Compatibility for older adapters that return sentence-level inline citations.
        parts = re.split(r"((?:\s*\[[^\[\]]+\])+)", raw)
        claims = []
        for index in range(0, len(parts), 2):
            prose = parts[index].strip()
            ids = citation_ids(_CITATION.findall(parts[index + 1])) if index + 1 < len(parts) else ()
            if ids and len(sentences(prose)) != 1:
                raise ValidationError("citation_claim_mismatch")
            claims.extend(DraftClaim(claim_text(line, limit), ids) for line in sentences(prose))
        draft = AnswerDraft(raw, tuple(claims))
    if not 1 <= len(draft.claims) <= MAX_CLAIMS:
        raise ValidationError("invalid_claim_count")
    if len({canonical(claim.text) for claim in draft.claims}) != len(draft.claims):
        raise ValidationError("duplicate_claim")
    return draft


def spans_for(
    claim: DraftClaim, ids: tuple[str, ...], chunks: Sequence[Chunk]
) -> list[EvidenceSpan]:
    if not ids or (claim.citations and set(claim.citations) != set(ids)):
        raise ValidationError("missing_or_mismatched_citation")
    by_id = {chunk.id: chunk for chunk in chunks}
    spans = []
    quotes = dict(zip(claim.citations, claim.quotes))
    for chunk_id in ids:
        chunk = by_id.get(chunk_id)
        if chunk is None:
            raise ValidationError("unknown_citation")
        if unsafe_text(chunk.text):
            raise ValidationError("unsafe_cited_evidence")
        quote = quotes.get(chunk_id, claim.text)
        if canonical(quote) != canonical(claim.text):
            raise ValidationError("quote_claim_mismatch")
        for sentence in sentences(chunk.text):
            if canonical(sentence) == canonical(quote):
                start = chunk.text.index(sentence)
                spans.append(EvidenceSpan(chunk_id, sentence, start, start + len(sentence)))
                break
        else:
            raise ValidationError("quote_not_in_evidence")
    if not claim.citations:
        raise ValidationError("missing_draft_citation")
    return spans


def render(claims: Sequence[Claim]) -> str:
    return " ".join(
        f"{claim.text} {' '.join(f'[{chunk_id}]' for chunk_id in claim.evidence_chunk_ids)}"
        for claim in claims
    )
