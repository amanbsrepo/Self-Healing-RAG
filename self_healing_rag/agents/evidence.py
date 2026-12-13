"""Select coverage-aware evidence and independently check published task claims."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ..guardrails import evidence_issue, sentences, unsafe_text, valid_text
from ..llm import _meaningful_tokens, _tokens
from ..models import Chunk, Claim, FallbackReason, RetrievedChunk
from .planning import Task, identifier_terms


_NOISE = _tokens("when where who how often long much many rephrase paraphrase explain meaning "
                "date color size speak wording answer language please happen current")
_DIRECTIONS = re.compile(r"\b(east|west|north|south)bound\b", re.I)
_HISTORICAL = re.compile(r"\b(?:expired|withdrawn|superseded|former|draft|proposed|historical)\b", re.I)


def focus(question: str) -> set[str]:
    return _short_inflections(_meaningful_tokens(_DIRECTIONS.sub(r"\1", question)) - _NOISE)


def _short_inflections(words: set[str]) -> set[str]:
    # The baseline stemmer intentionally leaves short words such as "runs" intact.
    return {word[:-1] if len(word) == 4 and word.endswith("s") and word[-2] not in "siu"
            else word for word in words}


def relevant(question: str, text: str) -> bool:
    identifiers = identifier_terms(question)
    if identifiers:
        return identifiers <= identifier_terms(text)
    required = focus(question)
    return bool(required) and required <= _short_inflections(_tokens(_DIRECTIONS.sub(r"\1", text)))


def topical(question: str, chunks: Sequence[Chunk]) -> bool:
    required = focus(question)
    identifiers = identifier_terms(question)
    return any(
        identifiers & identifier_terms(chunk.text) if identifiers else required & _short_inflections(_tokens(chunk.text))
        for chunk in chunks
    )


@dataclass(frozen=True)
class TaskEvidence:
    task: Task
    hits: tuple[RetrievedChunk, ...]
    reason: FallbackReason | None


def assess(task: Task, hits: tuple[RetrievedChunk, ...], max_chars: int) -> TaskEvidence:
    safe = [hit for hit in hits if valid_text(hit.chunk.text, max_chars) and not unsafe_text(hit.chunk.text)]
    issue = evidence_issue(task.question, [hit.chunk for hit in safe])
    supported = tuple(
        hit for hit in safe if any(relevant(task.question, line) for line in sentences(hit.chunk.text))
    )
    active = tuple(hit for hit in supported if any(
        relevant(task.question, line) and not _HISTORICAL.search(line) for line in sentences(hit.chunk.text)
    ))
    if issue:
        return TaskEvidence(task, (), issue)
    if not supported and any(unsafe_text(hit.chunk.text) and relevant(task.question, hit.chunk.text) for hit in hits):
        return TaskEvidence(task, (), "unsafe_evidence")
    return TaskEvidence(task, active or supported, None if supported else "insufficient_evidence")


@dataclass(frozen=True)
class EvidenceBundle:
    hits: tuple[RetrievedChunk, ...]
    contexts: tuple[tuple[Task, tuple[Chunk, ...]], ...]

    @property
    def covered(self) -> int:
        return sum(bool(chunks) for _, chunks in self.contexts)


def aggregate(rows: tuple[TaskEvidence, ...], max_chars: int, max_chunks: int) -> EvidenceBundle:
    selected: dict[str, RetrievedChunk] = {}
    total = 0
    # First reserve one compact passage per task. Then distribute any spare budget by rank.
    ranked = [
        tuple(sorted(row.hits, key=lambda hit: len(hit.chunk.text) + len(hit.id)))
        for row in rows
    ]
    first = tuple(hits[0] for hits in ranked if hits)
    extras = tuple(
        row.hits[rank] for rank in range(max((len(row.hits) for row in rows), default=0))
        for row in rows if rank < len(row.hits)
    )
    for hit in (*first, *extras):
        size = len(hit.chunk.text) + len(hit.id)
        if hit.id not in selected and len(selected) < max_chunks and total + size <= max_chars:
            selected[hit.id] = hit
            total += size
    contexts = tuple((row.task, tuple(hit.chunk for hit in row.hits if hit.id in selected)) for row in rows)
    return EvidenceBundle(tuple(selected.values()), contexts)


def coverage(bundle: EvidenceBundle, claims: Sequence[Claim]) -> tuple[tuple[str, ...], bool]:
    matched = set()
    covered = []
    for task, chunks in bundle.contexts:
        evidence_ids = {chunk.id for chunk in chunks}
        indexes = {
            index for index, claim in enumerate(claims)
            if claim.supported and relevant(task.question, claim.text)
            and bool(evidence_ids & set(claim.evidence_chunk_ids))
        }
        if indexes:
            covered.append(task.id)
            matched.update(indexes)
    return tuple(covered), len(matched) == len(claims)
