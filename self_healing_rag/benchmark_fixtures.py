"""Deterministic faults for evaluating graph recovery independently of ranking."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Sequence

from .grounding import encode_draft, parse_draft
from .guardrails import sentences
from .models import Chunk, RetrievedChunk


REWRITTEN_QUERY = "Search the alternate fixture evidence"
SCENARIOS = {
    "miss_then_recover", "persistent_miss", "retrieval_error", "generation_error", "critic_error",
}


@dataclass(frozen=True)
class ControlledScenario:
    scenario: str
    distractor: Chunk
    evidence: Chunk | None = None

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        if self.scenario == "retrieval_error":
            raise RuntimeError("Injected retrieval failure")
        if self.scenario == "miss_then_recover" and query == REWRITTEN_QUERY:
            assert self.evidence is not None
            return [RetrievedChunk(self.evidence, 1.0)]
        return [RetrievedChunk(self.distractor, 1.0)]

    def generate_answer(self, query: str, chunks: Sequence[Chunk]) -> str:
        if self.scenario == "generation_error":
            raise RuntimeError("Injected generation failure")
        if chunks and chunks[0] == self.evidence:
            return encode_draft([(sentence, chunks[0].id) for sentence in sentences(chunks[0].text)])
        return "The draft contains an unsupported fixture value."

    def critique_answer(self, query: str, answer: str, chunks: Sequence[Chunk]) -> str:
        if self.scenario == "critic_error":
            raise RuntimeError("Injected critic failure")
        supported = bool(chunks and chunks[0] == self.evidence)
        return json.dumps({
            "verdict": "grounded" if supported else "ungrounded",
            "claims": [{
                "claim": claim.text,
                "supported": supported,
                "evidence_chunk_ids": [chunks[0].id] if supported else [],
            } for claim in parse_draft(answer, len(answer)).claims],
            "reformulated_query": REWRITTEN_QUERY,
        })
