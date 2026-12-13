from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal


FALLBACK_ANSWER = "I don't have enough information."
FallbackReason = Literal[
    "retrieval_error", "generation_error", "critic_error",
    "no_evidence", "model_abstained", "attempt_limit",
    "insufficient_evidence", "invalid_output", "unsupported_claims",
    "ambiguous_question", "conflicting_evidence", "unsafe_input", "unsafe_evidence",
    "budget_exhausted", "out_of_scope", "incomplete_answer",
]


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    source: str
    page: int = 1
    document_id: str | None = None
    content_sha256: str | None = None
    ordinal: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "source": self.source,
            "page": self.page,
            "document_id": self.document_id,
            "content_sha256": self.content_sha256,
            "ordinal": self.ordinal,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            id=str(data["id"]),
            text=str(data["text"]),
            source=str(data["source"]),
            page=int(data.get("page", 1)),
            document_id=data.get("document_id"),
            content_sha256=data.get("content_sha256"),
            ordinal=data.get("ordinal"),
        )


@dataclass(frozen=True)
class RetrievalProvenance:
    snapshot_id: str
    final_rank: int
    vector_rank: int | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    candidate_rank: int | None = None
    reranker_score: float | None = None
    reranked_rank: int | None = None


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float
    provenance: RetrievalProvenance | None = None

    @property
    def id(self) -> str:
        return self.chunk.id


@dataclass
class Claim:
    text: str
    supported: bool
    evidence_chunk_ids: list[str] = field(default_factory=list)
    evidence_spans: list[EvidenceSpan] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceSpan:
    chunk_id: str
    quote: str
    start: int
    end: int


@dataclass
class CriticResult:
    grounded: bool
    claims: list[Claim] = field(default_factory=list)
    reformulated_query: str = ""
    error: str | None = None
    status: str = "ungrounded"
    reason: FallbackReason | None = None
    validation_errors: tuple[str, ...] = ()
    failure_code: str | None = None

    @property
    def unsupported_claims(self) -> list[Claim]:
        return [claim for claim in self.claims if not claim.supported]


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    source: str
    page: int
    text: str
    score: float


@dataclass(frozen=True)
class Source:
    chunk_id: str
    source: str
    snippet: str


@dataclass(frozen=True)
class AgentRun:
    workflow: str
    category: str
    routing_reason: str
    task_count: int = 0
    covered_tasks: int = 0
    tool_calls: int = 0
    retrieval_rounds: int = 0
    graph_transitions: int = 0
    clarification: str | None = None


@dataclass
class PipelineResult:
    query: str
    answer: str
    grounded: bool
    fallback: bool
    attempts: int
    citations: list[Citation] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    sources: list[Source] = field(default_factory=list)
    status: str = "unknown"
    critique_status: str = "unknown"
    run_id: str = ""
    attempt_trace: list[dict[str, Any]] = field(default_factory=list)
    fallback_reason: FallbackReason | None = None
    snapshot_version: str | None = None
    model_calls: int = 0
    token_usage: dict[str, int] | None = None
    failure_code: str | None = None
    validation_errors: tuple[str, ...] = ()
    recovery_eligible: bool = False
    retrieval_mode: str = "vector"
    reranker_enabled: bool = False
    agency: AgentRun | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        if self.agency is None:
            result.pop("agency")
        return result
