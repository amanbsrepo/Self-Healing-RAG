"""Public API representations. Internal drafts, prompts, and raw evidence stay private."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..models import FallbackReason


RetrievalMode = Literal["vector", "bm25", "hybrid"]
Workflow = Literal["direct", "routed", "agentic"]


class RetrievalOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top_k: Annotated[int, Field(strict=True, ge=1, le=50)]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, Field(strict=True, min_length=1, max_length=20000)]
    retrieval_mode: RetrievalMode | None = None
    workflow: Workflow | None = None
    retrieval: RetrievalOptions | None = None


class DocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: Annotated[str, Field(strict=True, min_length=1, max_length=180)]
    content_base64: Annotated[str, Field(strict=True, min_length=1, max_length=2 * 1024 * 1024)]


class DocumentResponse(BaseModel):
    status: Literal["accepted", "duplicate"]
    document_id: str
    request_id: str


class EvidenceLocation(BaseModel):
    start: int
    end: int


class PublicCitation(BaseModel):
    chunk_id: str
    source: str
    page: int
    evidence: list[EvidenceLocation]


class Performance(BaseModel):
    elapsed_ms: float
    queue_wait_ms: float
    model_calls: int
    tool_calls: int


class QueryResponse(BaseModel):
    status: Literal["grounded", "abstained", "service_error"]
    answer: str
    grounded: bool
    fallback_reason: FallbackReason | None
    citations: list[PublicCitation]
    retrieval_mode: RetrievalMode
    workflow: Workflow
    attempts: int
    request_id: str
    run_id: str
    performance: Performance
    clarification: str | None = None


class AgentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, Field(strict=True, min_length=1, max_length=1000)]


class AgentEvidence(BaseModel):
    source: str
    quote: str


class AgentClaim(BaseModel):
    text: str
    evidence: list[AgentEvidence]


class AgentResponse(BaseModel):
    status: Literal["answered", "partial", "abstained", "rejected", "error"]
    answer: str
    claims: list[AgentClaim]
    plan: list[str]
    unanswered: list[str]
    attempts: int
    tool_calls: int
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float | None
    latency_ms: float
    error: str | None
    request_id: str


class ErrorResponse(BaseModel):
    status: Literal["error"] = "error"
    code: str
    message: str
    request_id: str


class Health(BaseModel):
    status: Literal["ok"] = "ok"


class Readiness(BaseModel):
    status: Literal["ready", "not_ready"]


class Capabilities(BaseModel):
    demo_mode: bool
    retrieval_modes: tuple[RetrievalMode, ...]
    workflows: tuple[Workflow, ...]
    max_top_k: int
    max_question_chars: int
    max_request_bytes: int
    max_concurrent_requests: int
    request_timeout_seconds: float
    protected_queries: bool
    protected_ingestion: bool
    embedding_backend: Literal["hashing", "sentence_transformers"]
    reranking_enabled: bool
    llm_agent_enabled: bool = False
