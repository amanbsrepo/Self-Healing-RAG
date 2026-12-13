"""Request-scoped, allowlisted telemetry shared by the graph and local worker."""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Protocol
from uuid import UUID, uuid4

from .logger import get_logger
from .model_artifacts import EMBEDDING_MODEL, EMBEDDING_REVISION, RERANKER_MODEL, RERANKER_REVISION

if TYPE_CHECKING:
    from .config import Settings


logger = get_logger(__name__)
_MAX_EVENTS = 512
STAGES = frozenset({
    "request", "validation", "retrieval", "vector_search", "bm25_search", "rrf", "reranking",
    "generation", "claim_verification", "citation_validation", "retry_decision",
    "provider_retry", "model_worker", "final",
    "agent_routing", "agent_planning", "agent_handoff", "agent_specialists", "agent_tool",
    "agent_synthesis", "agent_verification", "agent_recovery",
})
ERRORS = frozenset({
    "retrieval_error", "generation_error", "critic_error", "budget_exhausted", "invalid_output",
    "retrieval_failed", "generation_failed", "critic_unavailable", "unexpected_error",
    "local_embedding_unavailable", "local_model_unavailable", "local_inference_error",
    "deadline", "worker_capacity", "model_calls", "tokens", "budget",
    "provider_auth", "provider_timeout", "provider_rate_limit", "provider_unavailable",
    "provider_configuration", "provider_failure", "provider_invalid_response",
    "reranker_input_limit", "reranker_duplicate_candidates", "reranker_model_unavailable",
    "reranker_inference_failed", "reranker_invalid_scores", "reranker_missing_provenance",
    "graph_transitions", "planning_depth", "tool_calls", "subquestions", "retrieval_rounds",
    "invalid_route", "invalid_plan", "invalid_handoff", "invalid_tool_call", "unknown_tool",
    "unauthorized_tool_arguments", "invalid_tool_result", "snapshot_required", "specialist_failed",
})
REASONS = ERRORS | {
    "unsafe_input", "empty_input", "unsafe_evidence", "no_evidence", "insufficient_evidence",
    "model_abstained", "unsupported_claims", "ambiguous_question", "conflicting_evidence", "attempt_limit",
    "out_of_scope", "incomplete_answer",
}
_ENUMS = {
    "outcome": {"ok", "fallback", "error", "rejected"},
    "reason": REASONS, "error_category": ERRORS,
    "retrieval_mode": {"vector", "bm25", "hybrid"},
    "embedding_model": {"hashing-512", EMBEDDING_MODEL},
    "embedding_revision": {EMBEDDING_REVISION},
    "reranker_model": {RERANKER_MODEL}, "reranker_revision": {RERANKER_REVISION},
    "strategy": {"initial", "critic_reformulated_query", "increase_retrieval_depth", "regenerate", "agent_task_search"},
    "decision": {"retrieve", "generate", "end"},
    "generation_backend": {"stub", "openai", "anthropic"},
    "model_role": {"embedding", "reranker"},
    "operation": {"load", "encode", "score"},
    "rerank_status": {"applied", "failed", "disabled", "skipped_empty", "incomplete"},
    "workflow": {"direct", "routed", "agentic"}, "handoff": {"direct", "specialists"},
    "route_category": {"simple", "exact", "semantic", "complex", "ambiguous", "potential_conflict", "invalid"},
    "routing_reason": {"input_rejected", "independent_requirements", "missing_referent", "literal_match",
                       "single_value_or_conflict_cue", "semantic_cue", "single_requirement", "structured_decision",
                       "invalid_route"},
    "tool_name": {"vector_search", "bm25_search", "hybrid_search"},
}
_INTS = frozenset({
    "attempt", "retry_count", "top_k", "retrieved_count", "eligible_count", "verified_claims",
    "citation_count", "model_calls", "max_model_calls", "max_request_tokens", "charged_tokens",
    "reported_input_tokens", "reported_output_tokens", "estimated_input_tokens",
    "estimated_output_tokens", "responses_with_reported_usage", "rerank_candidate_k",
    "responses_with_reported_input", "responses_with_reported_output", "rerank_batch_size", "dropped_events",
    "task_count", "covered_tasks", "tool_calls", "retrieval_rounds", "graph_transitions", "planning_depth",
})
_TIMES = frozenset({
    "duration_ms", "remaining_ms", "budget_ms", "queue_wait_ms", "worker_inference_ms", "worker_load_ms",
    "retry_backoff_ms",
})
_BOOLS = frozenset({"reranker_enabled", "recovery_eligible", "model_cache_hit", "worker_started"})


def _opaque_id(value: object) -> bool:
    if type(value) is not str or len(value) != 32:
        return False
    try:
        identifier = UUID(hex=value)
    except ValueError:
        return False
    return identifier.version == 4 and identifier.hex == value


def sanitize(fields: dict) -> dict:
    """Keep typed scalar fields only. Unknown names and nested objects are discarded."""
    clean = {}
    for key, value in fields.items():
        if key in _ENUMS and type(value) is str and value in _ENUMS[key]:
            clean[key] = value
        elif key in _INTS and type(value) is int and 0 <= value <= 2_000_000_000:
            clean[key] = value
        elif key in _TIMES and type(value) in (float, int) and 0 <= value <= 86_400_000 and math.isfinite(value):
            clean[key] = round(value, 3)
        elif key in _BOOLS and type(value) is bool:
            clean[key] = value
        elif key == "snapshot_id" and _opaque_id(value):
            clean[key] = value
    return clean


@dataclass(frozen=True)
class Event:
    run_id: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    stage: str
    phase: str
    timestamp: str
    fields: dict


class Exporter(Protocol):
    def export(self, events: tuple[Event, ...]) -> None: ...


@dataclass
class _Trace:
    run_id: str
    trace_id: str
    exporter: Exporter
    events: list[Event] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)
    reserved_finishes: int = 0
    dropped: int = 0
    closed: bool = False

    def publish(self, event: Event) -> bool:
        with self.lock:
            if self.closed:
                return False
            if event.phase == "start":
                if len(self.events) + self.reserved_finishes + 2 > _MAX_EVENTS:
                    self.dropped += 2
                    return False
                self.reserved_finishes += 1
            else:
                self.reserved_finishes -= 1
            self.events.append(event)
            return True

    def finish(self) -> None:
        with self.lock:
            self.closed = True
            # Retain start events for timed-out children. No late finish can alter this trace.
            if self.dropped:
                self.events[-1].fields["dropped_events"] = self.dropped
            payload = tuple(self.events)
        try:
            self.exporter.export(payload)
        except Exception:
            logger.warning("A telemetry exporter failed")


@dataclass
class _Span:
    trace: _Trace
    stage: str
    span_id: str
    parent_id: str | None
    fields: dict = field(default_factory=dict)

    def event(self, phase: str, **fields) -> Event:
        return Event(
            self.trace.run_id, self.trace.trace_id, self.span_id, self.parent_id,
            self.stage, phase, datetime.now(timezone.utc).isoformat(), sanitize(fields),
        )


_active: ContextVar[_Span | None] = ContextVar("rag_active_span", default=None)
_no_span = nullcontext()


def tracing_active() -> bool:
    return _active.get() is not None


def annotate(**fields) -> None:
    current = _active.get()
    if current is not None:
        current.fields.update(sanitize(fields))


@contextmanager
def _span(trace: _Trace, stage: str, span_id: str, parent_id: str | None, fields: dict):
    current = _Span(trace, stage, span_id, parent_id)
    started = perf_counter()
    published = trace.publish(current.event("start", **fields))
    token = _active.set(current if published else None)
    try:
        yield
    except BaseException:
        current.fields.setdefault("outcome", "error")
        if current.fields["outcome"] == "error":
            current.fields.setdefault("error_category", "unexpected_error")
        raise
    finally:
        _active.reset(token)
        if published:
            current.fields.setdefault("outcome", "ok")
            current.fields["duration_ms"] = (perf_counter() - started) * 1000
            trace.publish(current.event("finish", **current.fields))


def span(stage: str, **fields):
    parent = _active.get()
    if parent is None or stage not in STAGES:
        return _no_span
    return _span(parent.trace, stage, uuid4().hex, parent.span_id, fields)


@contextmanager
def _request(exporter: Exporter, run_id: str):
    trace = _Trace(run_id, uuid4().hex, exporter)
    try:
        with _span(trace, "request", trace.trace_id, None, {}):
            yield
    finally:
        trace.finish()


def trace_request(exporter: Exporter | None, run_id: str):
    return _request(exporter, run_id) if exporter is not None else _no_span


def exporter_for(settings: Settings) -> Exporter | None:
    if not settings.telemetry_enabled or not settings.telemetry_redaction_enabled:
        return None
    if settings.telemetry_backend == "local":
        from .observability.exporters import LocalExporter

        return LocalExporter(settings.telemetry_dir or settings.data_dir / "telemetry", settings.telemetry_retention)
    if settings.langsmith_enabled:
        from .observability.langsmith_export import configured_exporter

        return configured_exporter(settings.langsmith_project, settings.langsmith_api_key)
    return None
