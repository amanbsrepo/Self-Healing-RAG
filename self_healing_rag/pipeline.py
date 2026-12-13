from __future__ import annotations

import math
import time
import uuid
from dataclasses import asdict
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context

from .config import Settings
from .critic import Critic
from .grounding import AnswerDraft, ValidationError, json_object, parse_draft, render
from .guardrails import evidence_issue, unsafe_text, valid_text
from .llm import LLMBackend
from .logger import get_logger
from .model_artifacts import ModelCacheError
from .models import AgentRun, Citation, Claim, FALLBACK_ANSWER, FallbackReason, PipelineResult, RetrievedChunk, Source
from .request_budget import BudgetExceeded, ProviderError, RequestBudget
from .retriever import HashingEmbedder, Retriever, SentenceTransformerEmbedder
from .retrieval.reranker import RerankError
from .retry_policy import RetrievalAction, next_action
from .telemetry import ERRORS, Exporter, annotate, exporter_for, span, trace_request, tracing_active
from .agents.planning import DecisionError, Task
from .models import Chunk

if TYPE_CHECKING:
    from .agents.planning import StructuredDecisions


logger = get_logger(__name__)
_SERVICE_ERRORS = {
    "retrieval_error": "Retrieval failed.",
    "generation_error": "Answer generation failed.",
    "critic_error": "Claim verification failed.",
    "budget_exhausted": "The request budget was exhausted.",
    "unsafe_input": "The question was rejected by input validation.",
    "invalid_output": "Generated output failed validation.",
}
_WEAK_RETRIEVAL_SCORE = 0.10


class RAGState(TypedDict, total=False):
    run_id: str
    original_query: str
    budget: RequestBudget
    retriever: Retriever
    snapshot_version: str | None
    retrieval_mode: str
    reranker_enabled: bool
    action: RetrievalAction
    history: tuple[RetrievalAction, ...]
    cycles: int
    chunks: list[RetrievedChunk]
    draft: AnswerDraft | None
    claims: list[Claim]
    reason: FallbackReason | None
    validation_errors: tuple[str, ...]
    failure_code: str | None
    rewrite: str
    weak_evidence: bool
    regenerated: bool
    recovery_eligible: bool
    route: str
    trace: list[dict[str, Any]]
    attempt_trace: list[dict[str, Any]]
    task_contexts: tuple[tuple[Task, tuple[Chunk, ...]], ...]
    agency_enabled: bool
    agency: AgentRun
    validate_hits: Callable[[list[RetrievedChunk], int], None]


class RAGPipeline:
    def __init__(
        self, settings: Settings, retriever: Retriever, backend: LLMBackend, critic: Critic,
        *, telemetry_exporter: Exporter | None = None,
        structured_decisions: StructuredDecisions | None = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.backend = backend
        self.critic = critic
        self.telemetry = (
            telemetry_exporter or exporter_for(settings)
            if settings.telemetry_enabled and settings.telemetry_redaction_enabled else None
        )
        graph = StateGraph(RAGState)
        graph.add_node("retrieve", self._observed("retrieval", self._retrieve))
        graph.add_node("generate", self._observed("generation", self._generate))
        graph.add_node("critique", self._observed("claim_verification", self._critique))
        graph.add_node("decide", self._observed("retry_decision", self._decide))
        graph.add_edge(START, "retrieve")
        graph.add_conditional_edges(
            "retrieve", lambda state: "decide" if state["reason"] else "generate",
            {"decide": "decide", "generate": "generate"},
        )
        graph.add_conditional_edges(
            "generate", lambda state: "decide" if state["reason"] else "critique",
            {"decide": "decide", "critique": "critique"},
        )
        graph.add_edge("critique", "decide")
        graph.add_conditional_edges(
            "decide", lambda state: state["route"],
            {"retrieve": "retrieve", "generate": "generate", "end": END},
        )
        self.graph = graph.compile()
        self.agentic_workflow = None
        if settings.rag_workflow != "direct":
            from .agents.workflow import AgenticWorkflow

            self.agentic_workflow = AgenticWorkflow(self, structured_decisions)

    @staticmethod
    def _observed(stage, node):
        @wraps(node)
        def observed(state):
            if state.get("agency_enabled"):
                state["budget"].reserve("graph_transitions")
                if stage == "retrieval":
                    state["budget"].reserve("retrieval_rounds")
            if not tracing_active():
                return node(state)
            with span(stage, attempt=len(state["history"])):
                result = node(state)
                reason = result.get("reason")
                annotate(**_outcome(reason, result.get("failure_code")), **state["budget"].telemetry_fields())
                return result
        return observed

    def _trace(self, state: RAGState, stage: str, started: float, **details: Any) -> list[dict]:
        event = {
            "node": stage, "run_id": state["run_id"], "attempt": len(state["history"]),
            "snapshot_version": state["snapshot_version"],
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
            "model_calls": state["budget"].model_calls, **details,
        }
        logger.info(
            "run_id=%s stage=%s attempt=%s snapshot=%s latency_ms=%s model_calls=%s decision=%s",
            event["run_id"], stage, event["attempt"], event["snapshot_version"],
            event["latency_ms"], event["model_calls"], event.get("reason") or event.get("strategy"),
        )
        if tracing_active():
            annotate(**details)
        return [*state["trace"], event]

    def _retrieve(self, state: RAGState) -> dict:
        started = time.perf_counter()
        action = state["action"]
        history = (*state["history"], action)
        retrieved = []
        reason = failure = None
        profile = None
        retriever = state["retriever"]
        profile_search = getattr(retriever, "profile", None)
        try:
            if callable(profile_search):
                profile = state["budget"].retrieve(lambda: profile_search(action.query, action.depth))
                found = profile.hits
            else:
                found = state["budget"].retrieve(lambda: retriever.search(action.query, action.depth))
            if not isinstance(found, list) or any(not isinstance(item, RetrievedChunk) for item in found):
                raise TypeError("Invalid retrieval response")
            validator = state.get("validate_hits")
            if validator is not None:
                validator(found, action.depth)
            retrieved = found[:action.depth]
        except BudgetExceeded as exc:
            reason, failure = "budget_exhausted", _budget_code(exc)
        except RerankError as exc:
            reason, failure = "retrieval_error", exc.code
        except DecisionError as exc:
            reason, failure = "retrieval_error", str(exc)
        except ModelCacheError:
            reason, failure = "retrieval_error", "local_embedding_unavailable"
        except Exception:
            reason, failure = "retrieval_error", "retrieval_failed"

        eligible = []
        context_size = 0
        seen = set()
        unsafe_found = False
        for item in retrieved:
            chunk = item.chunk
            if chunk.id in seen or not math.isfinite(item.score):
                continue
            size = len(chunk.text) + len(chunk.id)
            if size > self.settings.max_context_chars:
                continue
            if unsafe_text(chunk.text):
                unsafe_found = True
                continue
            if (context_size + size > self.settings.max_context_chars
                    or not valid_text(chunk.text, self.settings.max_context_chars)):
                continue
            context_size += size
            eligible.append(item)
            seen.add(chunk.id)
        # RRF and BM25 scores are ranking signals on different scales from cosine.
        weak = not any(
            (
                item.provenance.bm25_rank is not None
                or (item.provenance.vector_score is not None
                    and item.provenance.vector_score >= _WEAK_RETRIEVAL_SCORE)
            ) if item.provenance else item.score >= _WEAK_RETRIEVAL_SCORE
            for item in eligible
        )
        if reason is None:
            if not retrieved:
                reason = "no_evidence"
            elif not eligible:
                reason = "unsafe_evidence" if unsafe_found else "insufficient_evidence"
            else:
                reason = evidence_issue(state["original_query"], [item.chunk for item in eligible])
        attempt = {
            "attempt": len(history), "strategy": action.strategy, "top_k": action.depth,
            "query_changed": action.query != state["original_query"],
            "retrieval_mode": state["retrieval_mode"],
            "retrieved_chunks": [
                {"chunk_id": item.id, **(asdict(item.provenance) if item.provenance else {})}
                for item in retrieved
            ],
            "eligible_count": len(eligible), "snapshot_version": state["snapshot_version"],
        }
        if state["reranker_enabled"]:
            if failure and failure.startswith("reranker_"):
                attempt["rerank_status"] = "failed"
            else:
                attempt["rerank_status"] = profile.rerank_status if profile else "incomplete"
            attempt["rerank_latency_ms"] = (
                round(profile.rerank_ms, 3) if profile and profile.rerank_ms is not None else None
            )
            attempt["rerank_candidate_count"] = len(profile.pre_rerank) if profile else 0
            if failure:
                attempt["retrieval_failure_code"] = failure
        return {
            "history": history, "cycles": state["cycles"] + 1, "chunks": eligible,
            "draft": None, "claims": [], "rewrite": "", "reason": reason, "failure_code": failure,
            "validation_errors": (), "weak_evidence": weak, "regenerated": False,
            "attempt_trace": [*state["attempt_trace"], attempt],
            "trace": self._trace(
                state, "retrieve", started, attempt=len(history), top_k=action.depth,
                strategy=action.strategy, retrieved_count=len(retrieved),
                eligible_count=len(eligible), retrieval_mode=state["retrieval_mode"], reason=reason,
                rerank_status=attempt.get("rerank_status"), rerank_latency_ms=attempt.get("rerank_latency_ms"),
            ),
        }

    def _generate(self, state: RAGState) -> dict:
        started = time.perf_counter()
        draft = None
        reason = failure = None
        errors = ()
        try:
            task_contexts = state.get("task_contexts")
            synthesis = task_contexts and callable(getattr(self.backend, "synthesize_answer", None))
            method = "synthesize_answer" if synthesis else "generate_answer"
            context = task_contexts if synthesis else [item.chunk for item in state["chunks"]]
            raw = state["budget"].model(
                self.backend, method, state["original_query"], context,
            )
            abstained = raw == FALLBACK_ANSWER
            if isinstance(raw, str) and raw.lstrip().startswith("{"):
                payload = json_object(raw, self.settings.max_response_chars)
                abstained = set(payload) == {"abstain"} and payload["abstain"] is True
            if abstained:
                reason = "model_abstained"
            else:
                draft = parse_draft(
                    raw, self.settings.max_response_chars,
                    require_structured=bool(getattr(self.backend, "structured_output", False)),
                )
        except ValidationError as exc:
            reason, errors = "invalid_output", (str(exc),)
        except BudgetExceeded as exc:
            reason, failure = "budget_exhausted", _budget_code(exc)
        except ProviderError as exc:
            reason = "invalid_output" if exc.code == "provider_invalid_response" else "generation_error"
            failure = exc.code
        except Exception:
            reason, failure = "generation_error", "generation_failed"
        return {
            "draft": draft, "claims": [], "reason": reason, "failure_code": failure,
            "validation_errors": errors,
            "trace": self._trace(state, "generate", started, reason=reason, validation_errors=errors),
        }

    def _critique(self, state: RAGState) -> dict:
        started = time.perf_counter()
        draft = state["draft"]
        assert draft is not None
        chunks = [item.chunk for item in state["chunks"]]
        question = state["original_query"]
        answer = draft.for_critic()
        claims = []
        reason = failure = None
        errors = ()
        rewrite = ""
        try:
            result = self.critic.evaluate(
                question, answer, chunks, draft=draft, limit=self.settings.max_response_chars,
                call=lambda: state["budget"].model(
                    self.critic.backend, "critique_answer", question, answer, chunks,
                ),
            )
            claims = result.claims if result.grounded else []
            reason = None if claims else result.reason or "unsupported_claims"
            failure, errors, rewrite = result.failure_code, result.validation_errors, result.reformulated_query
        except BudgetExceeded as exc:
            reason, failure = "budget_exhausted", _budget_code(exc)
        except Exception:
            reason, failure = "critic_error", "critic_unavailable"
        return {
            "claims": claims, "reason": reason, "failure_code": failure,
            "validation_errors": errors, "rewrite": rewrite,
            "trace": self._trace(
                state, "critique", started, reason=reason, verified_claims=len(claims),
                validation_errors=errors,
            ),
        }

    def _decide(self, state: RAGState) -> dict:
        started = time.perf_counter()
        reason, failure = state["reason"], state["failure_code"]
        recovery = None
        try:
            state["budget"].remaining()
            if reason is not None:
                recovery = next_action(
                    self.settings, state["history"], reason, state["rewrite"],
                    regenerated=state["regenerated"], weak_evidence=state["weak_evidence"],
                )
        except BudgetExceeded as exc:
            reason, failure = "budget_exhausted", _budget_code(exc)

        eligible = state["recovery_eligible"] or (
            len(state["history"]) == 1 and recovery is not None and recovery.route == "retrieve"
        )
        route = "end"
        updates: dict[str, Any] = {}
        if recovery and state["cycles"] < self.settings.max_attempts:
            route = recovery.route
            if recovery.retrieval is not None:
                updates["action"] = recovery.retrieval
            else:
                updates.update(cycles=state["cycles"] + 1, regenerated=True)
        elif reason == "unsupported_claims" and state["cycles"] >= self.settings.max_attempts:
            reason, failure = "attempt_limit", "unsupported_claims"

        if tracing_active():
            strategy = updates["action"].strategy if "action" in updates else "regenerate" if route == "generate" else None
            annotate(strategy=strategy, retry_count=max(0, len(state["history"]) - 1))

        attempt = {
            **state["attempt_trace"][-1], "grounding_verdict": reason or "grounded",
            "decision": route, "model_calls": state["budget"].model_calls,
            "validation_errors": state["validation_errors"],
        }
        return {
            **updates, "route": route, "reason": reason, "failure_code": failure,
            "recovery_eligible": eligible,
            "attempt_trace": [*state["attempt_trace"][:-1], attempt],
            "trace": self._trace(
                state, "decide" if route != "end" else "fallback" if reason else "final",
                started, reason=reason, decision=route,
                usage=state["budget"].usage.copy() if state["budget"].usage else None,
            ),
        }

    def run(self, query: str, *, deadline: float | None = None) -> PipelineResult:
        run_id = uuid.uuid4().hex
        # LangGraph's automatic tracing can include state. Always use the explicit event exporter.
        with tracing_context(enabled=False, parent=False, inherit_parent_tags_and_metadata=False):
            with trace_request(self.telemetry, run_id):
                result = self._run(query, run_id, deadline=deadline)
                if tracing_active():
                    retries = sum(event.get("decision") in {"retrieve", "generate"} for event in result.trace)
                    annotate(**_outcome(result.fallback_reason, result.failure_code), retry_count=retries,
                             model_calls=result.model_calls, recovery_eligible=result.recovery_eligible)
                return result

    def _run(self, query: str, run_id: str, *, deadline: float | None = None) -> PipelineResult:
        question = query
        if not question.strip():
            with span("validation"):
                annotate(outcome="rejected", reason="empty_input")
                raise ValueError("Query must not be empty")
        # Capture a single view even when a programmatic caller passes a live retriever.
        pin = getattr(self.retriever, "pin", None)
        retriever = pin() if pin is not None else self.retriever
        snapshot = getattr(retriever, "snapshot", None)
        version = getattr(snapshot, "snapshot_id", None)
        mode = getattr(retriever, "mode", self.settings.retrieval_mode)
        reranker_enabled = getattr(retriever, "reranker", None) is not None
        if tracing_active():
            embedder = getattr(getattr(retriever, "vector", retriever), "embedder", None)
            identity = {}
            if isinstance(embedder, HashingEmbedder):
                identity["embedding_model"] = "hashing-512"
            elif isinstance(embedder, SentenceTransformerEmbedder):
                identity.update(embedding_model=embedder.model_name, embedding_revision=embedder.revision)
            if reranker_enabled:
                identity.update(reranker_model=self.settings.reranker_model,
                                reranker_revision=self.settings.reranker_model_revision,
                                rerank_candidate_k=self.settings.rerank_candidate_k,
                                rerank_batch_size=self.settings.rerank_batch_size)
            annotate(**identity, snapshot_id=version, retrieval_mode=mode,
                     generation_backend=self.settings.llm_provider, reranker_enabled=reranker_enabled)
        with span("validation"):
            rejected = not valid_text(query, self.settings.max_query_chars) or unsafe_text(question)
            if rejected:
                annotate(outcome="rejected", reason="unsafe_input")
        if rejected:
            with span("final"):
                annotate(outcome="rejected", reason="unsafe_input", citation_count=0, model_calls=0)
                return PipelineResult(
                    "", FALLBACK_ANSWER, False, True, 0, status="fallback", run_id=run_id,
                    fallback_reason="unsafe_input", snapshot_version=version,
                    error=_SERVICE_ERRORS["unsafe_input"], retrieval_mode=mode,
                    reranker_enabled=reranker_enabled,
                    agency=(AgentRun(self.settings.rag_workflow, "invalid", "input_rejected")
                            if self.agentic_workflow else None),
                )
        initial: RAGState = {
            "run_id": run_id, "original_query": question, "budget": RequestBudget(self.settings, deadline=deadline),
            "retriever": retriever, "snapshot_version": version, "retrieval_mode": mode,
            "reranker_enabled": reranker_enabled,
            "history": (), "cycles": 0,
            "action": RetrievalAction(question, min(self.settings.top_k, self.settings.max_top_k), "initial"),
            "trace": [], "attempt_trace": [], "recovery_eligible": False,
        }
        if self.agentic_workflow is None:
            state = self.graph.invoke(initial, config={"recursion_limit": max(20, 5 * self.settings.max_attempts)})
        else:
            initial.update(reason=None, failure_code=None, chunks=[], claims=[], validation_errors=())
            state = self.agentic_workflow.run(initial)
        if tracing_active():
            annotate(**state["budget"].telemetry_fields())
        with span("final"):
            return self._finalize(state)

    @staticmethod
    def _finalize(state: RAGState) -> PipelineResult:
        reason = state["reason"]
        claims = state["claims"] if reason is None else []
        evidence = {entry.chunk.id: entry for entry in state["chunks"]}
        citations = []
        if claims:
            cited_ids = dict.fromkeys(chunk_id for claim in claims for chunk_id in claim.evidence_chunk_ids)
            for chunk_id in cited_ids:
                entry = evidence[chunk_id]
                citations.append(Citation(chunk_id, entry.chunk.source, entry.chunk.page, entry.chunk.text, entry.score))
        if not citations and reason is None:
            reason = "unsupported_claims"
        budget = state["budget"]
        failure_code = state["failure_code"]
        error = _SERVICE_ERRORS.get(reason)
        if failure_code in {"local_embedding_unavailable", "reranker_model_unavailable"}:
            error = "Local model unavailable. Verify the cache with python -m self_healing_rag.model_artifacts verify."
        elif failure_code and failure_code.startswith("reranker_"):
            error = "Local reranking failed."
        annotate(**_outcome(reason, failure_code), citation_count=len(citations), model_calls=budget.model_calls)
        return PipelineResult(
            query=state["original_query"], answer=render(claims) if citations else FALLBACK_ANSWER,
            grounded=bool(citations), fallback=not citations, attempts=len(state["history"]),
            citations=citations, claims=claims if citations else [], retrieved_chunks=state["chunks"],
            trace=state["trace"], error=error,
            sources=[Source(item.chunk_id, item.source, item.text) for item in citations],
            status="grounded" if citations else "fallback",
            critique_status=(
                "grounded" if citations else "critic_unavailable" if reason == "critic_error"
                else "fallback" if reason in {"model_abstained", "no_evidence"} else "ungrounded"
            ),
            run_id=state["run_id"], attempt_trace=state["attempt_trace"], fallback_reason=reason,
            snapshot_version=state["snapshot_version"], model_calls=budget.model_calls, token_usage=budget.usage,
            failure_code=state["failure_code"], validation_errors=state["validation_errors"],
            recovery_eligible=state["recovery_eligible"],
            retrieval_mode=state["retrieval_mode"],
            reranker_enabled=state["reranker_enabled"],
            agency=state.get("agency"),
        )


def _budget_code(error: BudgetExceeded) -> str:
    code = str(error)
    return code if code in {"deadline", "model_calls", "tokens", "worker_capacity"} else "budget"


def _outcome(reason, failure) -> dict:
    if reason == "unsafe_input":
        return {"outcome": "rejected", "reason": reason}
    if reason in _SERVICE_ERRORS:
        return {"outcome": "error", "reason": reason, "error_category": failure if failure in ERRORS else reason}
    return {"outcome": "fallback", "reason": reason} if reason else {"outcome": "ok"}
