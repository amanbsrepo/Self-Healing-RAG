"""LangGraph supervisor for the direct and multi-requirement retrieval paths."""
from __future__ import annotations

from dataclasses import asdict, replace
from time import perf_counter
from typing import TYPE_CHECKING, TypedDict

from langgraph.graph import END, START, StateGraph

from ..guardrails import sentences, unsafe_text
from ..model_artifacts import ModelCacheError
from ..models import AgentRun
from ..pipeline import RAGPipeline, RAGState
from ..request_budget import BudgetExceeded, ProviderError
from ..retrieval.reranker import RerankError
from ..retry_policy import RetrievalAction
from ..telemetry import annotate, span
from .evidence import EvidenceBundle, TaskEvidence, aggregate, assess, coverage, relevant, topical
from .planning import DecisionError, Plan, Route, create_plan, parse_plan, parse_route, requirements, route_query
from .tools import SearchCall, SearchResult, ToolRegistry, parse_call

if TYPE_CHECKING:
    from .planning import StructuredDecisions


class AgentState(TypedDict, total=False):
    request: RAGState
    route: Route
    plan: Plan
    registry: ToolRegistry
    raw: dict[str, SearchResult]
    evidence: dict[str, TaskEvidence]
    bundle: EvidenceBundle
    pending: tuple[str, ...]
    covered: int
    terminal: bool
    recover: bool


_CLARIFY = "Please specify which option, direction, or entity you mean."
_STAGES = {
    "supervisor": "agent_routing", "direct": "agent_handoff", "plan": "agent_planning",
    "retrieve": "agent_specialists", "synthesize": "agent_synthesis", "verify": "agent_verification",
    "decide": "agent_recovery",
}


class AgenticWorkflow:
    def __init__(self, pipeline: RAGPipeline, decisions: StructuredDecisions | None):
        self.pipeline = pipeline
        self.settings = pipeline.settings
        self.decisions = decisions
        graph = StateGraph(AgentState)
        for name, method in (
            ("supervisor", self._route), ("direct", self._direct), ("plan", self._plan),
            ("retrieve", self._retrieve), ("synthesize", self._synthesize), ("verify", self._verify),
            ("decide", self._decide),
        ):
            graph.add_node(name, self._guard(_STAGES[name], method))
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges("supervisor", self._route_edge, {"direct": "direct", "plan": "plan", "end": END})
        graph.add_edge("direct", END)
        graph.add_conditional_edges("plan", lambda state: "end" if state.get("terminal") else "retrieve",
                                    {"end": END, "retrieve": "retrieve"})
        graph.add_conditional_edges("retrieve", self._retrieval_edge,
                                    {"synthesize": "synthesize", "decide": "decide", "end": END})
        graph.add_conditional_edges("synthesize", self._synthesis_edge,
                                    {"verify": "verify", "decide": "decide", "end": END})
        graph.add_conditional_edges("verify", lambda state: "end" if state.get("terminal") else "decide",
                                    {"decide": "decide", "end": END})
        graph.add_conditional_edges("decide", lambda state: "retrieve" if state.get("recover") else "end",
                                    {"retrieve": "retrieve", "end": END})
        self.graph = graph.compile()

    def _guard(self, stage, method):
        def observed(state: AgentState):
            request = state["request"]
            budget = request["budget"]
            with span(stage):
                try:
                    budget.reserve("graph_transitions")
                    changes = method(state)
                    updated = changes.get("request", request)
                    budget.remaining()
                    if updated.get("reason"):
                        annotate(reason=updated["reason"],
                                 outcome="error" if updated.get("failure_code") else "fallback")
                    annotate(**budget.telemetry_fields())
                    return changes
                except BudgetExceeded as exc:
                    reason, failure = "budget_exhausted", str(exc)
                except DecisionError as exc:
                    reason, failure = "invalid_output", str(exc)
                except RerankError as exc:
                    reason, failure = "retrieval_error", exc.code
                except ModelCacheError:
                    reason, failure = "retrieval_error", "local_embedding_unavailable"
                except ProviderError as exc:
                    reason, failure = "generation_error", exc.code
                except Exception:
                    reason, failure = "retrieval_error", "specialist_failed"
                annotate(outcome="error", reason=reason, error_category=failure, **budget.telemetry_fields())
                return {"request": {**request, "reason": reason, "failure_code": failure, "claims": []},
                        "terminal": True, "recover": False}
        return observed

    def _route_edge(self, state):
        if state.get("terminal"):
            return "end"
        if state["route"].category == "complex" and self.settings.rag_workflow == "agentic":
            return "plan"
        return "direct"

    @staticmethod
    def _retrieval_edge(state):
        if state.get("terminal"):
            return "end"
        return "decide" if state["request"]["reason"] else "synthesize"

    @staticmethod
    def _synthesis_edge(state):
        if state.get("terminal"):
            return "end"
        return "decide" if state["request"]["reason"] else "verify"

    def run(self, request: RAGState) -> RAGState:
        finished = self.graph.invoke({"request": request}, config={
            "recursion_limit": self.settings.agent_max_graph_transitions + 3,
        })
        result = finished["request"]
        route = finished.get("route")
        plan = finished.get("plan")
        budget = result["budget"]
        agency = AgentRun(
            self.settings.rag_workflow, route.category if route else "invalid",
            route.reason if route else "input_rejected", len(plan.tasks) if plan else 0,
            finished.get("covered", 0), budget.tool_calls, budget.retrieval_rounds, budget.graph_transitions,
            _CLARIFY if result["reason"] == "ambiguous_question" else None,
        )
        annotate(workflow=agency.workflow, route_category=agency.category, routing_reason=agency.routing_reason,
                 task_count=agency.task_count, covered_tasks=agency.covered_tasks, **budget.telemetry_fields())
        return {**result, "agency": agency}

    def _route(self, state: AgentState) -> dict:
        request = state["request"]
        registry = ToolRegistry(request["retriever"], request["budget"])
        question = request["original_query"]
        route = route_query(question, request["retrieval_mode"], registry.modes, self.settings.max_query_chars)
        if self.decisions is not None and route.category != "invalid":
            try:
                raw = request["budget"].model(self.decisions, "route_query", question, registry.modes)
                route = parse_route(raw, question, registry.modes, self.settings.max_response_chars)
            except DecisionError:
                route = replace(route, reason="invalid_route")
        annotate(route_category=route.category, routing_reason=route.reason, retrieval_mode=route.mode)
        return {"route": route, "registry": registry,
                "request": {**request, "retrieval_mode": route.mode,
                            "retriever": replace(registry.pinned, mode=route.mode)}}

    def _direct(self, state: AgentState) -> dict:
        request = state["request"]
        result = self.pipeline.graph.invoke({**request, "agency_enabled": True,
                                             "validate_hits": state["registry"].validate_hits}, config={
            "recursion_limit": max(20, 5 * self.settings.max_attempts),
        })
        question = request["original_query"]
        parts = requirements(question)
        reason = result["reason"]
        chunks = [item.chunk for item in result["chunks"]]
        registry = state["registry"]
        last = result["attempt_trace"][-1]["retrieved_chunks"] if result["attempt_trace"] else []
        nearby = [registry.chunks[item["chunk_id"]] for item in last if item["chunk_id"] in registry.chunks]
        if reason == "ambiguous_question" and sum(
            relevant(question, line) for chunk in chunks for line in sentences(chunk.text)
        ) < 2:
            reason = "insufficient_evidence"
        if reason in {"no_evidence", "model_abstained", "insufficient_evidence", None}:
            if state["route"].reason == "missing_referent":
                reason = "ambiguous_question"
            elif any(unsafe_text(chunk.text) and relevant(question, chunk.text) for chunk in nearby) and not any(
                relevant(question, chunk.text) for chunk in chunks
            ):
                reason = "unsafe_evidence"
            elif not topical(question, chunks or nearby):
                reason = "out_of_scope"
            elif reason is None:
                result["claims"] = [claim for claim in result["claims"]
                                    if any(relevant(part, claim.text) for part in parts)]
                if not result["claims"]:
                    reason = "insufficient_evidence"
        if reason is not None:
            result.update(reason=reason, claims=[])
        annotate(handoff="direct", verified_claims=len(result["claims"]))
        return {"request": result}

    def _plan(self, state: AgentState) -> dict:
        request = state["request"]
        budget = request["budget"]
        budget.reserve("planning_depth")
        parts = requirements(request["original_query"])
        if len(parts) > self.settings.agent_max_subquestions:
            raise BudgetExceeded("subquestions")
        if self.decisions is None:
            plan = create_plan(request["original_query"], state["route"].mode,
                               self.settings.agent_max_subquestions, self.settings.max_query_chars)
        else:
            raw = budget.model(self.decisions, "plan_query", request["original_query"], parts, state["registry"].modes)
            plan = parse_plan(raw, request["original_query"], state["registry"].modes,
                              self.settings.agent_max_subquestions, self.settings.max_query_chars,
                              self.settings.max_response_chars)
        annotate(task_count=len(plan.tasks), handoff="specialists")
        return {"plan": plan, "pending": tuple(task.id for task in plan.tasks), "raw": {}, "evidence": {}}

    def _retrieve(self, state: AgentState) -> dict:
        started = perf_counter()
        request = state["request"]
        budget = request["budget"]
        registry = state["registry"]
        plan = state["plan"]
        pending = set(state["pending"])
        if not pending or not pending <= {task.id for task in plan.tasks}:
            raise DecisionError("invalid_handoff")
        budget.reserve("retrieval_rounds")
        depth = min(self.settings.max_top_k, self.settings.top_k * (2 ** (budget.retrieval_rounds - 1)))
        evidence = dict(state["evidence"])
        raw = dict(state["raw"])
        for task in plan.tasks:
            if task.id not in pending or any(dep not in evidence or not evidence[dep].hits for dep in task.depends_on):
                continue
            tools = registry.available(task)
            if not tools:
                raise DecisionError("invalid_handoff")
            if self.decisions is None:
                call = SearchCall(tools[0], task.question, depth)
            else:
                raw_call = budget.model(self.decisions, "select_tool", task.question, tools, depth)
                call = parse_call(raw_call, self.settings.max_response_chars)
            received = registry.execute(task, call, depth)
            if received.task_id != task.id or received.snapshot_id != request["snapshot_version"]:
                raise DecisionError("invalid_handoff")
            raw[task.id] = received
            evidence[task.id] = assess(task, received.hits, self.settings.max_context_chars)
        rows = tuple(evidence.get(task.id, TaskEvidence(task, (), "insufficient_evidence")) for task in plan.tasks)
        bundle = aggregate(rows, self.settings.max_context_chars, self.settings.max_top_k)
        missing = tuple(task.id for task, chunks in bundle.contexts if not chunks)
        reason = next((row.reason for row in rows if row.reason in {
            "ambiguous_question", "conflicting_evidence", "unsafe_evidence",
        }), None)
        if reason is None and missing:
            reason = "insufficient_evidence"
        unique = {hit.id: hit for received in raw.values() for hit in received.hits}
        action = RetrievalAction(request["original_query"], depth, "agent_task_search")
        history = (*request["history"], action)
        attempt = {
            "attempt": len(history), "strategy": action.strategy, "top_k": depth,
            "query_changed": False, "retrieval_mode": request["retrieval_mode"],
            "retrieved_chunks": [{"chunk_id": hit.id, **asdict(hit.provenance)} for hit in unique.values()],
            "eligible_count": len(bundle.hits), "snapshot_version": request["snapshot_version"],
            "task_evidence": {task.id: [chunk.id for chunk in chunks] for task, chunks in bundle.contexts},
        }
        annotate(task_count=len(rows), covered_tasks=bundle.covered, retrieved_count=len(unique),
                 eligible_count=len(bundle.hits))
        trace = self.pipeline._trace(request, "retrieve", started, strategy=action.strategy, reason=reason)
        return {
            "raw": raw, "evidence": evidence, "bundle": bundle, "pending": missing, "covered": bundle.covered,
            "request": {**request, "history": history, "chunks": list(bundle.hits), "draft": None, "claims": [],
                        "reason": reason, "failure_code": None, "validation_errors": (),
                        "trace": trace, "attempt_trace": [*request["attempt_trace"], attempt]},
        }

    def _synthesize(self, state: AgentState) -> dict:
        request = {**state["request"], "task_contexts": state["bundle"].contexts}
        result = self.pipeline._generate(request)
        return {"request": {**request, **result}}

    def _verify(self, state: AgentState) -> dict:
        request = state["request"]
        result = self.pipeline._critique(request)
        claims = result["claims"]
        covered, relevant_claims = coverage(state["bundle"], claims)
        missing = tuple(task.id for task in state["plan"].tasks if task.id not in covered)
        if result["reason"] is None and (missing or not relevant_claims):
            result.update(reason="incomplete_answer", claims=[])
        annotate(task_count=len(state["plan"].tasks), covered_tasks=len(covered), verified_claims=len(result["claims"]))
        retry_tasks = missing if result["reason"] == "incomplete_answer" else ()
        return {"request": {**request, **result}, "pending": retry_tasks, "covered": len(covered)}

    def _decide(self, state: AgentState) -> dict:
        started = perf_counter()
        request = state["request"]
        budget = request["budget"]
        reason = request["reason"]
        eligible = bool(state["pending"] and reason in {"insufficient_evidence", "incomplete_answer"}
                        and self.settings.top_k < self.settings.max_top_k)
        recover = eligible and budget.retrieval_rounds < self.settings.agent_max_retrieval_rounds
        # A wider search cannot add evidence after the effective retrieval depth stops growing.
        if request["history"][-1].depth >= self.settings.max_top_k:
            recover = False
        if recover and budget.tool_calls >= self.settings.agent_max_tool_calls:
            raise BudgetExceeded("tool_calls")
        decision = "retrieve" if recover else "end"
        trace = self.pipeline._trace(request, "decide" if recover else "fallback" if reason else "final",
                                     started, reason=reason, decision=decision)
        attempt = {**request["attempt_trace"][-1], "grounding_verdict": reason or "grounded",
                   "decision": decision, "model_calls": budget.model_calls}
        annotate(decision=decision, recovery_eligible=eligible)
        return {"recover": recover, "request": {**request, "trace": trace,
                "recovery_eligible": request["recovery_eligible"] or eligible,
                "attempt_trace": [*request["attempt_trace"][:-1], attempt]}}
