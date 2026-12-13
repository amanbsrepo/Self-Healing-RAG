"""Read-only search capabilities tied to one pinned StrategyRetriever."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from ..grounding import ValidationError, json_object
from ..guardrails import unsafe_text, valid_text
from ..models import RetrievedChunk
from ..request_budget import BudgetExceeded, RequestBudget
from ..retrieval.hybrid import StrategyRetriever
from ..telemetry import annotate, span
from .planning import DecisionError, Task


TOOLS = {"vector_search": "vector", "bm25_search": "bm25", "hybrid_search": "hybrid"}


@dataclass(frozen=True)
class SearchCall:
    name: str
    query: str
    top_k: int


@dataclass(frozen=True)
class SearchResult:
    task_id: str
    snapshot_id: str
    hits: tuple[RetrievedChunk, ...]


def parse_call(raw: str, limit: int) -> SearchCall:
    try:
        value = json_object(raw, limit)
        args = value.get("arguments")
        if (set(value) != {"name", "arguments"} or type(value["name"]) is not str
                or not isinstance(args, dict) or set(args) != {"query", "top_k"}
                or type(args["query"]) is not str or type(args["top_k"]) is not int):
            raise DecisionError("invalid_tool_call")
    except ValidationError:
        raise DecisionError("invalid_tool_call") from None
    return SearchCall(value["name"], args["query"], args["top_k"])


class ToolRegistry:
    def __init__(self, pinned: StrategyRetriever, budget: RequestBudget):
        if not isinstance(pinned, StrategyRetriever):
            raise DecisionError("snapshot_required")
        self.pinned = pinned
        self.snapshot = pinned.snapshot
        self.chunks = {chunk.id: chunk for chunk in self.snapshot.chunks}
        self.budget = budget
        self.modes = (pinned.mode,)
        if budget.settings.agent_adaptive_retrieval and pinned.lexical is not None:
            self.modes = tuple(TOOLS.values())

    def available(self, task: Task) -> tuple[str, ...]:
        return tuple(name for name, mode in TOOLS.items() if mode == task.mode and mode in self.modes)

    def execute(self, task: Task, call: SearchCall, depth: int) -> SearchResult:
        with span("agent_tool", tool_name=call.name):
            try:
                return self._execute(task, call, depth)
            except DecisionError as exc:
                annotate(outcome="error", error_category=str(exc))
                raise
            except BudgetExceeded:
                annotate(outcome="error", error_category="budget_exhausted")
                raise

    def _execute(self, task: Task, call: SearchCall, depth: int) -> SearchResult:
        if type(call.name) is not str or call.name not in TOOLS:
            raise DecisionError("unknown_tool")
        if (call.name not in self.available(task) or call.query != task.question
                or type(call.top_k) is not int or not 1 <= call.top_k <= depth
                or call.top_k > self.budget.settings.max_top_k
                or not valid_text(call.query, self.budget.settings.max_query_chars) or unsafe_text(call.query)):
            raise DecisionError("unauthorized_tool_arguments")
        self.budget.reserve("tool_calls")
        view = replace(self.pinned, mode=TOOLS[call.name])
        returned = self.budget.retrieve(lambda: view.profile(call.query, call.top_k)).hits
        self.validate_hits(returned, call.top_k)
        annotate(retrieved_count=len(returned), tool_calls=self.budget.tool_calls)
        return SearchResult(task.id, self.snapshot.snapshot_id, tuple(returned))

    def validate_hits(self, returned: list[RetrievedChunk], depth: int) -> None:
        if not isinstance(returned, list) or len(returned) > depth:
            raise DecisionError("invalid_tool_result")
        seen = set()
        for hit in returned:
            if (not isinstance(hit, RetrievedChunk) or hit.chunk != self.chunks.get(hit.id)
                    or hit.provenance is None or hit.provenance.snapshot_id != self.snapshot.snapshot_id
                    or not math.isfinite(hit.score) or hit.id in seen):
                raise DecisionError("invalid_tool_result")
            seen.add(hit.id)
