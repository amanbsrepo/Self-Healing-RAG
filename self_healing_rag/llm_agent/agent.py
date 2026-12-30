"""LangGraph workflow: plan -> research (tool calls) -> answer -> verify -> retry or finish."""
from __future__ import annotations

import json
import operator
import re
import time
from dataclasses import dataclass, field, replace
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from ..guardrails import sentences, unsafe_text, valid_text
from ..models import FALLBACK_ANSWER, Chunk
from ..retrieval.hybrid import StrategyRetriever
from . import prompts
from .client import Budget, ChatClient, LLMError

MODES = ("hybrid", "bm25", "vector")
MAX_ROUNDS = 3
SEARCH_RESULTS = 5  # Fixed in code. Small models often asked for one result and missed the answer.
MAX_QUESTION_CHARS = 1000
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Search the indexed documents and return the most relevant passages.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for"},
                "mode": {"type": "string", "enum": list(MODES)},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class Evidence:
    chunk_id: str
    source: str
    quote: str


@dataclass(frozen=True)
class CitedClaim:
    text: str
    evidence: tuple[Evidence, ...]


@dataclass
class AgentAnswer:
    question: str
    status: str  # answered, partial, abstained, rejected, or error
    answer: str
    claims: list[CitedClaim] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    unanswered: list[str] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)
    retrieved_sources: list[str] = field(default_factory=list)
    attempts: int = 0
    tool_calls: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    latency_ms: float = 0.0
    error: str | None = None


class State(TypedDict, total=False):
    question: str
    budget: Budget
    plan: list[str]
    chunks: dict[str, Chunk]
    draft: list[CitedClaim]
    verified: list[CitedClaim]
    unanswered: list[int]
    feedback: str
    attempts: int
    tool_calls: int
    steps: Annotated[list[dict], operator.add]


def normalize(text: str) -> str:
    """Ignore whitespace and typographic quote differences when matching quotes."""
    text = text.translate(str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))
    return " ".join(text.split()).casefold()


def quote_matches(quote: str, text: str) -> bool:
    """Accept only verbatim text. A quote shortened with an ellipsis must match part by part, in order."""
    passage, position = normalize(text), 0
    parts = [part.strip(" \"'") for part in re.split(r"\.{3,}|\u2026", normalize(quote))]
    parts = [part for part in parts if part]
    if not parts or any(len(part.split()) < 2 for part in parts):
        return False
    for part in parts:
        found = passage.find(part, position)
        if found < 0:
            return False
        position = found + len(part)
    return True


def is_verbatim(claim: str, text: str) -> bool:
    """A claim that repeats one whole passage sentence needs no model judgement."""
    return normalize(claim).rstrip(".") in {normalize(line).rstrip(".") for line in sentences(text)}


class RAGAgent:
    def __init__(self, client: ChatClient, retriever: StrategyRetriever):
        self.client = client
        self.settings = client.settings
        self.retriever = retriever
        graph = StateGraph(State)
        graph.add_node("plan", self._plan)
        graph.add_node("research", self._research)
        graph.add_node("answer", self._answer)
        graph.add_node("verify", self._verify)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "research")
        graph.add_edge("research", "answer")
        graph.add_edge("answer", "verify")
        graph.add_conditional_edges("verify", self._next, {"research": "research", "end": END})
        self.graph = graph.compile()

    def run(self, question: str, *, deadline: float | None = None) -> AgentAnswer:
        started = time.perf_counter()
        question = question.strip()
        if not valid_text(question, MAX_QUESTION_CHARS) or unsafe_text(question):
            return AgentAnswer(question, "rejected", "This question was rejected by input validation.")
        budget = self.client.new_budget(deadline)
        state: State = {"question": question, "budget": budget, "chunks": {}, "verified": [],
                        "unanswered": [], "feedback": "", "attempts": 0, "tool_calls": 0, "steps": []}
        error = None
        try:
            # Streaming state values keeps completed work visible if a later step fails.
            for state in self.graph.stream(state, stream_mode="values"):
                pass
        except LLMError as exc:
            error = exc.code
        return self._finish(state, budget, error, started)

    def _plan(self, state: State) -> dict:
        def check(value):
            items = value["sub_questions"]
            if (not isinstance(items, list) or not 1 <= len(items) <= 4
                    or any(not isinstance(item, str) or not item.strip() for item in items)):
                raise ValueError("sub_questions must hold 1 to 4 non-empty strings")
            return [item.strip()[:500] for item in items]

        note = ""
        try:
            plan = self.client.chat_json(_messages(prompts.PLAN, {"question": state["question"]}),
                                         state["budget"], check)
        except LLMError as exc:
            if exc.code != "invalid_model_output":
                raise
            plan, note = [state["question"]], "Planner output was invalid. Used the original question."
        return {"plan": plan, "steps": [{"step": "plan", "sub_questions": plan, "note": note}]}

    def _research(self, state: State) -> dict:
        chunks = dict(state["chunks"])
        calls_made = state["tool_calls"]
        steps = []
        if state["attempts"] == 0:
            # Always search the user's own words too, in case the plan drifted from the question.
            _, record = self._lookup(state["question"], "hybrid", chunks)
            steps.append({"step": "first_search", **record})
        seen: set[tuple[str, str]] = set()
        messages = _messages(prompts.RESEARCH, {
            "question": state["question"], "sub_questions": state["plan"],
            "already_found": _passages(chunks),
            "feedback_from_last_attempt": state["feedback"],
        })
        for number in range(MAX_ROUNDS):
            reply = self.client.chat(messages, state["budget"], tools=[SEARCH_TOOL],
                                     tool_choice="required" if number == 0 else "auto")
            calls = reply.get("tool_calls") or []
            if not calls:
                break
            messages.append({"role": "assistant", "content": reply.get("content"), "tool_calls": calls})
            fresh = False
            for call in calls:
                if calls_made >= self.settings.max_tool_calls:
                    output, record = {"error": "Search budget reached. Reply DONE."}, None
                else:
                    calls_made += 1
                    output, record = self._search(call, chunks, seen)
                    fresh = fresh or not record.get("repeated")
                if record:
                    steps.append(record)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": json.dumps(output, ensure_ascii=False)})
            if calls_made >= self.settings.max_tool_calls or not fresh:
                break
        return {"chunks": chunks, "tool_calls": calls_made, "attempts": state["attempts"] + 1, "steps": steps}

    def _search(self, call: dict, chunks: dict[str, Chunk], seen: set[tuple[str, str]]) -> tuple[dict, dict]:
        """Run one tool call. Bad arguments go back to the model as an error it can correct."""
        record = {"step": "tool_call", "tool": "search_documents"}
        try:
            function = call["function"]
            if function["name"] != "search_documents":
                raise ValueError("unknown tool")
            args = json.loads(function["arguments"])
            query, mode = args["query"], args.get("mode", "hybrid")
            if not isinstance(query, str) or not valid_text(query, 500) or unsafe_text(query):
                raise ValueError("query must be a short plain search phrase")
            if mode not in MODES:
                raise ValueError(f"mode must be one of {', '.join(MODES)}")
        except (KeyError, TypeError, ValueError) as exc:
            return {"error": f"Invalid tool call: {exc}"}, {**record, "error": str(exc)}
        key = (normalize(query), mode)
        if key in seen:
            return ({"note": "You already ran this search. Use different words or reply DONE."},
                    {**record, "query": query, "mode": mode, "repeated": True})
        seen.add(key)
        output, details = self._lookup(query, mode, chunks)
        return output, {**record, **details}

    def _lookup(self, query: str, mode: str, chunks: dict[str, Chunk]) -> tuple[dict, dict]:
        """Search, drop unsafe passages, and add the rest to the shared evidence."""
        hits = replace(self.retriever, mode=mode).search(query, SEARCH_RESULTS)
        safe = [hit.chunk for hit in hits if not unsafe_text(hit.chunk.text)]
        # Short passage IDs are cheaper than index hashes and easier for a model to copy exactly.
        known = {chunk.id: label for label, chunk in chunks.items()}
        before = len(chunks)
        found = {}
        for chunk in safe:
            label = known.get(chunk.id) or f"P{len(chunks) + 1}"
            chunks[label] = found[label] = chunk
        return {"passages": _passages(found)}, {
            "query": query, "mode": mode, "results": len(safe), "new_results": len(chunks) - before,
            "blocked": len(hits) - len(safe)}

    def _answer(self, state: State) -> dict:
        chunks = state["chunks"]
        if not chunks:
            return {"draft": [], "steps": [{"step": "answer", "claims": 0, "note": "No passages found."}]}

        def check(value):
            if value.get("answerable") is False:
                return []
            claims = value["claims"]
            if not isinstance(claims, list) or not 1 <= len(claims) <= 10:
                raise ValueError("claims must hold 1 to 10 items")
            return [CitedClaim(_text(claim["text"]), tuple(
                Evidence(_text(item["chunk_id"]), "", _text(item["quote"])) for item in claim["evidence"]
            )) for claim in claims]

        draft = self.client.chat_json(_messages(prompts.ANSWER, {
            "question": state["question"], "sub_questions": state["plan"],
            "feedback_from_last_attempt": state["feedback"],
            "passages": _passages(chunks),
        }), state["budget"], check)
        return {"draft": draft, "steps": [{"step": "answer", "claims": len(draft)}]}

    def _verify(self, state: State) -> dict:
        """Check quotes in code first, then ask the model whether they support each claim."""
        plan, problems = state["plan"], []
        everything = list(range(1, len(plan) + 1))
        quoted = []
        for claim in state["draft"]:
            evidence = tuple(item for item in (self._locate(raw, state["chunks"]) for raw in claim.evidence) if item)
            if evidence:
                quoted.append(CitedClaim(claim.text, evidence))
            else:
                tried = " | ".join(item.quote for item in claim.evidence)[:300]
                problems.append(f"No exact quote was found in the passages for: {claim.text} (tried: {tried})")

        verified, unanswered = [], everything
        if quoted:
            def check(value):
                rows = {row["number"]: row for row in value["claims"]}
                if set(rows) != set(range(1, len(quoted) + 1)) or any(
                    type(row["supported"]) is not bool for row in rows.values()
                ):
                    raise ValueError("return exactly one supported true/false result per claim number")
                missing = value.get("unanswered", [])
                if not isinstance(missing, list) or any(item not in everything for item in missing):
                    raise ValueError("unanswered must list sub-question numbers")
                return rows, sorted(set(missing))

            rows, unanswered = self.client.chat_json(_messages(prompts.VERIFY, {
                "sub_questions": [{"number": n, "text": text} for n, text in enumerate(plan, 1)],
                "claims": [{"number": n, "claim": claim.text, "quotes": [item.quote for item in claim.evidence],
                            "passages": list(dict.fromkeys(
                                state["chunks"][item.chunk_id].text for item in claim.evidence))}
                           for n, claim in enumerate(quoted, 1)],
            }), state["budget"], check)
            for number, claim in enumerate(quoted, 1):
                repeated = any(is_verbatim(claim.text, state["chunks"][item.chunk_id].text)
                               for item in claim.evidence)
                if rows[number]["supported"] or repeated:
                    verified.append(claim)
                else:
                    problems.append(f"Unsupported claim: {claim.text} ({rows[number].get('reason', '')})")
            if not verified:
                unanswered = everything
        # A failed retry must not throw away claims that already passed verification.
        if len(unanswered) > len(state["unanswered"]) and state["verified"]:
            verified, unanswered = state["verified"], state["unanswered"]
        missing_text = [f"Still unanswered: {plan[number - 1]}" for number in unanswered]
        return {
            "verified": verified, "unanswered": unanswered,
            "feedback": "\n".join([*problems, *missing_text])[:3000],
            "steps": [{"step": "verify", "supported": len(verified), "rejected": len(problems),
                       "unanswered": [plan[number - 1] for number in unanswered], "problems": problems}],
        }

    @staticmethod
    def _locate(item: Evidence, chunks: dict[str, Chunk]) -> Evidence | None:
        """Find the passage that really holds the quote. Models sometimes copy the wrong passage ID."""
        for label in dict.fromkeys([item.chunk_id, *chunks]):
            if label in chunks and quote_matches(item.quote, chunks[label].text):
                return replace(item, chunk_id=label, source=chunks[label].source)
        return None

    def _next(self, state: State) -> str:
        done = not state["unanswered"]
        spent = (state["attempts"] >= self.settings.max_attempts
                 or state["tool_calls"] >= self.settings.max_tool_calls)
        return "end" if done or spent else "research"

    def _finish(self, state: State, budget: Budget, error: str | None, started: float) -> AgentAnswer:
        claims = state["verified"]
        plan = state.get("plan", [])
        unanswered = [plan[number - 1] for number in state["unanswered"]]
        if claims:
            status = "partial" if unanswered else "answered"
            answer = render(claims)
            if unanswered:
                answer += "\n\nNot found in the documents: " + " ".join(unanswered)
        elif error:
            status, answer = "error", "The language model could not complete this request."
        else:
            status, answer = "abstained", FALLBACK_ANSWER
        usage = budget.usage
        return AgentAnswer(
            question=state["question"], status=status, answer=answer, claims=claims, plan=plan,
            unanswered=unanswered, steps=state["steps"],
            retrieved_sources=sorted({chunk.source for chunk in state["chunks"].values()}),
            attempts=state["attempts"], tool_calls=state["tool_calls"], llm_calls=usage.calls,
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            cost_usd=round(usage.cost_usd, 6) if usage.cost_reported else None,
            latency_ms=round((time.perf_counter() - started) * 1000, 1), error=error,
        )


def sources(claims: list[CitedClaim]) -> list[str]:
    return list(dict.fromkeys(item.source for claim in claims for item in claim.evidence))


def render(claims: list[CitedClaim]) -> str:
    order = {name: number for number, name in enumerate(sources(claims), 1)}
    return " ".join(
        claim.text + " " + "".join(f"[{number}]" for number in
                                   sorted({order[item.source] for item in claim.evidence}))
        for claim in claims
    )


def _messages(system: str, payload: dict) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def _passages(chunks: dict[str, Chunk]) -> list[dict]:
    return [{"chunk_id": label, "source": chunk.source, "text": chunk.text} for label, chunk in chunks.items()]


def _text(value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("text, chunk_id, and quote must be non-empty strings")
    return re.sub(r"\s+", " ", value).strip()[:1500]
