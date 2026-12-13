"""Route and decompose explicit independent requirements within the original question."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Protocol

from ..grounding import ValidationError, json_object
from ..guardrails import unsafe_text, valid_text
from ..retry_policy import signature


Category = Literal["simple", "exact", "semantic", "complex", "ambiguous", "potential_conflict", "invalid"]
CATEGORIES = frozenset({"simple", "exact", "semantic", "complex", "ambiguous", "potential_conflict", "invalid"})
_MODES = frozenset({"vector", "bm25", "hybrid"})
_ID = re.compile(r"(?<!\w)(?:[A-Z]{2,12}[-_][0-9][A-Z0-9_-]*|\d+(?:\.\d+){1,3})(?!\w)", re.I)
_LITERAL = re.compile(r'\b(?:exact term|verbatim|literal wording)\b|["“][^"”]{1,80}["”]', re.I)
_WH = r"(?:what|which|where|when|how|who|why|is|are|does|do)\b"
_SPLIT = re.compile(r"\s*(?:[;?]\s*|\band\s+)(?=" + _WH + ")", re.I)
_NO_SUBJECT = re.compile(r"^(?:which one|what about it|what is it|what does it do)\??$", re.I)
_CONFLICT = re.compile(r"\b(?:conflicting|contradictory|disagree|voltage|temperature limit)\b", re.I)
_SEMANTIC = re.compile(r"\b(?:rephrase|paraphrase|in other words|explain|meaning of)\b", re.I)
_SHARED_FIELD = re.compile(
    r"^what (?:is|are) (?:the )?(?P<field>codes?|identifiers?|closing times?|colors?|weights?|locations?|"
    r"temperatures?|voltage|capacities|capacity|prices?) (?:of|for) (?P<entities>[^?;]+)\??$", re.I,
)
_SHARED_VERB = re.compile(
    r"^when (?:does|do) (?P<entities>[^?;]+) (?P<verb>open|close|depart|arrive|expire|run|start)\??$", re.I,
)
_ENTITY = re.compile(r"^(?:(?:the|a|an) )?[A-Z][\w-]+(?: +[\w-]+)+$")


class DecisionError(ValidationError):
    pass


class StructuredDecisions(Protocol):
    """An injected backend with methods invoked through RequestBudget.model."""
    def route_query(self, question: str, allowed_modes: tuple[str, ...]) -> str: ...
    def plan_query(self, question: str, requirements: tuple[str, ...], allowed_modes: tuple[str, ...]) -> str: ...
    def select_tool(self, question: str, allowed_tools: tuple[str, ...], depth: int) -> str: ...


@dataclass(frozen=True)
class Route:
    category: Category
    mode: str
    reason: str


@dataclass(frozen=True)
class Task:
    id: str
    question: str
    requirement: str
    mode: str
    depends_on: tuple[str, ...] = ()
    completion: str = "supported_fact"


@dataclass(frozen=True)
class Plan:
    original_question: str
    tasks: tuple[Task, ...]


def requirements(question: str) -> tuple[str, ...]:
    explicit = tuple(piece.strip() for piece in _SPLIT.split(question) if piece.strip())
    if len(explicit) != 1:
        return explicit
    field = _SHARED_FIELD.fullmatch(question.strip())
    verb = _SHARED_VERB.fullmatch(question.strip())
    pattern = field or verb
    if pattern is None:
        return explicit
    entities = re.split(r"\s+and\s+", pattern["entities"], flags=re.I)
    if len(entities) != 2 or any(not _ENTITY.fullmatch(entity.strip()) for entity in entities):
        return explicit
    if field is not None:
        value = field["field"].casefold()
        singular = "capacity" if value == "capacities" else value.removesuffix("s")
        return tuple(f"What is the {singular} of {entity.strip()}?" for entity in entities)
    return tuple(f"When does {entity.strip()} {verb['verb'].casefold()}?" for entity in entities)


def identifier_terms(question: str) -> frozenset[str]:
    return frozenset(match.casefold() for match in _ID.findall(question))


def route_query(question: str, base_mode: str, allowed_modes: tuple[str, ...], limit: int) -> Route:
    if not valid_text(question, limit) or unsafe_text(question):
        return Route("invalid", base_mode, "input_rejected")
    if len(requirements(question)) > 1:
        return Route("complex", base_mode, "independent_requirements")
    if _NO_SUBJECT.fullmatch(question.strip()):
        return Route("ambiguous", base_mode, "missing_referent")
    if identifier_terms(question) or _LITERAL.search(question):
        return Route("exact", "bm25" if "bm25" in allowed_modes else base_mode, "literal_match")
    if _CONFLICT.search(question):
        return Route("potential_conflict", base_mode, "single_value_or_conflict_cue")
    if _SEMANTIC.search(question):
        return Route("semantic", "hybrid" if "hybrid" in allowed_modes else base_mode, "semantic_cue")
    return Route("simple", base_mode, "single_requirement")


def parse_route(raw: str, question: str, allowed: tuple[str, ...], limit: int) -> Route:
    try:
        value = json_object(raw, limit)
        category, mode = value.get("category"), value.get("mode")
        if (set(value) != {"category", "mode"} or type(category) is not str or category not in CATEGORIES
                or category == "invalid" or type(mode) is not str or mode not in allowed
                or (category == "complex") != (len(requirements(question)) > 1)):
            raise DecisionError("invalid_route")
    except ValidationError:
        raise DecisionError("invalid_route") from None
    return Route(category, mode, "structured_decision")


def create_plan(question: str, mode: str, maximum: int, text_limit: int) -> Plan:
    tasks = tuple(Task(f"t{number}", subquery, subquery, mode)
                  for number, subquery in enumerate(requirements(question), 1))
    return validate_plan(Plan(question, tasks), question, (mode,), maximum, text_limit)


def validate_plan(plan: Plan, original: str, allowed: tuple[str, ...], maximum: int, text_limit: int) -> Plan:
    parts = requirements(original)
    if (plan.original_question != original or not 2 <= len(plan.tasks) <= maximum
            or len(plan.tasks) != len(parts)):
        raise DecisionError("invalid_plan")
    seen = set()
    signatures = set()
    for task, source in zip(plan.tasks, parts, strict=True):
        key = signature(task.question)
        if (not isinstance(task.id, str) or not re.fullmatch(r"t[1-8]", task.id)
                or task.id in seen or not key or key in signatures
                or not valid_text(task.question, text_limit) or unsafe_text(task.question)
                or " ".join(task.question.casefold().rstrip("?").split())
                != " ".join(source.casefold().rstrip("?").split())
                or task.requirement != source or task.mode not in allowed or task.mode not in _MODES
                or task.completion != "supported_fact"
                or any(dep not in seen for dep in task.depends_on)
                or len(set(task.depends_on)) != len(task.depends_on)):
            raise DecisionError("invalid_plan")
        seen.add(task.id)
        signatures.add(key)
    return plan


def parse_plan(raw: str, original: str, allowed: tuple[str, ...], maximum: int, text_limit: int,
               output_limit: int) -> Plan:
    try:
        value = json_object(raw, output_limit)
        rows = value.get("tasks")
        if set(value) != {"tasks"} or not isinstance(rows, list) or len(rows) > maximum:
            raise DecisionError("invalid_plan")
        tasks = []
        for row in rows:
            if (not isinstance(row, dict)
                    or set(row) != {"id", "question", "requirement", "mode", "depends_on", "completion"}
                    or any(type(row[key]) is not str for key in set(row) - {"depends_on"})
                    or not isinstance(row["depends_on"], list)
                    or any(type(dep) is not str for dep in row["depends_on"])):
                raise DecisionError("invalid_plan")
            tasks.append(Task(**dict(row, depends_on=tuple(row["depends_on"]))))
        return validate_plan(Plan(original, tuple(tasks)), original, allowed, maximum, text_limit)
    except ValidationError:
        raise DecisionError("invalid_plan") from None
