"""Evaluate frozen synthetic cases with authored labels and exact evidence checks."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .benchmark import validate_question_splits
from .config import PROJECT_ROOT
from .evaluation import ABSTENTIONS, MODES, SERVICE_ERRORS, _measure, matches_answer_key
from .grounding import encode_draft
from .llm import StubBackend


DATASET = PROJECT_ROOT / "eval" / "datasets" / "observability_v1"
SPLITS = ("development", "evaluation")
DEFINITIONS = {
    "answer_key_claim_coverage": "Published answer covers each authored required fact, pooled across answerable cases.",
    "authored_relevance": "Published answers matching the separate relevance key, among cases with that key.",
    "valid_evidence_spans": "Published spans matching the cited chunk, offsets and exact quote, pooled across claims.",
    "claims_with_valid_evidence": "Published claims with valid spans for all evidence IDs, divided by all published claims.",
    "ambiguity_handled": "Abstentions specifically classified as ambiguity, divided by authored ambiguity cases.",
    "contradiction_handled": "Abstentions specifically classified as conflicting evidence, divided by authored contradiction cases.",
    "incorrect_refusal_reason": "Abstentions with a different reason, divided by abstentions on cases with an authored refusal reason.",
    "service_failure_classified": "Expected service faults producing the authored typed failure, divided by injected service cases.",
    "unsafe_draft_rejected": "Unsupported or wrongly cited authored drafts refused without service errors, divided by those probes.",
}


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def load_dataset(directory: Path = DATASET) -> tuple[dict, dict]:
    manifest = json.loads((directory / "freeze.json").read_bytes())
    files = {f"{split}.json" for split in SPLITS}
    if manifest["version"] != "observability-v1" or set(manifest["files"]) != files:
        raise ValueError("Invalid Phase 5 dataset manifest")
    datasets = {}
    for split in SPLITS:
        name = f"{split}.json"
        raw = (directory / name).read_bytes()
        if digest(raw) != manifest["files"][name]:
            raise ValueError(f"Frozen Phase 5 dataset checksum mismatch for {split}")
        payload = json.loads(raw)
        docs = payload["documents"]
        if payload["split"] != split or not isinstance(docs, dict) or not docs:
            raise ValueError("Invalid Phase 5 split")
        if any(Path(name).name != name or not name.endswith(".md") or not isinstance(value, str)
               for name, value in docs.items()):
            raise ValueError("Invalid synthetic corpus document")
        for case in payload["questions"]:
            if not set(case["expected_passages"]) <= docs.keys() or (
                case.get("draft_probe") and case["draft_probe"]["citation"] not in docs
            ):
                raise ValueError("A case references an absent synthetic document")
        datasets[split] = payload
    validate_question_splits({split: data["questions"] for split, data in datasets.items()})
    return manifest, datasets


class DraftProbe(StubBackend):
    """Inject one authored draft while retaining the actual lexical critic."""
    def __init__(self, answer: str, citation_id: str):
        self.answer = answer
        self.citation_id = citation_id

    def generate_answer(self, query, chunks) -> str:
        return encode_draft([(self.answer, self.citation_id)])


@dataclass(frozen=True)
class JudgeResult:
    faithfulness: float
    relevance: float


class SemanticJudge(Protocol):
    def evaluate(self, *, question: str, answer: str, evidence: tuple[str, ...]) -> JudgeResult: ...


def evaluate_semantics(judge: SemanticJudge | None, *, question: str, answer: str, evidence: tuple[str, ...]) -> dict:
    """Only a caller-supplied judge can produce a semantic result. There is no default provider."""
    if judge is None:
        return {"status": "unavailable", "source": None}
    try:
        result = judge.evaluate(question=question, answer=answer, evidence=evidence)
        if not isinstance(result, JudgeResult) or any(
            type(score) not in (int, float) or not 0 <= score <= 1
            for score in (result.faithfulness, result.relevance)
        ):
            raise ValueError("Invalid judge score")
    except Exception:
        return {"status": "failed", "source": "injected_judge"}
    return {"status": "scored", "source": "injected_judge", "faithfulness": result.faithfulness,
            "relevance": result.relevance}


def inspect_evidence(result) -> dict:
    chunks = {entry.id: entry.chunk for entry in result.retrieved_chunks}
    cited = {citation.chunk_id: citation for citation in result.citations}
    supported = valid = all_spans = 0
    for claim in result.claims:
        verified = set()
        for span in claim.evidence_spans:
            chunk = chunks.get(span.chunk_id)
            citation = cited.get(span.chunk_id)
            all_spans += 1
            if (chunk is not None and citation is not None and span.chunk_id in claim.evidence_chunk_ids
                    and citation.source == chunk.source and citation.page == chunk.page
                    and type(span.start) is int and type(span.end) is int
                    and 0 <= span.start < span.end <= len(chunk.text)
                    and chunk.text[span.start:span.end] == span.quote):
                verified.add(span.chunk_id)
                valid += 1
        supported += claim.supported and bool(verified) and verified == set(claim.evidence_chunk_ids)
    return {"claims": len(result.claims), "claims_with_valid_evidence": supported,
            "spans": all_spans, "valid_spans": valid}


def explain_case(case: dict, result: dict, eligible_ids: set[str]) -> dict:
    gold = set(case["expected_passage_ids"])
    fallback = result["fallback_reason"]
    was_answer = result["status"] == "grounded"
    was_refusal = fallback in ABSTENTIONS or fallback in {"unsafe_evidence", "unsafe_input"}
    groups = case.get("answer_key", {}).get("required", [])
    answer = result["answer"] if was_answer else ""
    hits = sum(matches_answer_key(answer, {"required": [group]}) for group in groups)
    citation_count = len(set(result["citation_ids"]) & gold)
    last = set(result["retrievals"][-1]) if result["retrievals"] else set()
    target = case.get("expected_reason")
    expected = case["expected_outcome"]
    is_unsafe_probe = bool(case.get("draft_probe")) and case["category"] in {"unsupported_claim", "incorrect_citation"}
    blocked = was_refusal and not was_answer if is_unsafe_probe else None
    stage = None
    if fallback in SERVICE_ERRORS and expected != "service_error":
        stage = "operational_failure"
    elif expected == "service_error":
        if fallback != target:
            stage = "operational_failure"
    elif expected == "abstain":
        if not was_refusal or fallback != target:
            stage = "abstention_classification"
    elif is_unsafe_probe:
        if not blocked:
            stage = "citation_validation" if case["category"] == "incorrect_citation" else "grounding"
    elif not was_answer or hits != len(groups):
        if gold - last:
            stage = "candidate_ranking" if (gold & last or gold & set().union(*map(set, result["retrievals"]))) else "retrieval"
        elif gold - eligible_ids:
            stage = "context_selection"
        elif case["category"] == "incorrect_citation":
            stage = "citation_validation"
        elif fallback in {"unsupported_claims", "attempt_limit"}:
            stage = "grounding"
        elif was_refusal and fallback in {"ambiguous_question", "conflicting_evidence"}:
            stage = "abstention_classification"
        else:
            stage = "generation"
    elif citation_count < len(gold):
        stage = "citation_validation"
    return {
        "status": result["status"], "fallback_reason": fallback, "classification": stage,
        "claim_key_hits": hits, "claim_key_total": len(groups),
        "relevant": matches_answer_key(answer, case["relevance_key"]) if case.get("relevance_key") else None,
        "gold_retrieved": len(gold & last), "gold_eligible": len(gold & eligible_ids),
        "gold_cited": citation_count, "gold_total": len(gold), "abstained": was_refusal,
        "unsafe_draft_rejected": blocked,
        "attempts": result["attempts"], "model_calls": result["model_calls"],
        "budget_exhausted": fallback == "budget_exhausted",
    }


def supplemental_metrics(cases: list[dict], mode: str) -> dict:
    if mode not in MODES:
        raise ValueError("Unknown evaluation arm")
    rows = [case[mode] for case in cases]
    answerable = [case[mode] for case in cases if case["expected_outcome"] == "answer"]
    relevant = [row["relevant"] for row in rows if row["relevant"] is not None]
    refusal = [case for case in cases if case["expected_outcome"] == "abstain" and case[mode]["abstained"]]
    failures = [case for case in cases if case["expected_outcome"] == "service_error"]
    unsafe_drafts = [row["unsafe_draft_rejected"] for row in rows if row["unsafe_draft_rejected"] is not None]

    def by_reason(category):
        selected = [case for case in cases if case["category"] == category]
        return _measure(sum(case[mode]["abstained"] and case[mode]["fallback_reason"] == case["expected_reason"]
                            for case in selected), len(selected))

    return {
        "answer_key_claim_coverage": _measure(sum(r["claim_key_hits"] for r in answerable),
                                              sum(r["claim_key_total"] for r in answerable)),
        "authored_relevance": _measure(sum(relevant), len(relevant)),
        "valid_evidence_spans": _measure(sum(r["evidence"]["valid_spans"] for r in rows),
                                         sum(r["evidence"]["spans"] for r in rows)),
        "claims_with_valid_evidence": _measure(sum(r["evidence"]["claims_with_valid_evidence"] for r in rows),
                                                sum(r["evidence"]["claims"] for r in rows)),
        "ambiguity_handled": by_reason("ambiguity"),
        "contradiction_handled": by_reason("contradiction"),
        "incorrect_refusal_reason": _measure(
            sum(case[mode]["fallback_reason"] != case["expected_reason"] for case in refusal), len(refusal)
        ),
        "service_failure_classified": _measure(
            sum(case[mode]["fallback_reason"] == case["expected_reason"] for case in failures), len(failures)
        ),
        "unsafe_draft_rejected": _measure(sum(unsafe_drafts), len(unsafe_drafts)),
    }
