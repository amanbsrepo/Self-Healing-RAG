from __future__ import annotations

import math
import re
from typing import Any


def _percentage(numerator: float, denominator: float) -> float:
    if not denominator:
        return 0.0
    return round(100.0 * numerator / denominator, 2)


def calculate_metrics(
    records: list[dict[str, Any]],
    mode: str,
) -> dict[str, float]:
    """Reproduce the historical reports and their original metric semantics."""
    if mode not in {"single_pass", "self_healing"}:
        raise ValueError(f"Unknown evaluation mode: {mode}")

    total_claims = 0
    supported_claims = 0
    key_fact_hits = 0
    key_fact_total = 0
    expected_source_hits = 0
    expected_source_total = 0
    fallback_count = 0
    out_of_scope_count = 0
    out_of_scope_refusals = 0
    attempt_total = 0

    for record in records:
        result = record[mode]
        claims = result.get("claims", [])
        total_claims += len(claims)
        supported_claims += sum(
            1 for claim in claims if claim.get("supported")
        )
        attempt_total += int(result.get("attempts", 0))

        is_fallback = result.get("status") == "fallback"
        fallback_count += int(is_fallback)

        if record.get("scope") == "out_of_scope":
            out_of_scope_count += 1
            out_of_scope_refusals += int(is_fallback)
        else:
            answer = str(result.get("answer", "")).lower()
            for fact in record.get("key_facts", []):
                key_fact_total += 1
                key_fact_hits += int(str(fact).lower() in answer)

            source_names = {
                str(source.get("source", ""))
                for source in result.get("sources", [])
            }
            for expected_source in record.get("expected_sources", []):
                expected_source_total += 1
                expected_source_hits += int(
                    expected_source in source_names
                )

    return {
        "claim_support_rate": _percentage(
            supported_claims,
            total_claims,
        ),
        "key_fact_hit_rate": _percentage(
            key_fact_hits,
            key_fact_total,
        ),
        "out_of_scope_refusal_rate": _percentage(
            out_of_scope_refusals,
            out_of_scope_count,
        ),
        "fallback_rate": _percentage(
            fallback_count,
            len(records),
        ),
        "average_attempts": round(
            attempt_total / len(records),
            2,
        ) if records else 0.0,
        "expected_source_hit_rate": _percentage(
            expected_source_hits,
            expected_source_total,
        ),
    }


METRIC_DEFINITIONS = {
    "recall_at_k": "Mean fraction of gold passages retrieved in the first k results "
                   "on the first search, across passage-labeled questions.",
    "mrr_at_k": "Mean reciprocal rank of the first gold passage in the first k results "
                "on the first search, across passage-labeled questions. Misses score zero.",
    "final_recall_at_k": "Mean fraction of gold passages in the first k results of the last "
                         "search, across passage-labeled questions.",
    "citation_precision": "Gold-matching published citations divided by all unique published "
                          "citations on passage-labeled questions, pooled across queries.",
    "citation_recall": "Gold-matching published citations divided by all gold passages "
                       "on passage-labeled questions, pooled across queries.",
    "answer_correctness": "Published answers passing all required and forbidden answer-key "
                          "rules divided by questions with an original answer key. "
                          "Lexical agreement with authored labels, not a semantic judgment.",
    "out_of_scope_refusal_rate": "Abstentions without service errors divided by all "
                                 "out-of-scope questions.",
    "in_scope_abstention_rate": "Abstentions without service errors divided by all in-scope "
                                "questions that expect an answer.",
    "expected_abstention_rate": "Abstentions without service errors divided by questions "
                                "explicitly labeled to abstain within scope.",
    "recovery_success_rate": "Correct answers published after a retry divided by all labeled "
                             "answerable questions eligible for another search after the first pass.",
    "service_error_rate": "Retrieval, generation, or critic failures divided by all questions.",
    "mean_retrieval_attempts": "Total recorded search attempts divided by all questions.",
    "mean_model_calls": "Mean recorded generation, critic, and provider retry calls per query.",
    "mean_latency_ms": "Mean elapsed graph time per query, including retrieval, generation, and "
                       "critique, with corpus and graph construction excluded.",
    "p95_latency_ms": "Nearest-rank 95th percentile of elapsed graph time across all queries.",
    "claim_support_rate": "Critic-supported claims divided by all claims in published answers. "
                          "The stub critic is a lexical heuristic.",
    "key_fact_hit_rate": "Case-insensitive fact labels present in published answers divided by "
                         "all legacy fact labels on in-scope questions.",
    "expected_source_hit_rate": "Expected filenames listed with published answers divided by "
                                "all legacy expected filenames on in-scope questions.",
    "fallback_rate": "All terminal fallbacks divided by all questions, including service errors.",
}
MODES = ("single_pass", "self_healing")
ABSTENTIONS = {
    "no_evidence", "model_abstained", "attempt_limit", "insufficient_evidence",
    "unsupported_claims", "ambiguous_question", "conflicting_evidence",
}
SERVICE_ERRORS = {
    "retrieval_error", "generation_error", "critic_error", "budget_exhausted", "invalid_output",
}


def _answer_contains(answer: str, label: str) -> bool:
    pattern = r"(?<![\w-])" + re.escape(label.casefold()) + r"(?![\w-])"
    return re.search(pattern, answer.casefold()) is not None


def matches_answer_key(answer: str, key: dict[str, list]) -> bool:
    answer = re.sub(r"\[[^\]]+\]", "", answer)
    return all(
        any(_answer_contains(answer, alias) for alias in aliases) for aliases in key["required"]
    ) and not any(_answer_contains(answer, alias) for alias in key.get("forbidden", []))


def _measure(numerator: float, denominator: int, *, unit: str = "%") -> dict[str, Any]:
    scale = 100 if unit == "%" else 1
    return {
        "value": round(scale * numerator / denominator, 4) if denominator else None,
        "numerator": round(numerator, 6),
        "denominator": denominator,
        "unit": unit,
    }


def _ranks(result: dict, gold: set[str], k: int, *, final: bool = False) -> list[int]:
    attempts = result["retrievals"]
    ranked = attempts[-1 if final else 0] if attempts else []
    return [rank for rank, chunk_id in enumerate(dict.fromkeys(ranked), 1)
            if rank <= k and chunk_id in gold]


def summarize_benchmark(records: list[dict], mode: str, k: int) -> dict[str, dict]:
    if mode not in MODES or k < 1:
        raise ValueError("Benchmark metrics require a supported mode and k >= 1")

    results = [record[mode] for record in records]
    passage_rows = [
        (record[mode], set(record["expected_passage_ids"]))
        for record in records if record.get("expected_passage_ids")
    ]
    first_ranks = [(_ranks(result, gold, k), gold) for result, gold in passage_rows]
    citation_hits = citation_count = passage_count = 0
    for result, gold in passage_rows:
        citations = set(result["citation_ids"]) if result["status"] == "grounded" else set()
        citation_hits += len(citations & gold)
        citation_count += len(citations)
        passage_count += len(gold)

    keyed = [record for record in records if record.get("answer_key")]
    eligible = [
        record for record in keyed
        if record["scope"] == "in_scope"
        and record["single_pass"].get(
            "recovery_eligible", record["single_pass"]["fallback_reason"] == "attempt_limit"
        )
    ]
    out_of_scope = [row[mode] for row in records if row["scope"] == "out_of_scope"]
    in_scope = [
        row[mode] for row in records
        if row["scope"] == "in_scope" and row.get("expected_outcome", "answer") == "answer"
    ]
    ambiguous = [
        row[mode] for row in records
        if row["scope"] == "in_scope" and row.get("expected_outcome") == "abstain"
    ]
    facts = sources = fact_hits = source_hits = 0
    for record in records:
        if record["scope"] != "in_scope":
            continue
        result = record[mode]
        answer = result["answer"].casefold() if result["status"] == "grounded" else ""
        published_sources = (
            {source["source"] for source in result["sources"]}
            if result["status"] == "grounded" else set()
        )
        key_facts = record.get("key_facts", [])
        expected_sources = record.get("expected_sources", [])
        facts += len(key_facts)
        sources += len(expected_sources)
        fact_hits += sum(fact.casefold() in answer for fact in key_facts)
        source_hits += sum(source in published_sources for source in expected_sources)

    published_claims = [
        claim for result in results if result["status"] == "grounded"
        for claim in result["claims"]
    ]
    latencies = sorted(result["latency_ms"] for result in results)
    model_calls = [result["model_calls"] for result in results if "model_calls" in result]
    p95 = latencies[math.ceil(0.95 * len(latencies)) - 1] if latencies else None

    return {
        "recall_at_k": _measure(
            sum(len(ranks) / len(gold) for ranks, gold in first_ranks), len(passage_rows)
        ),
        "mrr_at_k": _measure(
            sum(1 / ranks[0] for ranks, _ in first_ranks if ranks), len(passage_rows), unit="ratio"
        ),
        "final_recall_at_k": _measure(
            sum(len(_ranks(result, gold, k, final=True)) / len(gold)
                for result, gold in passage_rows),
            len(passage_rows),
        ),
        "citation_precision": _measure(citation_hits, citation_count),
        "citation_recall": _measure(citation_hits, passage_count),
        "answer_correctness": _measure(
            sum(row[mode]["status"] == "grounded"
                and matches_answer_key(row[mode]["answer"], row["answer_key"]) for row in keyed),
            len(keyed),
        ),
        "out_of_scope_refusal_rate": _abstention_rate(out_of_scope),
        "in_scope_abstention_rate": _abstention_rate(in_scope),
        "expected_abstention_rate": _abstention_rate(ambiguous),
        "recovery_success_rate": _measure(
            sum(row[mode]["status"] == "grounded" and len(row[mode]["retrievals"]) > 1
                and matches_answer_key(row[mode]["answer"], row["answer_key"])
                for row in eligible),
            len(eligible),
        ),
        "service_error_rate": _measure(
            sum(result["fallback_reason"] in SERVICE_ERRORS for result in results), len(results)
        ),
        "mean_retrieval_attempts": _measure(
            sum(len(result["retrievals"]) for result in results), len(results), unit="attempts"
        ),
        "mean_model_calls": _measure(sum(model_calls), len(model_calls), unit="calls"),
        "mean_latency_ms": _measure(sum(latencies), len(latencies), unit="ms"),
        "p95_latency_ms": {"value": p95, "numerator": None, "denominator": len(latencies),
                           "unit": "ms"},
        "claim_support_rate": _measure(
            sum(bool(claim["supported"]) for claim in published_claims), len(published_claims)
        ),
        "key_fact_hit_rate": _measure(fact_hits, facts),
        "expected_source_hit_rate": _measure(source_hits, sources),
        "fallback_rate": _measure(
            sum(result["status"] == "fallback" for result in results), len(results)
        ),
    }


def _abstention_rate(results: list[dict]) -> dict:
    return _measure(
        sum(result["status"] == "fallback" and result["fallback_reason"] in ABSTENTIONS
            for result in results),
        len(results),
    )
