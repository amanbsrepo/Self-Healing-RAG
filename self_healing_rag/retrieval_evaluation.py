"""Binary passage-relevance metrics for ranked retrieval."""
from __future__ import annotations

from math import log2


RETRIEVAL_DEFINITIONS = {
    "recall": "Mean fraction of relevant passages retrieved by each cutoff, "
              "over queries with at least one relevant passage.",
    "mrr": "Mean reciprocal rank of the first relevant passage by the largest cutoff, "
           "over queries with at least one relevant passage. A miss contributes zero.",
    "ndcg": "Mean binary DCG using gain 1/log2(rank+1) divided by the ideal DCG, "
            "over queries with at least one relevant passage.",
    "precision": "Mean count of unique relevant passages in the first K positions divided by K, "
                 "over all queries. Empty positions and queries without relevant evidence contribute zero.",
    "zero_result_rate": "Fraction of queries returning no ranked candidates.",
    "duplicate_result_rate": "Repeated chunk ID occurrences divided by all returned positions "
                             "at the largest cutoff. Only the first occurrence gets relevance credit.",
    "candidate_ms": "Time spent obtaining candidates, including query vector encoding in the "
                    "vector branch. Hybrid runs the two branches sequentially.",
    "fusion_ms": "Time spent deduplicating and fusing the two candidate lists in hybrid mode.",
    "search_ms": "Wall-clock time of retrieval alone, including scoring, fusion, and result assembly.",
}


def _metric(numerator: float, denominator: int) -> dict:
    return {
        "value": round(numerator / denominator, 6) if denominator else None,
        "denominator": denominator,
    }


def retrieval_metrics(records: list[dict], cutoffs: tuple[int, ...] = (1, 3, 5, 10, 20)) -> dict:
    if not cutoffs or min(cutoffs) < 1:
        raise ValueError("Retrieval cutoffs must be positive")
    largest = max(cutoffs)
    total_positions = duplicates = zeros = positives = 0
    totals = {k: [0.0, 0.0, 0.0] for k in cutoffs}
    reciprocal_rank = 0.0
    for row in records:
        gold = set(row["expected_passage_ids"])
        results = row["ranking"][:largest]
        total_positions += len(results)
        duplicates += len(results) - len(set(results))
        zeros += not results
        if not gold:
            continue
        positives += 1
        seen = set()
        ranks = []
        for position, chunk_id in enumerate(results, 1):
            if chunk_id in gold and chunk_id not in seen:
                ranks.append(position)
            seen.add(chunk_id)
        if ranks:
            reciprocal_rank += 1 / ranks[0]
        for k in cutoffs:
            hits = [rank for rank in ranks if rank <= k]
            totals[k][0] += len(hits) / len(gold)
            totals[k][1] += len(hits) / k
            ideal = sum(1 / log2(rank + 1) for rank in range(1, min(k, len(gold)) + 1))
            totals[k][2] += sum(1 / log2(rank + 1) for rank in hits) / ideal
    return {
        **{f"recall@{k}": _metric(totals[k][0], positives) for k in cutoffs},
        **{f"precision@{k}": _metric(totals[k][1], len(records)) for k in cutoffs},
        **{f"ndcg@{k}": _metric(totals[k][2], positives) for k in cutoffs},
        f"mrr@{largest}": _metric(reciprocal_rank, positives),
        "zero_result_rate": _metric(zeros, len(records)),
        "duplicate_result_rate": _metric(duplicates, total_positions),
    }
