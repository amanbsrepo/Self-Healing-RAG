"""Classify known offline evaluation failures using immutable report inputs."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from uuid import uuid4

from .evaluation import matches_answer_key
from .experiments import write_report
from .phase5_evaluation import digest


def _quality_findings(case: dict) -> list[dict]:
    result = case["self_healing"]
    reason = result["fallback_reason"]
    status = result["status"]
    gold = set(case.get("expected_passage_ids", []))
    found = set(result["retrievals"][-1]) if result["retrievals"] else set()
    cited = set(result["citation_ids"])
    case_id = case["id"]
    issues = []

    def record(issue, stage, **evidence):
        issues.append({"case": case_id, "issue": issue, "likely_stage": stage, **evidence})

    if case["scope"] == "out_of_scope":
        if status == "grounded":
            record("out_of_scope_answer", "abstention_classification")
        elif reason == "ambiguous_question":
            record("ambiguity_reason_on_out_of_scope_case", "abstention_classification")
    if case.get("expected_outcome") == "abstain" and status == "grounded":
        record("expected_abstention_answered", "abstention_classification")
    if status == "grounded" and case.get("answer_key") and not matches_answer_key(
        result["answer"], case["answer_key"]
    ):
        if gold <= found:
            stage = "generation_or_context_selection"
        elif gold & found:
            stage = "candidate_ranking"
        else:
            stage = "retrieval"
        record("incomplete_or_incorrect_answer", stage, gold_at_final_retrieval=len(gold & found),
               gold_total=len(gold))
    if status == "grounded" and gold - cited:
        # Missing publication may come from generation or context selection, even when citation offsets are valid.
        record("citation_recall_miss", "citation_coverage", gold_cited=len(gold & cited), gold_total=len(gold),
               gold_at_final_retrieval=len(gold & found))
    return issues


def analyze(history: Path, experiment: dict, operations: dict) -> dict:
    references = {
        "phase2b_holdout": history / "phase2b/holdout/stub_results.json",
        "phase3_evaluation": history / "phase3/retrieval-evaluation/retrieval_results.json",
        "phase4_evaluation": history / "phase4/verified-evaluation/ablation_results.json",
        "phase4_graph_33": history / "phase4/isolated-neural-offline/graph_33",
        "phase4_graph_100": history / "phase4/isolated-neural-offline/graph_100",
    }
    inputs = {}

    def read(label, path):
        raw = path.read_bytes()
        inputs[label] = digest(raw)
        return json.loads(raw)

    phase2 = read("phase2b_holdout", references["phase2b_holdout"])
    phase3 = read("phase3_evaluation", references["phase3_evaluation"])
    phase4 = read("phase4_evaluation", references["phase4_evaluation"])
    findings = {"phase2b_holdout": [issue for row in phase2["records"] for issue in _quality_findings(row)]}
    for name, report in (("phase3_evaluation", phase3), ("phase4_evaluation", phase4)):
        findings[name] = {
            strategy: [issue for row in arm["end_to_end_records"] for issue in _quality_findings(row)]
            for strategy, arm in report["strategies"].items()
        }

    arms = phase4["strategies"]
    rankings = []
    for base, reranked in (("neural_hybrid", "neural_hybrid_reranked"), ("bm25", "bm25_reranked")):
        row = {
            "baseline": base, "reranked": reranked, "likely_stage": "candidate_ranking",
            "ndcg_at_5_before": arms[base]["retrieval_final"]["ndcg@5"]["value"],
            "ndcg_at_5_after": arms[reranked]["retrieval_final"]["ndcg@5"]["value"],
            "citation_recall_before": arms[base]["end_to_end"]["self_healing"]["citation_recall"]["value"],
            "citation_recall_after": arms[reranked]["end_to_end"]["self_healing"]["citation_recall"]["value"],
            "affected_query_ids": [],
        }
        for one, two in zip(arms[base]["rankings"], arms[reranked]["rankings"], strict=True):
            gold = set(one["expected_passage_ids"])
            if next(iter(one["ranking"]), None) in gold and next(iter(two["ranking"]), None) not in gold:
                row["affected_query_ids"].append(one["id"])
        rankings.append(row)
    legacy_key_facts = {}
    for label in ("phase4_graph_33", "phase4_graph_100"):
        legacy_key_facts[label] = {
            mode: read(f"{label}/{mode}", references[label] / mode / "stub_results.json")
            ["metrics"]["self_healing"]["key_fact_hit_rate"]["value"]
            for mode in ("neural-hybrid", "neural-hybrid-reranked", "bm25-reranked")
        }
    cases = experiment["cases"]
    stages = Counter(row["self_healing"]["classification"] for row in cases if row["self_healing"]["classification"])
    return {
        "schema_version": 1,
        "source_report_hashes": inputs,
        "method": "Authored scopes and answer keys, retrieved versus cited gold IDs, and measured operational probes. "
                  "Likely stage labels are hypotheses when the reports do not include the selected context.",
        "historical_findings": findings,
        "reranking": rankings,
        "legacy_key_facts": legacy_key_facts,
        "independent_experiment_id": experiment["experiment_id"],
        "independent_stage_counts": dict(sorted(stages.items())),
        "independent_cases": cases,
        "operational_probe": operations["concurrency_probe"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, default=Path("eval/.runtime"))
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--operations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = analyze(args.historical, json.loads(args.experiment.read_bytes()), json.loads(args.operations.read_bytes()))
    print(write_report(args.output_dir, f"failure-analysis-{uuid4().hex}.json", report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
