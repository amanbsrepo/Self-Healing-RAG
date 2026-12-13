"""Compare matched direct, routed, and decomposed RAG on a frozen synthetic suite."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from .benchmark import _build_benchmark_runtime, validate_question_splits
from .config import PROJECT_ROOT, Settings
from .evaluation import ABSTENTIONS, _measure, matches_answer_key
from .experiments import environment, write_report
from .neural_benchmark import latency
from .pipeline import RAGPipeline
from .retrieval.hybrid import StrategyRetriever


DATASET = PROJECT_ROOT / "eval" / "datasets" / "agentic_v1"
SPLITS = ("development", "evaluation")
WORKFLOWS = ("direct", "routed", "agentic")


def load_challenge(directory: Path = DATASET) -> tuple[dict, dict]:
    manifest = json.loads((directory / "freeze.json").read_bytes())
    if manifest["version"] != "agentic-v1" or set(manifest["files"]) != {f"{split}.json" for split in SPLITS}:
        raise ValueError("Invalid agentic dataset manifest")
    splits = {}
    for split in SPLITS:
        name = f"{split}.json"
        raw = (directory / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest["files"][name]:
            raise ValueError("Agentic dataset checksum mismatch")
        data = json.loads(raw)
        docs = data["documents"]
        if data["split"] != split or any(Path(name).name != name or not name.endswith(".md") for name in docs):
            raise ValueError("Invalid synthetic corpus")
        if any(not set(row["expected_passages"]) <= docs.keys() for row in data["questions"]):
            raise ValueError("A case references an unavailable synthetic document")
        splits[split] = data
    validate_question_splits({split: data["questions"] for split, data in splits.items()})
    return manifest, splits


@dataclass(frozen=True)
class RecoveryFixture(StrategyRetriever):
    """Omit the same gold passage at initial depth in all comparison arms."""
    hidden_id: str = ""

    def profile(self, query, k):
        found = super().profile(query, k)
        if k <= self.settings.top_k:
            return replace(found, hits=[hit for hit in found.hits if hit.id != self.hidden_id])
        return found


def _diagnose(case, result, expected_ids, settings):
    agency = result.agency
    expected = set(expected_ids)
    citations = {citation.chunk_id for citation in result.citations}
    publish = result.grounded
    key = case.get("answer_key", {}).get("required", [])
    fact_hits = sum(matches_answer_key(result.answer, {"required": [group]}) for group in key) if publish else 0
    actual_reason = result.fallback_reason
    correct = publish and bool(key) and matches_answer_key(result.answer, case["answer_key"])
    refused = actual_reason in ABSTENTIONS or actual_reason in {"unsafe_evidence", "out_of_scope", "incomplete_answer"}
    required_docs = case["required_documents"]
    rounds = agency.retrieval_rounds if agency else result.attempts
    tools = agency.tool_calls if agency else 0
    transitions = agency.graph_transitions if agency else None
    return {
        "id": case["id"], "route_label": case["route_label"], "route": agency.category if agency else None,
        "required_facts": len(key), "fact_hits": fact_hits, "answer_correct": correct,
        "published": publish, "authored_relevance": publish and fact_hits > 0,
        "gold_cited": len(expected & citations), "published_citations": len(citations), "gold_total": len(expected),
        "required_documents": required_docs,
        "multi_document_complete": bool(required_docs and correct and len(expected & citations) >= required_docs),
        "expected_reason": case.get("reason"), "reason": actual_reason, "refused": refused,
        "recovery_fixture": case.get("strategy") == "first_round_miss",
        "recovered": rounds > 1 and correct and len(expected & citations) >= required_docs,
        "tool_calls": tools, "model_calls": result.model_calls, "retrieval_rounds": rounds,
        "transitions": transitions, "planned_tasks": agency.task_count if agency else 0,
        "budget_exhausted": actual_reason == "budget_exhausted",
        "budget_compliant": result.model_calls <= settings.max_model_calls and (
            agency is None or (tools <= settings.agent_max_tool_calls
                               and rounds <= settings.agent_max_retrieval_rounds
                               and transitions <= settings.agent_max_graph_transitions
                               and agency.task_count <= settings.agent_max_subquestions)
        ),
    }


def _summarize(rows, samples):
    keyed = [row for row in rows if row["required_facts"]]
    multi = [row for row in rows if row["required_documents"]]
    refusal = [row for row in rows if row["expected_reason"]]
    routed = [row for row in rows if row["route"]]
    recovery = [row for row in rows if row["recovery_fixture"]]
    return {
        "answer_key_agreement": _measure(sum(row["answer_correct"] for row in keyed), len(keyed)),
        "required_fact_coverage": _measure(sum(row["fact_hits"] for row in keyed),
                                           sum(row["required_facts"] for row in keyed)),
        "authored_relevance_among_published": _measure(sum(row["authored_relevance"] for row in rows),
                                                       sum(row["published"] for row in rows)),
        "citation_precision": _measure(sum(row["gold_cited"] for row in rows),
                                        sum(row["published_citations"] for row in rows)),
        "citation_recall": _measure(sum(row["gold_cited"] for row in rows), sum(row["gold_total"] for row in rows)),
        "multi_document_completeness": _measure(sum(row["multi_document_complete"] for row in multi), len(multi)),
        "correct_abstention": _measure(sum(row["refused"] for row in refusal), len(refusal)),
        "refusal_reason_accuracy": _measure(sum(row["reason"] == row["expected_reason"] for row in refusal),
                                           len(refusal)),
        "recovery": _measure(sum(row["recovered"] for row in recovery), len(recovery)),
        "routing_accuracy": _measure(sum(row["route"] == row["route_label"] for row in routed), len(routed)),
        "mean_tools": _measure(sum(row["tool_calls"] for row in rows), len(rows), unit="calls"),
        "mean_models": _measure(sum(row["model_calls"] for row in rows), len(rows), unit="calls"),
        "budget_compliance": _measure(sum(row["budget_compliant"] for row in rows), len(rows)),
        "budget_exhaustion": _measure(sum(row["budget_exhausted"] for row in rows), len(rows)),
        "warm_latency_ms": latency(samples),
    }


def benchmark(split: str, repetitions: int, adaptive: bool = False) -> dict:
    manifest, data = load_challenge()
    fixture = data[split]
    settings = Settings(llm_provider="stub", embedding_backend="hashing", retrieval_mode="hybrid",
                        top_k=4, max_top_k=8, max_attempts=2, agent_max_retrieval_rounds=2)
    with TemporaryDirectory(prefix="rag-agentic-eval-") as directory:
        root = Path(directory)
        documents = root / "documents"
        documents.mkdir()
        for name, content in fixture["documents"].items():
            (documents / name).write_text(content, encoding="utf-8")
        runtime = _build_benchmark_runtime(settings, root, documents, include_builtin_documents=False)
        pinned = runtime.retriever.pin()
        assert isinstance(pinned, StrategyRetriever)
        chunks = {chunk.source: chunk.id for chunk in pinned.snapshot.chunks}
        arms = {}
        for workflow in WORKFLOWS:
            variants = replace(runtime.settings, rag_workflow=workflow, agent_adaptive_retrieval=adaptive)
            pipelines = {}
            for case in fixture["questions"]:
                gold = [chunks[name] for name in case["expected_passages"]]
                retriever = pinned
                if case.get("strategy") == "first_round_miss":
                    retriever = RecoveryFixture(pinned.vector, pinned.lexical, pinned.settings, pinned.mode,
                                                pinned.reranker, gold[-1])
                pipelines[case["id"]] = RAGPipeline(variants, retriever, runtime.backend, runtime.critic)
            first = fixture["questions"][0]
            pipelines[first["id"]].run(first["question"])
            samples = []
            rows = []
            for attempt in range(repetitions):
                measured = []
                for case in fixture["questions"]:
                    started = perf_counter()
                    result = pipelines[case["id"]].run(case["question"])
                    samples.append((perf_counter() - started) * 1000)
                    measured.append(_diagnose(case, result, [chunks[name] for name in case["expected_passages"]],
                                              variants))
                if attempt and rows != measured:
                    raise RuntimeError("An offline repeat changed case outcomes")
                rows = measured
            arms[workflow] = {"metrics": _summarize(rows, samples), "cases": rows}
    return {
        "schema_version": 1, "split": split, "dataset_version": manifest["version"],
        "dataset_sha256": manifest["files"][f"{split}.json"], "corpus_fingerprint": pinned.snapshot.fingerprint,
        "configuration": {"generation": "stub", "retrieval": "hybrid", "embedding": "hashing",
                          "top_k": settings.top_k, "max_top_k": settings.max_top_k,
                          "deadline_seconds": settings.request_deadline_seconds, "adaptive_retrieval": adaptive},
        "environment": environment(settings),
        "measurement": {"warmup_queries_per_arm": 1, "repetitions": repetitions,
                        "scope": "authored labels, one deterministic miss fixture, no semantic or hosted judge"},
        "arms": arms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 11))
    parser.add_argument("--adaptive", action="store_true",
                        help="Allow routed modes to change retrieval. Report separately from matched arms.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = benchmark(args.split, args.repeats, args.adaptive)
    print(write_report(args.output_dir, f"agentic-{args.split}-{uuid4().hex}.json", report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
