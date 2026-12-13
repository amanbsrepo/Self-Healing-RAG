"""Reproducible, append-only experiment reports using the offline benchmark graph."""
from __future__ import annotations

import argparse
import json
import platform
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from .benchmark import _build_benchmark_runtime, _pipelines, result_record
from .benchmark_fixtures import SCENARIOS, ControlledScenario
from .config import Settings
from .critic import Critic
from .evaluation import METRIC_DEFINITIONS, MODES, summarize_benchmark
from .model_artifacts import MODEL_CACHE
from .neural_benchmark import STRATEGIES, latency
from .phase5_evaluation import (
    DATASET,
    DEFINITIONS,
    SPLITS,
    DraftProbe,
    digest,
    explain_case,
    inspect_evidence,
    load_dataset,
    supplemental_metrics,
)
from .pipeline import RAGPipeline
from .retrieval_evaluation import RETRIEVAL_DEFINITIONS, retrieval_metrics


class StageCollector:
    """Collect scalar timings and counters for a bounded offline workload."""
    def __init__(self):
        self.samples: dict[str, list[float]] = defaultdict(list)
        self.cache_hits = 0
        self.cache_observations = 0
        self.budget_exhausted = 0
        self.timed_out_spans = 0
        self.completed = 0

    def export(self, events):
        active = set()
        for event in events:
            if event.phase == "start":
                active.add(event.span_id)
                continue
            active.discard(event.span_id)
            fields = event.fields
            self.samples[event.stage].append(fields["duration_ms"])
            if event.stage == "model_worker":
                for key in ("worker_inference_ms", "worker_load_ms", "queue_wait_ms"):
                    if key in fields:
                        self.samples[key].append(fields[key])
                if "model_cache_hit" in fields:
                    self.cache_observations += 1
                    self.cache_hits += fields["model_cache_hit"]
            if event.stage == "request":
                self.budget_exhausted += fields.get("reason") == "budget_exhausted"
                self.completed += 1
        self.timed_out_spans += len(active)

    def summary(self) -> dict:
        return {
            "p50_p95_ms": {name: latency(values) for name, values in sorted(self.samples.items())},
            "model_cache_hits": self.cache_hits, "model_cache_observations": self.cache_observations,
            "budget_exhausted_requests": self.budget_exhausted, "requests": self.completed,
            "unfinished_spans": self.timed_out_spans,
        }


def experiment_settings(strategy: str, cache: Path | None = None) -> Settings:
    backend, mode, rerank = STRATEGIES[strategy]
    return Settings(
        llm_provider="stub", embedding_backend=backend, retrieval_mode=mode,
        reranker_enabled=rerank, model_cache_dir=cache or MODEL_CACHE, telemetry_enabled=True,
    )


def environment(settings: Settings) -> dict:
    packages = ["langgraph", "faiss-cpu", "numpy", "langsmith"]
    if settings.reranker_enabled or settings.embedding_backend == "sentence_transformers":
        packages.extend(["torch", "transformers", "sentence-transformers"])
    return {
        "python": platform.python_version(), "system": platform.system(),
        "os_version": platform.mac_ver()[0] if platform.system() == "Darwin" else platform.release(),
        "architecture": platform.machine(), "packages": {package: version(package) for package in packages},
    }


def configuration(settings: Settings) -> dict:
    return {
        "retrieval": {
            "mode": settings.retrieval_mode, "top_k": settings.top_k, "max_top_k": settings.max_top_k,
            "candidate_k": settings.retrieval_candidate_k, "rrf_rank_constant": settings.rrf_rank_constant,
            "bm25_k1": settings.bm25_k1, "bm25_b": settings.bm25_b,
        },
        "embedding": {
            "backend": settings.embedding_backend,
            "model": settings.embedding_model if settings.embedding_backend != "hashing" else "hashing-512",
            "revision": settings.embedding_model_revision if settings.embedding_backend != "hashing" else None,
            "batch_size": settings.embedding_batch_size, "device": settings.model_device,
        },
        "reranker": {
            "enabled": settings.reranker_enabled,
            "model": settings.reranker_model if settings.reranker_enabled else None,
            "revision": settings.reranker_model_revision if settings.reranker_enabled else None,
            "candidate_k": settings.rerank_candidate_k, "batch_size": settings.rerank_batch_size,
        },
        "generation_backend": settings.llm_provider,
        "chunking": {"size_words": settings.chunk_size_words, "overlap_words": settings.chunk_overlap_words},
        "evaluation_version": "phase5-evidence-v1",
        "prompt_or_generation_config": "stub-extractive-critic-v1",
        "request_limits": {
            "single_pass_attempts": 1, "max_attempts": settings.max_attempts,
            "request_deadline_seconds": settings.request_deadline_seconds,
            "max_model_calls": settings.max_model_calls, "provider_retries": settings.provider_retries,
            "provider_timeout_seconds": settings.provider_timeout_seconds,
            "max_request_tokens": settings.max_request_tokens, "max_output_tokens": settings.max_output_tokens,
            "max_context_chars": settings.max_context_chars, "max_response_chars": settings.max_response_chars,
        },
    }


def _probe_pipelines(runtime, case, chunks, collectors, baseline):
    if not (case.get("scenario") or case.get("draft_probe")):
        return baseline
    gold = [chunks[name] for name in case["expected_passages"]]
    if case.get("scenario"):
        if case["scenario"] not in SCENARIOS:
            raise ValueError("Unknown Phase 5 controlled scenario")
        distractor = next(chunk for chunk in chunks.values() if chunk not in gold)
        fixture = ControlledScenario(case["scenario"], distractor, gold[0] if gold else None)
        retriever = fixture
        backend = fixture
    else:
        probe = case["draft_probe"]
        backend = DraftProbe(probe["answer"], chunks[probe["citation"]].id)
        retriever = runtime.retriever
    return {
        mode: RAGPipeline(
            replace(runtime.settings, max_attempts=1) if mode == "single_pass" else runtime.settings,
            retriever, backend, Critic(backend), telemetry_exporter=collectors[mode],
        ) for mode in MODES
    }


def _run_cases(runtime, cases, collectors):
    snapshot = runtime.retriever.snapshot
    assert snapshot is not None
    chunks = {chunk.source: chunk for chunk in snapshot.chunks}
    if len(chunks) != len(snapshot.chunks):
        raise ValueError("The synthetic benchmark requires exactly one indexed chunk per source")
    baseline = _pipelines(runtime, telemetry_exporters=collectors)
    records = []
    diagnostics = []
    for case in cases:
        selected = _probe_pipelines(runtime, case, chunks, collectors, baseline)
        record = {**case, "expected_passage_ids": [chunks[name].id for name in case["expected_passages"]]}
        if case["expected_outcome"] != "answer":
            record.pop("answer_key", None)
        details = {key: case[key] for key in ("id", "category", "scope", "expected_outcome")}
        details["expected_reason"] = case.get("expected_reason")
        details["label_source"] = "authored_synthetic"
        details["execution"] = "controlled_graph" if case.get("scenario") else (
            "authored_draft_stub_critic" if case.get("draft_probe") else "stub_pipeline"
        )
        for mode in MODES:
            started = perf_counter()
            result = selected[mode].run(case["question"])
            row = result_record(result, (perf_counter() - started) * 1000)
            row["graph_retries"] = sum(event.get("decision") in {"retrieve", "generate"} for event in result.trace)
            record[mode] = row
            details[mode] = explain_case(record, row, {hit.id for hit in result.retrieved_chunks})
            details[mode]["evidence"] = inspect_evidence(result)
        records.append(record)
        diagnostics.append(details)
    return records, diagnostics


def run_experiment(split: str, strategy: str, *, dataset: Path = DATASET, cache: Path | None = None) -> dict:
    manifest, datasets = load_dataset(dataset)
    fixture = datasets[split]
    settings = experiment_settings(strategy, cache)
    collectors = {mode: StageCollector() for mode in MODES}
    with TemporaryDirectory(prefix="rag-observability-eval-") as directory:
        root = Path(directory)
        documents = root / "documents"
        documents.mkdir()
        for name, value in fixture["documents"].items():
            (documents / name).write_text(value, encoding="utf-8")
        runtime = _build_benchmark_runtime(settings, root, documents, include_builtin_documents=False)
        records, diagnostics = _run_cases(runtime, fixture["questions"], collectors)
        snapshot = runtime.retriever.snapshot
        assert snapshot is not None
        corpus_fingerprint = snapshot.fingerprint
    metadata = {
        "dataset": {"version": manifest["version"], "split": split, "sha256": manifest["files"][f"{split}.json"]},
        "corpus_fingerprint": corpus_fingerprint,
        "strategy": strategy,
        "configuration": configuration(settings),
        "environment": environment(settings),
    }
    return {
        "schema_version": 1, "experiment_id": uuid4().hex, "timestamp": datetime.now(timezone.utc).isoformat(),
        "configuration_fingerprint": digest(json.dumps(metadata, sort_keys=True).encode()),
        **metadata,
        "label_sources": {
            "references": "authored_synthetic", "operational_and_evidence_checks": "deterministic",
            "pipeline_critic": "lexical_stub_or_controlled_fault_fixture", "semantic_judge": "unavailable",
            "human_review": "not_performed",
        },
        "metric_definitions": {**METRIC_DEFINITIONS, **DEFINITIONS},
        "retrieval_definitions": RETRIEVAL_DEFINITIONS,
        "metrics": {
            mode: summarize_benchmark(records, mode, settings.top_k) | supplemental_metrics(diagnostics, mode)
            for mode in MODES
        },
        "retrieval": {
            mode: retrieval_metrics([
                {"ranking": row[mode]["retrievals"][0] if row[mode]["retrievals"] else [],
                 "expected_passage_ids": row["expected_passage_ids"]}
                for row in records
            ], (1, 3, settings.top_k))
            for mode in MODES
        },
        "stage_metrics": {mode: collectors[mode].summary() for mode in MODES},
        "operational_latency_ms": {
            "paired_recovery_overhead": latency([
                row["self_healing"]["latency_ms"] - row["single_pass"]["latency_ms"]
                for row in records if row["self_healing"]["graph_retries"] > row["single_pass"]["graph_retries"]
            ]),
            "self_healing_with_retry": latency([row["self_healing"]["latency_ms"] for row in records
                                                if row["self_healing"]["graph_retries"]]),
            "self_healing_without_retry": latency([row["self_healing"]["latency_ms"] for row in records
                                                   if not row["self_healing"]["graph_retries"]]),
        },
        "cases": diagnostics,
    }


def compare_experiments(before: dict, after: dict) -> dict:
    for key in ("schema_version", "dataset", "corpus_fingerprint"):
        if before[key] != after[key]:
            raise ValueError("Experiments must use the same report schema, dataset, and corpus")
    if before["configuration"]["evaluation_version"] != after["configuration"]["evaluation_version"]:
        raise ValueError("Experiments must use the same evaluation version")

    def delta(left, right):
        return {key: round(right[key]["value"] - left[key]["value"], 6)
                for key in sorted(left.keys() & right.keys())
                if left[key]["value"] is not None and right[key]["value"] is not None
                and left[key].get("unit") == right[key].get("unit")}

    return {
        "before": before["experiment_id"], "after": after["experiment_id"],
        "metric_deltas": {mode: delta(before["metrics"][mode], after["metrics"][mode]) for mode in MODES},
        "retrieval_deltas": {mode: delta(before["retrieval"][mode], after["retrieval"][mode]) for mode in MODES},
    }


def write_report(directory: Path, name: str, payload: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    with path.open("x", encoding="utf-8") as target:
        json.dump(payload, target, indent=2, ensure_ascii=False, allow_nan=False)
        target.write("\n")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    run = command.add_parser("run")
    run.add_argument("--split", choices=SPLITS, required=True)
    run.add_argument("--strategy", choices=STRATEGIES, default="hashing_vector")
    run.add_argument("--model-cache-dir", type=Path)
    run.add_argument("--output-dir", type=Path, required=True)
    compare = command.add_parser("compare")
    compare.add_argument("before", type=Path)
    compare.add_argument("after", type=Path)
    args = parser.parse_args(argv)
    if args.command == "compare":
        before, after = (json.loads(path.read_bytes()) for path in (args.before, args.after))
        print(json.dumps(compare_experiments(before, after), indent=2))
    else:
        report = run_experiment(args.split, args.strategy, cache=args.model_cache_dir)
        print(write_report(args.output_dir, f"experiment-{report['experiment_id']}.json", report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
