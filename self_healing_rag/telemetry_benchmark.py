"""Measure local telemetry on paired, offline stub workloads and cached neural inference."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from .benchmark import _build_benchmark_runtime
from .experiments import StageCollector, environment, experiment_settings, write_report
from .neural_benchmark import STRATEGIES, latency
from .phase5_evaluation import load_dataset
from .pipeline import RAGPipeline
from .telemetry import Event, trace_request


def _timed(pipeline, query: str):
    started = perf_counter()
    result = pipeline.run(query)
    return result, (perf_counter() - started) * 1000


def _signature(result) -> tuple:
    return (result.answer, result.status, result.fallback_reason, result.attempts,
            result.claims, result.citations, result.retrieval_mode)


def measure(strategy: str, samples: int, cache: Path | None = None) -> dict:
    if not 2 <= samples <= 120:
        raise ValueError("Samples must be between 2 and 120")
    _, datasets = load_dataset()
    fixture = datasets["development"]
    queries = [case["question"] for case in fixture["questions"]]
    measured = {"off": [], "local": []}
    cold = StageCollector()
    with TemporaryDirectory(prefix="rag-telemetry-overhead-") as directory:
        root = Path(directory)
        documents = root / "documents"
        documents.mkdir()
        for name, value in fixture["documents"].items():
            (documents / name).write_text(value, encoding="utf-8")
        settings = replace(experiment_settings(strategy, cache), telemetry_enabled=False)
        started = perf_counter()
        with trace_request(cold, uuid4().hex):
            runtime = _build_benchmark_runtime(settings, root, documents, include_builtin_documents=False)
        cold_build_ms = (perf_counter() - started) * 1000

        def pipeline(**options):
            return RAGPipeline(replace(runtime.settings, **options), runtime.retriever, runtime.backend, runtime.critic)

        local_dir = root / "traces"
        retention = samples + 10
        arms = {
            "off": runtime.pipeline,
            "local": pipeline(telemetry_enabled=True, telemetry_dir=local_dir, telemetry_retention=retention),
        }
        _, first_request_ms = _timed(arms["off"], queries[0])
        warmup_id = arms["local"].run(queries[0]).run_id
        concurrent = {}
        for index in range(samples):
            observed = {}
            order = ("off", "local") if index % 2 == 0 else ("local", "off")
            for arm in order:
                result, elapsed = _timed(arms[arm], queries[index % len(queries)])
                measured[arm].append(elapsed)
                observed[arm] = _signature(result)
            if observed["off"] != observed["local"]:
                raise RuntimeError("Telemetry changed the answer, citations, or routing")

        def collect(exclude: set[str], only: set[str] | None = None):
            stages = StageCollector()
            for path in sorted(local_dir.glob("trace-*.json")):
                events = tuple(Event(**raw) for raw in json.loads(path.read_bytes())["events"])
                run_id = events[0].run_id
                if run_id not in exclude and (only is None or run_id in only):
                    stages.export(events)
            return stages.summary()

        warm_stages = collect({warmup_id})
        if settings.embedding_backend == "sentence_transformers" or settings.reranker_enabled:
            with ThreadPoolExecutor(max_workers=4) as pool:
                values = list(pool.map(lambda query: _timed(arms["local"], query), queries))
            concurrent = {
                "parallel_callers": 4, "latency_ms": latency([elapsed for _, elapsed in values]),
                "failures": sum(result.error is not None for result, _ in values),
                "stage_metrics": collect(set(), {result.run_id for result, _ in values}),
            }
            tight = pipeline(telemetry_enabled=True, telemetry_dir=local_dir, telemetry_retention=retention,
                             request_deadline_seconds=0.001)
            result, elapsed = _timed(tight, queries[0])
            concurrent["deadline_probe"] = {
                "configured_ms": 1.0, "observed_ms": elapsed, "outcome": result.status,
                "fallback_reason": result.fallback_reason, "failure_code": result.failure_code,
                "model_calls": result.model_calls, "stage_metrics": collect(set(), {result.run_id}),
            }

    summary = {arm: latency(values) for arm, values in measured.items()}
    p50_ratio = (summary["local"]["p50"] / summary["off"]["p50"] - 1) * 100
    return {
        "schema_version": 1, "strategy": strategy, "environment": environment(settings),
        "measurement": {
            "warm_samples_per_arm": samples, "workload_queries": len(queries),
            "order": "alternated within pairs", "local_export": "atomic JSON and retention scan included",
            "cold": "fresh command; runtime build and first request timed separately",
        },
        "warm_request_ms": summary,
        "paired_overhead_ms": latency([on - off for on, off in zip(measured["local"], measured["off"], strict=True)]),
        "p50_relative_overhead_percent": p50_ratio,
        "cold_runtime_build_ms": cold_build_ms, "first_request_after_build_ms": first_request_ms,
        "cold_build_stages": cold.summary(), "warm_local_stages": warm_stages, "concurrency_probe": concurrent,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default="hashing_hybrid")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--model-cache-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    result = measure(args.strategy, args.samples, args.model_cache_dir)
    print(write_report(args.output_dir, f"overhead-{args.strategy}-{uuid4().hex}.json", result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
