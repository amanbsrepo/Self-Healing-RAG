"""Run the seven-arm offline neural retrieval ablation on the frozen corpus."""
from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict, replace
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from langsmith import tracing_context

from .benchmark import _build_benchmark_runtime, _evaluate
from .config import Settings
from .evaluation import METRIC_DEFINITIONS, MODES, summarize_benchmark
from .index_store import CHUNKS_FILE, INDEX_FILE
from .local_models import load_model, model_worker_peak_rss
from .model_artifacts import ARTIFACTS, MODEL_CACHE, cached_path
from .retrieval_benchmark import CUTOFFS, SPLITS, load_challenge
from .retrieval_evaluation import RETRIEVAL_DEFINITIONS, retrieval_metrics


STRATEGIES = {
    "hashing_vector": ("hashing", "vector", False),
    "bm25": ("hashing", "bm25", False),
    "hashing_hybrid": ("hashing", "hybrid", False),
    "neural_vector": ("sentence_transformers", "vector", False),
    "neural_hybrid": ("sentence_transformers", "hybrid", False),
    "neural_hybrid_reranked": ("sentence_transformers", "hybrid", True),
    "bm25_reranked": ("hashing", "bm25", True),
}


def latency(samples: list[float | None]) -> dict:
    values = sorted(sample for sample in samples if sample is not None)
    if not values:
        return {"mean": None, "p50": None, "p95": None, "n": 0}
    return {
        "mean": round(mean(values), 6), "p50": round(values[ceil(len(values) * .50) - 1], 6),
        "p95": round(values[ceil(len(values) * .95) - 1], 6), "n": len(values),
    }


def _peak_rss() -> int | None:
    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        return None
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def _ranking(view, case: dict) -> tuple[dict, dict]:
    started = perf_counter()
    profile = view.profile(case["question"], max(CUTOFFS))
    search_ms = (perf_counter() - started) * 1000
    ranked = {
        "id": case["id"], "expected_passage_ids": case["expected_passage_ids"],
        "ranking": [hit.id for hit in profile.hits],
        "candidate_ranking": [hit.id for hit in profile.pre_rerank or profile.hits],
        "sources": [hit.chunk.source for hit in profile.hits],
        "provenance": [asdict(hit.provenance) for hit in profile.hits],
    }
    return ranked, {
        "embedding_ms": profile.embedding_ms, "vector_ms": profile.vector_ms,
        "bm25_ms": profile.bm25_ms, "fusion_ms": profile.fusion_ms,
        "cross_encoder_ms": profile.rerank_ms, "search_ms": search_ms,
    }


def _measure_strategy(runtime, view, questions: list[dict], repetitions: int) -> dict:
    chunks = list(view.snapshot.chunks)
    # Warm the first query using the same graph and ranker that will be measured.
    _evaluate(runtime, questions[:1], chunks, retriever=view)
    runs = [_evaluate(runtime, questions, chunks, retriever=view) for _ in range(repetitions)]
    records = runs[0]
    first_ranking = []
    timings = []
    for repetition in range(repetitions):
        measured = [_ranking(view, case) for case in records]
        rankings = [ranked for ranked, _ in measured]
        if repetition == 0:
            first_ranking = rankings
        elif rankings != first_ranking:
            raise RuntimeError("A warm repeat changed retrieval rankings or scores")
        timings.extend(timing for _, timing in measured)
    candidate_rows = [dict(row, ranking=row["candidate_ranking"]) for row in first_ranking]
    return {
        "retrieval_final": retrieval_metrics(first_ranking),
        "retrieval_candidates": retrieval_metrics(candidate_rows),
        "warm_retrieval_latency_ms": {key: latency([row[key] for row in timings]) for key in timings[0]},
        "end_to_end": {arm: summarize_benchmark(records, arm, runtime.settings.top_k) for arm in MODES},
        "warm_end_to_end_latency_ms": {
            arm: latency([row[arm]["latency_ms"] for run in runs for row in run]) for arm in MODES
        },
        "rankings": first_ranking,
        "end_to_end_records": records,
    }


def benchmark(split: str, cache: Path, repetitions: int) -> dict:
    corpus, splits, freeze = load_challenge()
    questions = splits[split]
    settings = Settings(
        llm_provider="stub", embedding_backend="hashing", retrieval_mode="hybrid",
        reranker_enabled=True, max_top_k=max(CUTOFFS), retrieval_candidate_k=max(CUTOFFS),
        rerank_candidate_k=max(CUTOFFS), model_cache_dir=cache, model_device="cpu",
    )
    memory_before = _peak_rss()
    with TemporaryDirectory(prefix="rag-neural-eval-") as directory, tracing_context(enabled=False):
        root = Path(directory)
        documents = root / "documents"
        documents.mkdir()
        for name, text in sorted(corpus.items()):
            (documents / name).write_text(text, encoding="utf-8")
        runtimes = {}
        indexes = {}
        for backend in ("hashing", "sentence_transformers"):
            started = perf_counter()
            runtime = _build_benchmark_runtime(
                replace(settings, embedding_backend=backend), root / backend, documents,
                include_builtin_documents=False,
            )
            elapsed = (perf_counter() - started) * 1000
            active = runtime.retriever.active
            assert active is not None and active.lexical is not None
            indexes[backend] = {
                "runtime_build_ms": elapsed, "vector_build_ms": active.vector_build_ms,
                "bm25_build_ms": active.lexical_build_ms,
                "bm25_estimated_python_bytes": active.lexical.estimated_bytes(),
                "faiss_binary_bytes": (active.snapshot.path / INDEX_FILE).stat().st_size,
                "chunk_metadata_bytes": (active.snapshot.path / CHUNKS_FILE).stat().st_size,
                "snapshot_fingerprint": active.snapshot.fingerprint, "dimension": active.snapshot.index.d,
            }
            runtimes[backend] = runtime
        one, two = (runtime.retriever.snapshot for runtime in runtimes.values())
        assert one is not None and two is not None
        if one.chunks != two.chunks or one.fingerprint != two.fingerprint or len(one.chunks) != len(corpus):
            raise RuntimeError("Ablation arms must use identical passage IDs and text")
        model_info = {}
        for role, artifact in ARTIFACTS.items():
            loaded = load_model(role, artifact, cache, "cpu")
            path = cached_path(artifact, cache, verify=False)
            model_info[role] = {
                "model": artifact.model_id, "revision": artifact.revision,
                "cold_load_ms": loaded.load_ms, "max_tokens": artifact.max_length,
                "artifact_bytes": sum((path / name).stat().st_size for name in artifact.files),
            }
        values = {}
        for name, (backend, mode, rerank) in STRATEGIES.items():
            runtime = runtimes[backend]
            view = runtime.retriever.pin(mode, rerank=rerank)
            values[name] = _measure_strategy(runtime, view, questions, repetitions)
        for original, ranked in (
            ("neural_hybrid", "neural_hybrid_reranked"), ("bm25", "bm25_reranked"),
        ):
            for baseline, reranked in zip(values[original]["rankings"], values[ranked]["rankings"]):
                if baseline["ranking"] != reranked["candidate_ranking"]:
                    raise RuntimeError("Reranking changed the pre-rerank candidate set")
    return {
        "schema_version": 1, "split": split, "dataset": freeze,
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(), "device": "cpu",
            "packages": {name: version(name) for name in
                         ("torch", "transformers", "sentence-transformers", "faiss-cpu")},
        },
        "measurement": {
            "timed_repetitions_per_query": repetitions, "warmup_queries_per_arm": 1,
            "percentile": "nearest rank", "cold": "fresh process; cached artifact verification and model loading",
            "peak_rss_summary": "separate high watermarks for the retrieval process and local model worker",
        },
        "config": {"queries": len(questions), "passages": len(corpus), "top_k": settings.top_k,
                   "max_top_k": settings.max_top_k, "rerank_k": settings.rerank_candidate_k,
                   "embedding_batch_size": settings.embedding_batch_size,
                   "rerank_batch_size": settings.rerank_batch_size},
        "models": model_info, "indexes": indexes,
        "memory": {"initial_host_peak_rss_bytes": memory_before, "host_peak_rss_bytes": _peak_rss(),
                   "worker_peak_rss_bytes": model_worker_peak_rss()},
        "metrics_definitions": {"retrieval": RETRIEVAL_DEFINITIONS, "end_to_end": METRIC_DEFINITIONS},
        "strategies": values,
    }


def _value(value: float | None) -> str:
    return f"{value:.5g}" if value is not None else "Unavailable"


def markdown(report: dict) -> str:
    rows = [f"# Phase 4 ablation · {report['split']}", "",
            "Stub generation with locally cached CPU models. A fresh process records model cold loading. "
            "Warm latency pools repeated runs after one warmup query per arm.", "",
            "| Strategy | Candidate Recall@5 | Final Recall@1 | @3 | @5 | @10 | @20 | "
            "MRR@20 | nDCG@5 | nDCG@10 | Precision@5 | Duplicate rate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in report["strategies"].items():
        final = result["retrieval_final"]
        values = [result["retrieval_candidates"]["recall@5"]["value"], *(
            final[key]["value"] for key in (*[f"recall@{k}" for k in CUTOFFS],
                                           "mrr@20", "ndcg@5", "ndcg@10", "precision@5",
                                           "duplicate_result_rate")
        )]
        rows.append(f"| {name} | {' | '.join(map(_value, values))} |")
    rows.extend(["", "## Warm latency in milliseconds", "",
                 "| Strategy | Embedding p50 / p95 | Cross-encoder p50 / p95 | Search p50 / p95 | "
                 "Recovery p50 / p95 |", "|---|---:|---:|---:|---:|"])
    for name, result in report["strategies"].items():
        measures = result["warm_retrieval_latency_ms"]
        values = [measures[key] for key in ("embedding_ms", "cross_encoder_ms", "search_ms")]
        values.append(result["warm_end_to_end_latency_ms"]["self_healing"])
        stats = " | ".join(f"{_value(value['p50'])} / {_value(value['p95'])}"
                           if value["n"] else "Unavailable" for value in values)
        rows.append(f"| {name} | {stats} |")
    rows.extend(["", "## End-to-end with recovery", "",
                 "| Strategy | Authored answer-key agreement % | Citation precision % | Citation recall % | "
                 "Out-of-scope refusal % | Ambiguous abstention % | Recovery % | Mean attempts |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for name, result in report["strategies"].items():
        metrics = result["end_to_end"]["self_healing"]
        keys = ("answer_correctness", "citation_precision", "citation_recall",
                "out_of_scope_refusal_rate", "expected_abstention_rate",
                "recovery_success_rate", "mean_retrieval_attempts")
        values = " | ".join(_value(metrics[key]["value"]) for key in keys)
        rows.append(f"| {name} | {values} |")
    rows.extend(["", "Cold model load times, model sizes, index build metrics, memory, both graph arms, "
                 "and per-query ranks appear in the paired JSON report."])
    return "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-cache-dir", type=Path, default=MODEL_CACHE)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if not 2 <= args.repeats <= 10:
        parser.error("--repeats must be between 2 and 10")
    paths = [args.output_dir / name for name in ("ablation_results.json", "ablation_results.md")]
    if any(path.exists() for path in paths):
        parser.error("An ablation report already exists. Choose a new output directory.")
    report = benchmark(args.split, args.model_cache_dir, args.repeats)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, text in zip(paths, (json.dumps(report, indent=2) + "\n", markdown(report))):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
