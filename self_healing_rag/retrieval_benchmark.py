"""Compare vector, BM25, and hybrid retrieval on a frozen synthetic challenge."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from dataclasses import asdict
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

from langsmith import tracing_context

from .benchmark import _build_benchmark_runtime, _evaluate, validate_question_splits
from .config import PROJECT_ROOT, RETRIEVAL_MODES, Settings
from .evaluation import METRIC_DEFINITIONS, MODES, summarize_benchmark
from .index_store import CHUNKS_FILE, INDEX_FILE
from .retrieval_evaluation import RETRIEVAL_DEFINITIONS, retrieval_metrics


DATASET = PROJECT_ROOT / "eval" / "datasets" / "retrieval_v1"
SPLITS = ("development", "evaluation")
CUTOFFS = (1, 3, 5, 10, 20)


def load_challenge(directory: Path = DATASET) -> tuple[dict, dict, dict]:
    freeze = json.loads((directory / "freeze.json").read_bytes())
    expected = {"corpus.json", *(f"{split}.json" for split in SPLITS)}
    if freeze.get("version") != "retrieval_v1" or set(freeze["files"]) != expected:
        raise ValueError("Invalid retrieval dataset freeze manifest")
    contents = {}
    for name, digest in freeze["files"].items():
        data = (directory / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Frozen retrieval dataset file changed: {name}")
        contents[name] = json.loads(data)
    questions = {}
    for split in SPLITS:
        data = contents[f"{split}.json"]
        if data["split"] != split:
            raise ValueError("Retrieval split label does not match its filename")
        questions[split] = data["questions"]
    validate_question_splits(questions)
    corpus = contents["corpus.json"]
    if not corpus or any(
        not re.fullmatch(r"[a-z0-9-]+\.md", name) or not isinstance(text, str) or not text.strip()
        for name, text in corpus.items()
    ):
        raise ValueError("Invalid synthetic corpus")
    if any(
        not set(row["expected_passages"]) <= set(corpus)
        or bool(row["expected_passages"]) != (row["scope"] == "in_scope")
        for rows in questions.values() for row in rows
    ):
        raise ValueError("Invalid passage relevance labels")
    return corpus, questions, freeze


def _latency(values: list[float | None]) -> dict:
    observed = sorted(value for value in values if value is not None)
    return {
        "mean": round(mean(observed), 6) if observed else None,
        "p95": round(observed[ceil(len(observed) * 0.95) - 1], 6) if observed else None,
        "n": len(observed),
    }


def _rankings(retriever, records: list[dict]) -> list[dict]:
    rankings = []
    for row in records:
        started = perf_counter()
        profile = retriever.profile(row["question"], max(CUTOFFS))
        total_ms = (perf_counter() - started) * 1000
        rankings.append({
            "id": row["id"], "tags": row["tags"],
            "expected_passage_ids": row["expected_passage_ids"],
            "ranking": [hit.id for hit in profile.hits],
            "sources": [hit.chunk.source for hit in profile.hits],
            "provenance": [asdict(hit.provenance) for hit in profile.hits if hit.provenance],
            "vector_candidates": profile.vector_candidates, "bm25_candidates": profile.bm25_candidates,
            "vector_ms": profile.vector_ms, "bm25_ms": profile.bm25_ms, "fusion_ms": profile.fusion_ms,
            "candidate_ms": (profile.vector_ms or 0) + (profile.bm25_ms or 0),
            "search_ms": total_ms,
        })
    return rankings


def benchmark(split: str) -> dict:
    corpus, splits, freeze = load_challenge()
    # One configuration for both frozen splits. No parameter sweep is performed.
    settings = Settings(
        llm_provider="stub", embedding_backend="hashing", retrieval_mode="hybrid",
        max_top_k=max(CUTOFFS), retrieval_candidate_k=max(CUTOFFS),
    )
    with TemporaryDirectory(prefix="rag-retrieval-eval-") as directory, tracing_context(enabled=False):
        root = Path(directory)
        documents = root / "documents"
        documents.mkdir()
        for name, text in sorted(corpus.items()):
            (documents / name).write_text(text, encoding="utf-8")
        started = perf_counter()
        runtime = _build_benchmark_runtime(settings, root, documents, include_builtin_documents=False)
        build_ms = (perf_counter() - started) * 1000
        active = runtime.retriever.active
        assert active is not None and active.lexical is not None
        snapshot = active.snapshot
        if len(snapshot.chunks) != len(corpus) or {chunk.source for chunk in snapshot.chunks} != set(corpus):
            raise ValueError("The challenge requires one indexed chunk per authored passage")
        report = {
            "schema_version": 1,
            "split": split,
            "environment": {
                "python": platform.python_version(), "platform": platform.platform(),
                "faiss_cpu": version("faiss-cpu"),
            },
            "dataset": freeze,
            "snapshot": {"id": snapshot.snapshot_id, "fingerprint": snapshot.fingerprint},
            "config": {
                "passages": len(snapshot.chunks), "questions": len(splits[split]),
                "embedder": runtime.retriever.embedding_model_name,
                "chunk_size_words": settings.chunk_size_words,
                "chunk_overlap_words": settings.chunk_overlap_words,
                "bm25_k1": settings.bm25_k1, "bm25_b": settings.bm25_b,
                "rrf_rank_constant": settings.rrf_rank_constant,
                "candidate_k": settings.retrieval_candidate_k, "max_top_k": settings.max_top_k,
                "end_to_end_top_k": settings.top_k,
                "end_to_end_attempts": {"single_pass": 1, "self_healing": settings.max_attempts},
            },
            "index": {
                "fixture_runtime_build_ms": round(build_ms, 6),
                "faiss_vector_build_ms": active.vector_build_ms,
                "faiss_binary_bytes": (snapshot.path / INDEX_FILE).stat().st_size,
                "chunk_metadata_bytes": (snapshot.path / CHUNKS_FILE).stat().st_size,
                "bm25_build_ms": active.lexical_build_ms,
                "bm25_estimated_python_bytes": active.lexical.estimated_bytes(),
                "bm25_disk_bytes": 0,
            },
            "retrieval_metric_definitions": RETRIEVAL_DEFINITIONS,
            "end_to_end_metric_definitions": METRIC_DEFINITIONS,
            "strategies": {},
        }
        tags = sorted({tag for row in splits[split] for tag in row["tags"]})
        for mode in RETRIEVAL_MODES:
            retriever = runtime.retriever.pin(mode)
            records = _evaluate(runtime, splits[split], list(snapshot.chunks), retriever=retriever)
            rankings = _rankings(retriever, records)
            report["strategies"][mode] = {
                "retrieval": retrieval_metrics(rankings, CUTOFFS),
                "retrieval_by_tag": {
                    tag: retrieval_metrics([row for row in rankings if tag in row["tags"]], CUTOFFS)
                    for tag in tags
                },
                "retrieval_latency_ms": {
                    key: _latency([row[key] for row in rankings])
                    for key in ("vector_ms", "bm25_ms", "candidate_ms", "fusion_ms", "search_ms")
                },
                "end_to_end": {
                    arm: summarize_benchmark(records, arm, settings.top_k) for arm in MODES
                },
                "rankings": rankings,
                "end_to_end_records": records,
            }
    return report


def _value(value, denominator=None) -> str:
    if value is None:
        return "Unavailable"
    suffix = f" (n={denominator})" if denominator is not None else ""
    return f"{value:.6g}{suffix}"


def markdown(report: dict) -> str:
    strategies = report["strategies"]
    lines = [
        f"# Retrieval challenge · {report['split']}", "",
        f"{report['config']['questions']} queries and {report['config']['passages']} passages. "
        "Vector search uses deterministic hashing embeddings. Answers use the offline extractive stub.",
        "", "## Retrieval only", "",
        "| Metric | Vector | BM25 | Hybrid RRF |", "|---|---:|---:|---:|",
    ]
    for key in strategies["vector"]["retrieval"]:
        values = [_value(value["value"], value["denominator"])
                  for value in (strategies[mode]["retrieval"][key] for mode in RETRIEVAL_MODES)]
        lines.append(f"| {key} | {' | '.join(values)} |")
    lines.extend(["", "## Retrieval latency in milliseconds", "",
                  "| Stage | Vector mean / p95 | BM25 mean / p95 | Hybrid mean / p95 |",
                  "|---|---:|---:|---:|"])
    for key in strategies["vector"]["retrieval_latency_ms"]:
        values = [
            f"{_value(item['mean'])} / {_value(item['p95'])}" if item["n"] else "Unavailable"
            for item in (strategies[mode]["retrieval_latency_ms"][key] for mode in RETRIEVAL_MODES)
        ]
        lines.append(f"| {key} | {' | '.join(values)} |")
    for arm in MODES:
        lines.extend(["", f"## End to end · {arm}", "", "| Metric | Vector | BM25 | Hybrid RRF |",
                      "|---|---:|---:|---:|"])
        for key in strategies["vector"]["end_to_end"][arm]:
            values = [_value(value["value"], value["denominator"])
                      for value in (strategies[mode]["end_to_end"][arm][key] for mode in RETRIEVAL_MODES)]
            lines.append(f"| {key} | {' | '.join(values)} |")
    lines.extend(["", "## Shared index measurements", ""])
    lines.extend(f"- {key.replace('_', ' ')} · {_value(value)}" for key, value in report["index"].items())
    lines.extend(["", "## Retrieval metric definitions", ""])
    lines.extend(f"- **{key}** · {definition}" for key, definition in RETRIEVAL_DEFINITIONS.items())
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    paths = [args.output_dir / name for name in ("retrieval_results.json", "retrieval_results.md")]
    if any(path.exists() for path in paths):
        parser.error("A retrieval report already exists. Choose a new --output-dir.")
    report = benchmark(args.split)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path, text in zip(paths, (json.dumps(report, indent=2) + "\n", markdown(report))):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
