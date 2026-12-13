"""Run a controlled same-graph evaluation over an isolated corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from time import perf_counter

from .benchmark_fixtures import SCENARIOS, ControlledScenario
from .config import PROJECT_ROOT, RETRIEVAL_MODES, Settings
from .critic import Critic
from .evaluation import METRIC_DEFINITIONS, MODES, summarize_benchmark
from .models import Chunk, PipelineResult
from .pipeline import RAGPipeline
from .retriever import Retriever
from .runtime import Runtime, build_runtime
from .telemetry import Exporter


DATASETS = PROJECT_ROOT / "eval" / "datasets" / "phase1"
SPLITS = ("development", "holdout", "controlled")


def validate_question_splits(splits: dict[str, list[dict]]) -> None:
    families: dict[str, str] = {}
    question_ids: set[str] = set()
    question_texts: set[str] = set()
    for split, questions in splits.items():
        for question in questions:
            question_id = question["id"]
            family = question.get("family_id")
            if not isinstance(family, str) or not family.strip():
                raise ValueError(f"Missing question family for {question_id}")
            normalized_family = family.strip().casefold()
            if families.setdefault(normalized_family, split) != split:
                raise ValueError(f"Question family {family!r} appears in multiple splits")
            normalized_question = " ".join(question["question"].split()).casefold()
            if question_id in question_ids or normalized_question in question_texts:
                raise ValueError(f"Duplicate question ID or text for {question_id}")
            question_ids.add(question_id)
            question_texts.add(normalized_question)


def _read_questions(path: Path, split: str | None) -> tuple[list[dict], str]:
    raw = path.read_bytes()
    if split:
        datasets = {name: json.loads((DATASETS / f"{name}.json").read_bytes()) for name in SPLITS}
        if any(name != data["split"] for name, data in datasets.items()):
            raise ValueError("Dataset split labels do not match their filenames")
        validate_question_splits({name: data["questions"] for name, data in datasets.items()})
    return json.loads(raw)["questions"], hashlib.sha256(raw).hexdigest()


def _result(pipeline: RAGPipeline, question: str) -> dict:
    started = perf_counter()
    result = pipeline.run(question)
    latency_ms = round((perf_counter() - started) * 1000, 3)
    return result_record(result, latency_ms)


def result_record(result: PipelineResult, latency_ms: float) -> dict:
    return {
        "answer": result.answer,
        "status": result.status,
        "fallback_reason": result.fallback_reason,
        "attempts": result.attempts,
        "sources": [
            {"source": source.source, "chunk_id": source.chunk_id} for source in result.sources
        ],
        "citation_ids": [citation.chunk_id for citation in result.citations],
        "claims": [asdict(claim) for claim in result.claims] if result.grounded else [],
        "retrievals": [
            [chunk["chunk_id"] for chunk in attempt["retrieved_chunks"]]
            for attempt in result.attempt_trace
        ],
        "latency_ms": latency_ms,
        "model_calls": result.model_calls,
        "recovery_eligible": result.recovery_eligible,
        "failure_code": result.failure_code,
        "snapshot_version": result.snapshot_version,
        "retrieval_mode": result.retrieval_mode,
    }


def _pipelines(
    runtime: Runtime, fixture: ControlledScenario | None = None, *,
    retriever: Retriever | None = None,
    telemetry_exporters: dict[str, Exporter] | None = None,
) -> dict:
    active_retriever = fixture if fixture is not None else (
        runtime.retriever if retriever is None else retriever
    )
    backend = fixture if fixture is not None else runtime.backend
    critic = Critic(fixture) if fixture is not None else runtime.critic
    exporters = telemetry_exporters or {}
    return {
        "single_pass": RAGPipeline(
            replace(runtime.settings, max_attempts=1), active_retriever, backend, critic,
            telemetry_exporter=exporters.get("single_pass"),
        ),
        "self_healing": RAGPipeline(runtime.settings, active_retriever, backend, critic,
                                    telemetry_exporter=exporters.get("self_healing")),
    }


def _evaluate(
    runtime: Runtime, questions: list[dict], chunks: list[Chunk], *,
    retriever: Retriever | None = None,
) -> list[dict]:
    passages: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        passages.setdefault(chunk.source, []).append(chunk)

    pipelines = _pipelines(runtime, retriever=retriever)
    records = []
    for question in questions:
        gold = []
        for label in question.get("expected_passages", []):
            matches = passages.get(label, [])
            if len(matches) != 1:
                raise ValueError(f"Gold passage {label!r} must map to exactly one indexed chunk")
            gold.append(matches[0])

        selected = pipelines
        scenario = question.get("scenario")
        if scenario:
            if scenario not in SCENARIOS:
                raise ValueError(f"Unknown controlled scenario: {scenario}")
            if scenario == "miss_then_recover" and len(gold) != 1:
                raise ValueError("The controlled recovery fixture requires exactly one gold passage")
            # Use a corpus passage distinct from all labeled evidence for this case.
            distractor = next(chunk for chunk in chunks if chunk not in gold)
            selected = _pipelines(
                runtime, ControlledScenario(scenario, distractor, gold[0] if gold else None)
            )

        records.append({
            **question,
            "expected_passage_ids": [chunk.id for chunk in gold],
            **{mode: _result(selected[mode], question["question"]) for mode in MODES},
        })
    return records


def _build_benchmark_runtime(
    settings: Settings, root: Path, documents: Path, *, include_builtin_documents: bool,
) -> Runtime:
    settings = replace(
        settings, data_dir=root, documents_dir=documents,
        index_path=root / "faiss_index.bin", chunks_path=root / "chunks.json",
        corpus_id="benchmark", corpus_storage_dir=root / "corpora",
        snapshot_storage_dir=root / "snapshots",
    )
    runtime = build_runtime(
        settings, force_rebuild=True, include_builtin_documents=include_builtin_documents,
    )
    if any(result.status == "rejected" for result in runtime.ingestion_results):
        raise RuntimeError("A benchmark document failed validation")
    return runtime


def _run(settings: Settings, questions: list[dict], *, split: str | None) -> tuple:
    with tempfile.TemporaryDirectory(prefix="self-healing-rag-eval-") as directory:
        root = Path(directory)
        documents = root / "documents"
        documents.mkdir()
        if split:
            for path in sorted((DATASETS / "corpus").glob("*.md")):
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"Invalid synthetic corpus document: {path.name}")
                shutil.copyfile(path, documents / path.name)
        runtime = _build_benchmark_runtime(
            settings, root, documents, include_builtin_documents=split is None,
        )
        snapshot = runtime.retriever.snapshot
        assert snapshot is not None
        chunks = list(snapshot.chunks)
        corpus = {
            "documents": sorted({chunk.source for chunk in chunks}),
            "chunk_fingerprint_sha256": snapshot.fingerprint,
            "chunks": len(chunks),
            "embedder": runtime.retriever.embedding_model_name,
        }
        return _evaluate(runtime, questions, chunks), corpus


def _display(metric: dict) -> str:
    if metric["value"] is None:
        return "Unavailable (n=0)"
    unit = metric["unit"]
    suffix = "%" if unit == "%" else f" {unit}" if unit in {"ms", "attempts", "calls"} else ""
    return f"{metric['value']:g}{suffix} (n={metric['denominator']})"


def _markdown(report: dict) -> str:
    lines = [
        "# Controlled RAG evaluation",
        "",
        f"**{report['mode_label']}**",
        "",
        f"Dataset: `{report['dataset']}`. Questions: {len(report['records'])}. "
        f"Retrieval cutoff: {report['config']['eval_k']}.",
        "",
        "Both arms use the same graph and final-answer contract. Only the attempt limit differs.",
        "",
        "| Metric | One attempt | Recovery enabled |",
        "|---|---:|---:|",
    ]
    for name in METRIC_DEFINITIONS:
        baseline, recovery = (_display(report["metrics"][mode][name]) for mode in MODES)
        lines.append(f"| {name.replace('_', ' ').capitalize()} | {baseline} | {recovery} |")

    lines.extend(["", "## Metric definitions", ""])
    lines.extend(f"- **{name}** — {definition}" for name, definition in METRIC_DEFINITIONS.items())
    lines.extend([
        "",
        "## Outcomes",
        "",
        "| Case | Tags | One attempt | Recovery enabled | Searches in recovery |",
        "|---|---|---|---|---:|",
    ])
    for row in report["records"]:
        one, recovery = (row[mode] for mode in MODES)
        lines.append(
            f"| {row['id']} | {', '.join(row.get('tags', []))} | "
            f"{one['fallback_reason'] or one['status']} | "
            f"{recovery['fallback_reason'] or recovery['status']} | "
            f"{len(recovery['retrievals'])} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare one and multiple attempts in one graph.")
    parser.add_argument("--mode", choices=("stub", "llm"), default="stub")
    dataset = parser.add_mutually_exclusive_group()
    dataset.add_argument("--questions", type=Path, help="Legacy-format questions for built-in docs.")
    dataset.add_argument("--split", choices=SPLITS, help="Use a bundled Phase 1 dataset.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--eval-k", type=int, default=5)
    parser.add_argument("--recovery-attempts", type=int, default=3)
    parser.add_argument("--retrieval-mode", choices=RETRIEVAL_MODES)
    parser.add_argument("--embedding-backend", choices=("hashing", "sentence_transformers"))
    parser.add_argument("--rerank", action="store_true", help="Enable cached local reranking.")
    parser.add_argument("--model-cache-dir", type=Path)
    args = parser.parse_args(argv)
    if min(args.top_k, args.eval_k) < 1 or args.recovery_attempts < 2:
        parser.error("top-k and eval-k must be positive and recovery-attempts must be at least 2")
    if args.mode == "llm" and args.split == "controlled":
        parser.error("The controlled split requires stub mode")

    path = args.questions or (
        DATASETS / f"{args.split}.json" if args.split else PROJECT_ROOT / "eval" / "questions.json"
    )
    output = args.output_dir or PROJECT_ROOT / "eval" / ".runtime" / (args.split or "graph")
    json_path = output / f"{args.mode}_results.json"
    markdown_path = output / f"{args.mode}_results.md"
    if json_path.exists() or markdown_path.exists():
        parser.error("A benchmark report already exists. Choose a new --output-dir.")

    context = nullcontext()
    if args.mode == "stub":
        # Disable implicit graph tracing as well as avoiding dotenv and hosted backends.
        from langsmith import tracing_context

        settings = Settings(llm_provider="stub", embedding_backend="hashing")
        context = tracing_context(enabled=False)
        label = "Offline stub, deterministic hashing, heuristic critic"
    else:
        settings = Settings.from_env()
        if settings.llm_provider == "stub":
            parser.error("LLM mode requires a configured OpenAI or Anthropic provider")
        label = "Hosted LLM with model-based critique"
    settings = replace(
        settings, top_k=args.top_k, max_top_k=2 * args.top_k, max_attempts=args.recovery_attempts,
        retrieval_mode=args.retrieval_mode or settings.retrieval_mode,
        embedding_backend=args.embedding_backend or settings.embedding_backend,
        reranker_enabled=args.rerank or settings.reranker_enabled,
        model_cache_dir=args.model_cache_dir or settings.model_root,
    )
    questions, dataset_hash = _read_questions(path, args.split)
    if any(question.get("scenario") for question in questions) and args.split != "controlled":
        parser.error("Controlled fault scenarios are available only in --split controlled")

    with context:
        records, corpus = _run(settings, questions, split=args.split)
    if args.mode == "stub" and (corpus["embedder"] != "hashing-512" or settings.reranker_enabled):
        label = "Offline stub answers with cached local retrieval models"
    if args.split == "controlled":
        label += " with injected fault and retrieval fixtures"
    report = {
        "schema_version": 1,
        "mode": args.mode,
        "mode_label": label,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": path.name,
        "dataset_sha256": dataset_hash,
        "split": args.split,
        "corpus": corpus,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: metadata.version(name) for name in ("langgraph", "faiss-cpu", "numpy", "PyPDF2")
            },
        },
        "config": {
            "provider": settings.llm_provider,
            "retrieval_mode": settings.retrieval_mode,
            "reranker_enabled": settings.reranker_enabled,
            "top_k": settings.top_k,
            "eval_k": args.eval_k,
            "max_attempts": {"single_pass": 1, "self_healing": args.recovery_attempts},
        },
        "metric_definitions": METRIC_DEFINITIONS,
        "metrics": {mode: summarize_benchmark(records, mode, args.eval_k) for mode in MODES},
        "records": records,
    }
    output.mkdir(parents=True, exist_ok=True)
    markdown = _markdown(report)
    with json_path.open("x", encoding="utf-8") as result_file:
        result_file.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with markdown_path.open("x", encoding="utf-8") as report_file:
        report_file.write(markdown)
    print(markdown)
    print(f"JSON results: {json_path}")
    print(f"Markdown results: {markdown_path}")
    return 0
