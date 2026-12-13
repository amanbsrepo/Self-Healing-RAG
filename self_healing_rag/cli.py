from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from .config import RETRIEVAL_MODES, Settings
from .logger import configure_logging
from .model_artifacts import ModelCacheError
from .runtime import build_runtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the self-healing RAG pipeline.")
    parser.add_argument("query", nargs="*", help="Question to ask. Defaults to stdin.")
    parser.add_argument("--verbose", action="store_true", help="Show the redacted run trace.")
    parser.add_argument("--retrieval-mode", choices=RETRIEVAL_MODES, help="Override RETRIEVAL_MODE.")
    parser.add_argument("--workflow", choices=("direct", "routed", "agentic"), help="Override RAG_WORKFLOW.")
    args = parser.parse_args(argv)
    configure_logging()

    query = " ".join(args.query)
    if not query.strip():
        query = input("Question: ")
    if not query.strip():
        print("A non-empty question is required.", file=sys.stderr)
        return 2

    try:
        options = {}
        if args.retrieval_mode:
            options["retrieval_mode"] = args.retrieval_mode
        if args.workflow:
            options["rag_workflow"] = args.workflow
        settings = replace(Settings.from_env(), **options) if options else None
        result = build_runtime(settings).pipeline.run(query)
    except ModelCacheError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except Exception:
        print("The pipeline could not be started or completed.", file=sys.stderr)
        return 1

    print(f"\nAnswer:\n{result.answer}\n\nStatus: {result.status}")
    print(f"Attempts: {result.attempts}\nGrounded: {result.grounded}\nFallback: {result.fallback}")
    print(f"Run ID: {result.run_id}")
    print(f"Retrieval: {result.retrieval_mode}")
    if result.reranker_enabled:
        print("Reranking: enabled")
        if result.error:
            print(result.error, file=sys.stderr)
    elif result.failure_code == "local_embedding_unavailable" and result.error:
        print(result.error, file=sys.stderr)
    if result.fallback_reason:
        print(f"Fallback reason: {result.fallback_reason}")
    if result.agency:
        print(f"Workflow: {result.agency.workflow} · Route: {result.agency.category}")
        if result.agency.clarification:
            print(result.agency.clarification)
    if result.sources:
        print("\nSources:")
        for source in result.sources:
            print(f"- [{source.chunk_id}] {source.source}: {source.snippet}")
    if args.verbose:
        print("\nTrace:")
        print(json.dumps(result.trace, indent=2, default=str))
        print("\nAttempt trace:")
        print(json.dumps(result.attempt_trace, indent=2, default=str))
    return 0
