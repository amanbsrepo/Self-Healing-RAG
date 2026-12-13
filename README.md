# Self-Healing Agentic RAG

An offline-first retrieval-augmented generation system with bounded
LangGraph workflows, hybrid search, verified citations, and a local
FastAPI and Docker service.

A retrieval system can find a relevant passage and still miss half of a
compound question. This project separates evidence retrieval, claim checking,
and recovery. It can gather evidence per sub-question, publish supported
claims with citations, or abstain within a shared request budget.

## What it does

- **Direct and agentic RAG.** The direct graph retrieves, generates, verifies,
  and retries. The opt-in agentic graph routes queries, decomposes supported
  compound questions, and synthesizes evidence across task-specific searches.
- **Hybrid retrieval.** BM25 and native FAISS candidates are fused by reciprocal
  rank fusion. The lightweight encoder uses hashing. Pinned, cached Hugging
  Face embeddings and a cross-encoder are available for local CPU inference.
- **Grounded answers and bounded recovery.** Evidence-span checks verify
  citations before publication. Missing evidence can trigger a bounded
  retry. Terminal failures return `I don't have enough information.`
- **Scoped ingestion and snapshots.** Validated documents are indexed into
  versioned snapshots. Each request pins a snapshot, and session-owned uploads
  stay within their corpus.
- **Local interfaces and diagnostics.** Use the CLI, Streamlit, or FastAPI with
  offline Swagger UI. Optional redacted telemetry records timing and outcomes.
  Hosted adapters and LangSmith have mock coverage.

## Architecture

```mermaid
flowchart LR
    Input["CLI · Streamlit · FastAPI"] --> Route["Validate, pin snapshot, route"]
    Route -->|Direct| Search["BM25 · FAISS · RRF · optional rerank"]
    Route -->|Agentic| Plan["Plan tasks and select retrieval tools"]
    Plan -->|Search per task| Search
    Search --> Answer["Generate or synthesize"]
    Answer --> Verify["Check claims, evidence spans, and task coverage"]
    Verify -->|Supported| Publish["Answer with citations"]
    Verify -->|Recoverable| Search
    Verify -->|Terminal| Abstain["Safe fallback"]
```

**Stack:** Python · LangGraph · FAISS · BM25/RRF · Hugging Face Sentence
Transformers and MiniLM · FastAPI/Pydantic · Streamlit · Docker · pytest · Ruff.
[Architecture, storage, and model setup](docs/architecture.md)

## Quickstart

Use Python 3.11. On the tested macOS ARM64 environment, activate the project
`.venv` or create it if needed:

```bash
python3.11 -m venv .venv  # For a fresh checkout
source .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-offline.lock
python -m pip install --no-deps --no-build-isolation -e .
```

See the [deployment guide](docs/deployment.md) for Linux dependency locks.

### CLI and Streamlit

Start with the isolated synthetic corpus and offline environment from
[the demo walkthrough](docs/demo.md). Then run:

```bash
python main.py --workflow direct "When does the Marlin depot close?"
python main.py --workflow agentic "When does the Marlin depot close and what handle does the Onyx valve use?"
streamlit run app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

For the Streamlit compound example, upload only the two synthetic files from
the walkthrough and rebuild that session's index.

### FastAPI and Docker

```bash
python -m pip install --only-binary=:all: -r requirements-api.lock
python -m self_healing_rag.api.main
```

Open [Swagger UI](http://127.0.0.1:8000/docs). The default API uses the built-in
demo corpus and stub generation. For the loopback Docker service with a
persistent data volume:

```bash
docker compose --env-file /dev/null up --build
```

The [deployment guide](docs/deployment.md) covers query examples, authentication,
ingestion, volumes, and service limits.

## Verification and results

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/test_offline.py -q -m 'not real_models'
RAG_RUN_REAL_MODELS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/test_offline.py -q -m real_models
python -m ruff check --no-cache .
python -m pip check
```

Install the API additions for HTTP tests, and verify the optional local cache
before the real-model tests. Phase 9A passed **232 tests**, including **8
cached-model integration tests**, and the local Linux ARM64 container smoke
test. The GitHub Actions workflow is configured and awaits a hosted run.

| Frozen synthetic result | Measured outcome |
| --- | --- |
| Retrieval, 68 passages and 12 queries | nDCG@5 of **0.738** for hashing vector, **0.963** for BM25, and **1.000** for neural hybrid |
| Neural hybrid with cross-encoder reranking | nDCG@5 fell to **0.955**, while warm retrieval p95 rose from **5.38 to 69.94 ms** |
| Synthesis, 13 frozen queries | Multi-document completeness rose from **0/4** with direct RAG to **4/4** with the agentic workflow |
| Local API, eight concurrent clients | Hashing direct accepted **48/48** requests. Neural-hybrid agentic accepted **6/48** with four admission slots. |

[Benchmark definitions, citation metrics, and reproduction commands](docs/benchmarks.md)

## Limitations and next steps

The evaluations use small synthetic corpora and deterministic stub generation.
Exact evidence matching can reject valid paraphrases, and current planning
handles explicit requirements in bounded workflows.
Neural inference shares a serialized local worker. The deployment has local
CPU validation. Hosted generation, live LangSmith, remote CI, and production
capacity remain pending verification.

Future evaluation can expand the relevance and citation fixtures, test
paraphrase-aware grounding, and measure worker scheduling under concurrency.
A [controlled hosted smoke plan](docs/hosted-verification.md) is prepared for
a separately authorized run.

## Project layout

```text
self_healing_rag/  Core RAG, specialist workflows, telemetry, and API
tests/            Offline regression and cached-model integration tests
eval/datasets/    Frozen synthetic corpora and evaluation cases
eval/baseline/    Archived offline benchmarks
docs/             Architecture, benchmarks, demo, deployment, and release notes
scripts/          Offline test runner, container smoke test, Swagger asset tooling
data/             Local documents, snapshots, and model cache
```

Keep local data and generated reports out of publication. See the
[feature inventory](docs/feature-inventory.md), [release checklist](docs/release-checklist.md),
and [portfolio summary](docs/portfolio.md).
