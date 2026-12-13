# Portfolio summary

**Project title:** Self-Healing Agentic RAG

**GitHub description:** Offline-first Agentic RAG with LangGraph, hybrid
retrieval, verified citations, and a locally tested FastAPI and Docker service.

**Stack:** Python, LangGraph, native FAISS, BM25, reciprocal rank fusion,
Hugging Face Sentence Transformers and MiniLM cross-encoder, FastAPI,
Streamlit, Pydantic, Docker, pytest, Ruff, and GitHub Actions configuration.

## Resume bullets

- Built an offline-first LangGraph RAG system with query routing, bounded
  task decomposition, read-only retrieval tools, and citation-backed synthesis.
- Evaluated hashing, BM25, neural hybrid retrieval, and cross-encoder reranking
  on 68 synthetic passages. Neural hybrid reached 1.000 nDCG@5 on the frozen
  split. The reranker increased retrieval p95 from 5.38 to 69.94 ms.
- Improved multi-document completeness from 0/4 to 4/4 and citation recall
  from 6/18 to 12/18 on a matched 13-query synthetic evaluation.
- Packaged a FastAPI service in a non-root Linux ARM64 Docker image. Verified
  health, readiness, a grounded query, and snapshot persistence across restart
  alongside a 232-test regression suite.

## Three measured engineering outcomes

1. **Retrieval:** 1.000 nDCG@5 for neural hybrid versus 0.738 for hashing-vector
   and 0.963 for BM25 on the frozen synthetic retrieval split.
2. **Synthesis:** 4/4 multi-document cases completed by the agentic workflow,
   versus 0/4 by direct RAG under matched retrieval and stub settings.
3. **Verification:** 232 passing tests, including 8 cached-model tests, plus a
   verified Linux ARM64 Docker restart using the same snapshot ID.

## Interview boundaries

Describe the measurements as synthetic, extractive experiments with
deterministic stub generation. Explain the observed reranking and neural
concurrency trade-offs. The workflow has bounded deterministic orchestration
and mocked model-assisted decisions. Existing hosted adapters and LangSmith
remain mock-verified, GitHub-hosted CI has not run, and local container checks
do not establish production scale. The project has no LoRA or QLoRA component.
