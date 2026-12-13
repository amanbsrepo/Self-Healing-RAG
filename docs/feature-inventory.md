# Verification inventory

| Capability | Classification | Evidence or boundary |
| --- | --- | --- |
| Direct and routed LangGraph RAG | Implemented and actually verified | Offline regression tests and frozen comparisons |
| Agentic decomposition, specialist handoffs, and evidence synthesis | Implemented and actually verified | Deterministic workflow and read-only tool registry tested across compound cases |
| Model-assisted routing, planning, and tool selection | Implemented and mock verified | Controlled structured responses exercise validation and budgets |
| BM25, native FAISS, and hybrid RRF | Implemented and actually verified | Offline native index tests and retrieval ablations |
| Hugging Face embeddings and cross-encoder reranker | Implemented and actually verified | Real CPU inference using the two revision-pinned cached artifacts |
| Grounding, citation spans, and bounded recovery | Implemented and actually verified | Deterministic citation, fault, and recovery tests |
| Scoped ingestion, corpus isolation, and immutable snapshots | Implemented and actually verified | Upload, concurrency, restart, and cross-corpus isolation checks |
| Local observability and experiment tracking | Implemented and actually verified | Offline export, reproducible reports, and redaction checks |
| OpenAI and Anthropic hosted generation | Implemented and mock verified | Provider response, timeout, retry, and budget mocks. Live smoke approval pending. |
| LangSmith export | Implemented and mock verified | Metadata-only SDK transport mocked. Live export approval pending. |
| CLI, Streamlit, FastAPI, and offline Swagger | Implemented and actually verified | Local smoke and API integration tests |
| Docker CPU image | Implemented and actually verified | Linux ARM64 build, non-root startup, grounded query, shutdown, and snapshot reuse |
| GitHub Actions | Configured but remote verification pending | Workflow validated locally and Linux ARM64 dependencies resolved |
| Public deployment, LoRA, and QLoRA | Not implemented | No public deployment is in the release scope, and Phase 8 was intentionally skipped |

[Benchmarks](benchmarks.md) · [Hosted verification plan](hosted-verification.md)
