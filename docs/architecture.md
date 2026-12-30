# Architecture and runtime behavior

The project has two pipelines over the same index and retrieval code:

- The **LLM agent** in `self_healing_rag/llm_agent/` uses a real model to plan, search, answer, and verify.
- The **offline pipeline** uses deterministic rules and stub generation. It needs no network or API key.

## LLM agent

| Step | What happens | Code |
| --- | --- | --- |
| Plan | The LLM splits the question into 1 to 4 sub-questions. If its output stays invalid, the original question is used. | `agent.py`, `_plan` |
| Research | A hybrid search of the user's own words always runs first. The LLM then calls `search_documents` with a query and a mode. Each search returns five passages. | `agent.py`, `_research` |
| Answer | The LLM writes short claims and copies exact quotes for each one. | `agent.py`, `_answer` |
| Verify | Code checks that each quote is in a retrieved passage. The LLM then judges whether the quotes support the claim and which sub-questions are still open. | `agent.py`, `_verify` |
| Retry | Rejected claims and open sub-questions become feedback for one more round. | `agent.py`, `_next` |

Default limits per question are two attempts, 10 tool calls, 14 LLM calls, and 55 seconds.
`client.py` enforces the time and LLM call limits, retries temporary provider errors, and records
tokens and cost. `prompts.py` holds the versioned prompts.

Passages that look like prompt injection are dropped before the model sees them. This is a
pattern check, so it does not catch every attack.

The rest of this document describes the shared retrieval code and the offline pipeline.

## Retrieval and workflows

Each request pins a corpus snapshot. Vector mode searches a native FAISS
`IndexFlatIP` index using normalized embeddings. The offline encoder hashes
tokens into 512 dimensions. The optional MiniLM encoder produces 384-dimensional
neural embeddings. BM25 ranks token matches from an in-memory index. Hybrid
search combines independently ranked lists using reciprocal rank fusion,
deduplicating by chunk ID. Fusion sums `1 / (rank_constant + rank)` across
branches, with ranks starting at one. Scores are ranking signals.

The cross-encoder can rerank a bounded shortlist. It retains the passage,
candidate rank, branch ranks, reranker score, and snapshot provenance. Reranking
is opt-in based on the frozen comparison in [benchmarks](benchmarks.md).

| Workflow | Execution |
| --- | --- |
| `direct` | Retrieve, generate, validate, and retry if the shared budget permits. This is the default. |
| `routed` | Classify the query, select an allowed retrieval strategy, and hand off to the direct graph. |
| `agentic` | Split supported compound requests into typed tasks, retrieve per task, synthesize, and verify task coverage. Simple requests skip planning. |

Routing, planning, and orchestration are deterministic by default. Model-assisted
routing, planning, and tool-selection contracts were tested with mocked
responses. The registry supports read-only vector, BM25, and hybrid search.
It rejects unknown tools, caller-supplied corpus overrides, and results from
another snapshot. See [benchmark fixtures](../eval/datasets/agentic_v1/README.md)
for controlled cases.

An agentic request shares its deadline, context budget, and snapshot across
specialists. Defaults permit four sub-questions, eight tool calls, two retrieval
rounds, and 24 graph transitions. Evidence selection reserves context for each
task and deduplicates stable chunks. A recovery round can look up only a task
whose evidence is missing.

## Grounding, fallback, and retries

Generation supplies structured claims and evidence references. The grounding
gate checks that each citation resolves to a retrieved chunk and the quoted
span is an exact match. An invalid or unsupported draft cannot become a
published answer. Agentic verification also requires evidence for the requested
tasks. Exact-span grounding can reject valid paraphrases, and the lexical stub
provides only limited semantic judgment.

The graph may widen retrieval, apply a bounded rewrite, or regenerate on the
same context when the failure reason permits it. Generation is still checked
against the original question. Direct mode defaults to three graph attempts,
12 model calls, and a 45-second request budget. The API uses its own configured
wall deadline. A terminal fallback returns the unchanged sentence
`I don't have enough information.` and clears published citations. Ambiguity,
contradiction, insufficient evidence, and service failures have separate
diagnostics.

## Ingestion, storage, and privacy

The local loader accepts UTF-8 text, Markdown, and PDFs with extracted text.
It checks normalized names, paths, types, and corpus limits. PDF parsing uses
a subprocess with page, text, and execution limits. Streamlit sessions stage
uploads independently. The API authorizes a single configured private corpus
when in protected mode. See [deployment](deployment.md) for the HTTP boundary.

The runtime publishes validated FAISS snapshots under
`data/snapshots/<corpus-id>/<source-binding>/versions/`. Each snapshot has
an index, chunk metadata, and validated manifest. An atomic active pointer
moves only after a successful build. Uploaded bytes may remain alongside
inactive versions, and session end does not delete them. Stable chunk IDs and
source provenance tie evidence to the indexed version. Keep snapshot storage
operator-controlled. Checksums detect corruption, while a writer with access
to both data and manifests can replace them together.

The public repository retains empty directory markers. Local documents, model
weights, and generated snapshots stay out of Git.
For local trace settings and hosted exporter verification status, see
[observability](observability.md).

## Cached local models

Inference uses a separate CPU worker with revision-pinned Safetensors.
Model loading is local-only with remote custom code disabled. Inference does
not fetch missing assets automatically. The worker uses a single serialized
execution path, so concurrent requests can wait for it.

| Role | Model and exact revision |
| --- | --- |
| Embeddings | [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41), `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Reranking | [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a), `233902d25c440f23af6f7d6e94d2946bac0bee0a` |

Both upstream model repositories declare Apache-2.0. Their cached artifacts
total about 183 MB on disk. With the macOS ARM64 project environment active,
install the optional ML lock. Prefetching is an explicit network operation for
a machine that needs the weights. With an existing cache, use `verify` alone.

```bash
python -m pip install --only-binary=:all: -r requirements-ml.lock
HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_XET=1 \
  python -m self_healing_rag.model_artifacts prefetch
python -m self_healing_rag.model_artifacts verify
```

The default cache is `data/models`. Set `MODEL_CACHE_DIR` for the CLI and
Streamlit, or `API_MODEL_CACHE_DIR` for FastAPI, when using a different
verified cache. Enable embeddings with
`EMBEDDING_BACKEND=sentence_transformers` and reranking with
`RERANKER_ENABLED=true`. For FastAPI use the corresponding `API_` settings.
Keep `MODEL_DEVICE=cpu` for the verified hardware path. Use
[the demo commands](demo.md) to keep the corpus synthetic.
