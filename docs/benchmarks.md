# Verified benchmark results

The figures below come from the project's frozen Phase 4 and Phase 6
evaluations and the Phase 7 HTTP load run. Generation used a deterministic
offline stub. Neural arms used actual cached Hugging Face inference on CPU.
Measurements were taken on an Apple M4 MacBook Air with 16 GB unified memory,
macOS ARM64, and Python 3.11.9. The Docker smoke test ran separately on Linux
ARM64 with Python 3.11.18.

## Retrieval and reranking

The [frozen retrieval split](../eval/datasets/retrieval_v1/evaluation.json) has
68 synthetic passages and 12 queries, including 10 with relevant passage labels.
Each arm used one warm-up query and three timed repetitions per query.

| Strategy | Recall@1 | Recall@5 | nDCG@5 | MRR@20 | Warm retrieval p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hashing vector | 0.60 | 0.80 | 0.738 | 0.758 | 0.07 ms |
| BM25 | 0.75 | 1.00 | 0.963 | 0.950 | 0.06 ms |
| Neural hybrid RRF | 0.85 | 1.00 | 1.000 | 1.000 | 5.38 ms |
| Neural hybrid RRF with cross-encoder | 0.75 | 1.00 | 0.955 | 0.950 | 69.94 ms |

Recall@K is the mean fraction of labeled relevant passages found in the first
K results for queries with relevance labels. nDCG@5 discounts lower-ranked
relevant results relative to the ideal top five. MRR@20 averages the inverse
rank of the first relevant result, with misses contributing zero. Warm
retrieval latency excludes generation and model startup.

Neural hybrid ranked evidence highest on this split. BM25 matched its stub
answer-key agreement at 6/9 while taking less retrieval time. Reranking
decreased neural hybrid nDCG@5 and increased latency in this comparison. It
remains optional.

## Direct versus agentic RAG

The [agentic suite](../eval/datasets/agentic_v1/README.md) has five development
cases and 13 frozen evaluation cases. Seven frozen cases have answer keys,
four require multiple documents, and six expect abstention. The matched arms
use hashing-hybrid retrieval and the same stub. Each arm had 39 warm timings.

| Frozen evaluation metric | Direct | Routed | Agentic |
| --- | ---: | ---: | ---: |
| Authored answer-key agreement | 3/7 | 3/7 | 7/7 |
| Multi-document completeness | 0/4 | 0/4 | 4/4 |
| Citation precision | 6/7 | 6/6 | 12/12 |
| Citation recall | 6/18 | 6/18 | 12/18 |
| Correct abstention | 5/6 | 6/6 | 6/6 |
| Controlled recovery | 0/1 | 0/1 | 1/1 |
| End-to-end warm p50 / p95 | 0.90 / 1.24 ms | 1.30 / 1.67 ms | 1.43 / 2.32 ms |

Answer-key agreement checks the authored required facts and forbidden values.
Multi-document completeness also requires citations from the expected number
of relevant sources. Citation precision divides gold-matching citations by
published citations. Citation recall divides gold-matching citations by
labeled evidence, including relevant passages associated with expected
refusals on this split. These scores characterize the synthetic fixtures and
the extractive stub. General LLM accuracy and semantic faithfulness remain
unmeasured.

## Local API load

The loopback Uvicorn workload used two synthetic question shapes and 48
requests per concurrency level, with four admission slots. Values show
successful response p50 / p95 in milliseconds.

| Clients | Hashing direct | Hashing agentic | Neural-hybrid agentic |
| ---: | ---: | ---: | ---: |
| 1 | 1.59 / 1.88 | 2.19 / 2.39 | 8.05 / 11.69 |
| 2 | 3.30 / 3.68 | 4.47 / 5.06 | 14.60 / 21.41 |
| 4 | 6.76 / 7.81 | 9.12 / 24.29 | 32.41 / 41.63 |
| 8 | 13.69 / 19.89 | 17.91 / 24.07 | 38.25 / 47.59 |

At eight clients, successful throughput was 568.8, 423.0, and 104.3 requests
per second. Admission rejected 0, 1, and 42 requests respectively. There were
no deadline failures in these load runs. The neural configuration's worker
peaked at 490.8 MiB RSS. This was a small laptop workload with one API process.
The local model worker serializes inference, and the API rejects work when
its worker slots are occupied. Deployment throughput remains unmeasured.

## Regression and reproduction

The release run passed **232 tests**, including **224 lightweight** and **8
cached-model** tests. The targeted native FAISS, snapshot, and corpus subset
passed **16 tests**. The prior Phase 7 rerun reproduced **1,500 legacy per-arm
records** and the Phase 6 frozen outcomes. [Archived baseline](../eval/baseline/README.md)
and [synthetic datasets](../eval/datasets) are retained separately from fresh
reports.

Create a fresh report directory for each run. The model ablation requires the
optional verified cache described in [architecture](architecture.md).
Observability experiments and the fault-analysis tool reuse the same
dataset and snapshot fingerprints and write their reports below
`eval/.runtime/`, which stays local.

```bash
mkdir -p eval/.runtime
RAG_EVAL_DIR="$(mktemp -d eval/.runtime/release.XXXXXXXX)"
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
python -m self_healing_rag.neural_benchmark --split evaluation --repeats 3 --output-dir "$RAG_EVAL_DIR/retrieval"
python -m self_healing_rag.agentic_benchmark --split evaluation --repeats 3 --output-dir "$RAG_EVAL_DIR/agentic"
python -m self_healing_rag.api.benchmark --scenario direct --output-dir "$RAG_EVAL_DIR/load"
python -m self_healing_rag.api.benchmark --scenario agentic --output-dir "$RAG_EVAL_DIR/load"
python -m self_healing_rag.api.benchmark --scenario neural-agentic --output-dir "$RAG_EVAL_DIR/load"
```
