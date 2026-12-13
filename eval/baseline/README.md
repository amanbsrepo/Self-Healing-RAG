# Phase 1 offline benchmark results

These reports were generated on December 12, 2026 with CPython 3.11.9 on Apple
M4 macOS, LangGraph 1.1.10, FAISS CPU 1.12.0, and NumPy 2.2.6. Network and DNS
access were blocked during evaluation. The full dependency resolution lives in
[`requirements-offline.lock`](../../requirements-offline.lock).

The original suite passed **15 tests**. The final suite passed **23 tests**.
Both runs reported the same three deprecation warnings from FAISS SWIG builtin
types. Ruff initially found five issues, then passed after the Phase 1 fixes.

## Legacy comparison

| Questions | Original evaluator rerun | Same-graph rerun | Shared result |
|---|---|---|---|
| 33 | [Legacy report](legacy_33/stub_results.md) | [Same-graph report](graph_33/stub_results.md) | 100% claim support, literal fact hits, expected-file hits, and out-of-scope refusal. 24.24% fallback. One search per question. |
| 100 | [Legacy report](legacy_100/stub_results.md) | [Same-graph report](graph_100/stub_results.md) | The same four 100% metrics. 30.00% fallback. One search per question. |

The isolated legacy reruns reproduced the saved summaries. Both legacy datasets
source their answers from the four built-in sample documents. The two arms
published identical answers on both sets. Passage-level correctness and
eligible retry rates are unavailable for these datasets.

## Synthetic benchmark

The development and holdout sets each contain eight questions in seven
families. They share 15 synthetic documents with one indexed passage per file.
The controlled split contains five cases in five separate families. Question
families and IDs are disjoint across splits. Tests check the frozen holdout and
corpus fingerprints.

| Split | Recall@5 | MRR@5 | Citation precision / recall | Answer-key correctness | Out-of-scope refusal | Eligible recovery |
|---|---:|---:|---:|---:|---:|---:|
| [Development](development/stub_results.md), both arms | 100% | 1.0000 | 100% / 85.71% | 4/6 | 1/2 | Unavailable |
| [Holdout](holdout/stub_results.md), both arms | 100% | 0.9167 | 100% / 62.50% | 3/5 | 1/2 | Unavailable |
| [Controlled](controlled/stub_results.md), one attempt → recovery | 0% → 0% | 0 → 0 | Unavailable / 0% → 100% / 50% | 0/2 → 1/2 | 0/3 → 0/3 | 0/2 → 1/2 |

The controlled recoverable miss published a cited answer on its second search.
The persistent miss exhausted three searches. Retrieval, generation, and
critic failures accounted for the three failed controlled cases. None counted
as a successful refusal. The holdout includes one ambiguous case, and both
arms answered it despite its abstention label.

Answer-key correctness is agreement with authored phrase rules. Claim support
comes from the stub's critic. Each report defines its own denominators and
includes end-to-end latency. Latency and timestamps vary across runs. No model
quality improvement is inferred from the evaluator change.

All five same-graph runs were repeated in fresh temporary output directories.
The configurations, answers, retrieval results, classifications, and
non-timing metrics matched the saved reports.
