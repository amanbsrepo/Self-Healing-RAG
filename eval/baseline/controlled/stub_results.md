# Controlled RAG evaluation

**Offline stub, deterministic hashing, heuristic critic with injected fault and retrieval fixtures**

Dataset: `controlled.json`. Questions: 5. Retrieval cutoff: 5.

Both arms use the same graph and final-answer contract. Only the attempt limit differs.

| Metric | One attempt | Recovery enabled |
|---|---:|---:|
| Recall at k | 0% (n=2) | 0% (n=2) |
| Mrr at k | 0 (n=2) | 0 (n=2) |
| Final recall at k | 0% (n=2) | 50% (n=2) |
| Citation precision | Unavailable (n=0) | 100% (n=1) |
| Citation recall | 0% (n=2) | 50% (n=2) |
| Answer correctness | 0% (n=2) | 50% (n=2) |
| Out of scope refusal rate | 0% (n=3) | 0% (n=3) |
| In scope abstention rate | 100% (n=2) | 50% (n=2) |
| Expected abstention rate | Unavailable (n=0) | Unavailable (n=0) |
| Recovery success rate | 0% (n=2) | 50% (n=2) |
| Service error rate | 60% (n=5) | 60% (n=5) |
| Mean retrieval attempts | 1 attempts (n=5) | 1.6 attempts (n=5) |
| Mean latency ms | 0.8952 ms (n=5) | 1.0652 ms (n=5) |
| P95 latency ms | 1.051 ms (n=5) | 1.252 ms (n=5) |
| Claim support rate | Unavailable (n=0) | 100% (n=1) |
| Key fact hit rate | Unavailable (n=0) | Unavailable (n=0) |
| Expected source hit rate | Unavailable (n=0) | Unavailable (n=0) |
| Fallback rate | 100% (n=5) | 80% (n=5) |

## Metric definitions

- **recall_at_k** — Mean fraction of gold passages retrieved in the first k results on the first search, across passage-labeled questions.
- **mrr_at_k** — Mean reciprocal rank of the first gold passage in the first k results on the first search, across passage-labeled questions. Misses score zero.
- **final_recall_at_k** — Mean fraction of gold passages in the first k results of the last search, across passage-labeled questions.
- **citation_precision** — Gold-matching published citations divided by all unique published citations on passage-labeled questions, pooled across queries.
- **citation_recall** — Gold-matching published citations divided by all gold passages on passage-labeled questions, pooled across queries.
- **answer_correctness** — Published answers passing all required and forbidden answer-key rules divided by questions with an original answer key. Lexical agreement with authored labels, not a semantic judgment.
- **out_of_scope_refusal_rate** — Abstentions without service errors divided by all out-of-scope questions.
- **in_scope_abstention_rate** — Abstentions without service errors divided by all in-scope questions that expect an answer.
- **expected_abstention_rate** — Abstentions without service errors divided by questions explicitly labeled to abstain within scope.
- **recovery_success_rate** — Correct answers published after a retry divided by all labeled answerable questions that were ungrounded on the shared first pass without a service error.
- **service_error_rate** — Retrieval, generation, or critic failures divided by all questions.
- **mean_retrieval_attempts** — Total recorded search attempts divided by all questions.
- **mean_latency_ms** — Mean elapsed graph time per query, including retrieval, generation, and critique, with corpus and graph construction excluded.
- **p95_latency_ms** — Nearest-rank 95th percentile of elapsed graph time across all queries.
- **claim_support_rate** — Critic-supported claims divided by all claims in published answers. The stub critic is a lexical heuristic.
- **key_fact_hit_rate** — Case-insensitive fact labels present in published answers divided by all legacy fact labels on in-scope questions.
- **expected_source_hit_rate** — Expected filenames listed with published answers divided by all legacy expected filenames on in-scope questions.
- **fallback_rate** — All terminal fallbacks divided by all questions, including service errors.

## Outcomes

| Case | Tags | One attempt | Recovery enabled | Searches in recovery |
|---|---|---|---|---:|
| ctl-01 | first_attempt_miss, recoverable | attempt_limit | grounded | 2 |
| ctl-02 | first_attempt_miss, unrecoverable | attempt_limit | attempt_limit | 3 |
| ctl-03 | unrecoverable, retrieval_error | retrieval_error | retrieval_error | 1 |
| ctl-04 | unrecoverable, provider_error | generation_error | generation_error | 1 |
| ctl-05 | unrecoverable, critic_error | critic_error | critic_error | 1 |
