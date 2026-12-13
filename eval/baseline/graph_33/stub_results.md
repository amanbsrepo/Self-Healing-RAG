# Controlled RAG evaluation

**Offline stub, deterministic hashing, heuristic critic**

Dataset: `questions.json`. Questions: 33. Retrieval cutoff: 5.

Both arms use the same graph and final-answer contract. Only the attempt limit differs.

| Metric | One attempt | Recovery enabled |
|---|---:|---:|
| Recall at k | Unavailable (n=0) | Unavailable (n=0) |
| Mrr at k | Unavailable (n=0) | Unavailable (n=0) |
| Final recall at k | Unavailable (n=0) | Unavailable (n=0) |
| Citation precision | Unavailable (n=0) | Unavailable (n=0) |
| Citation recall | Unavailable (n=0) | Unavailable (n=0) |
| Answer correctness | Unavailable (n=0) | Unavailable (n=0) |
| Out of scope refusal rate | 100% (n=8) | 100% (n=8) |
| In scope abstention rate | 0% (n=25) | 0% (n=25) |
| Expected abstention rate | Unavailable (n=0) | Unavailable (n=0) |
| Recovery success rate | Unavailable (n=0) | Unavailable (n=0) |
| Service error rate | 0% (n=33) | 0% (n=33) |
| Mean retrieval attempts | 1 attempts (n=33) | 1 attempts (n=33) |
| Mean latency ms | 1.0438 ms (n=33) | 0.9705 ms (n=33) |
| P95 latency ms | 1.373 ms (n=33) | 1.237 ms (n=33) |
| Claim support rate | 100% (n=54) | 100% (n=54) |
| Key fact hit rate | 100% (n=31) | 100% (n=31) |
| Expected source hit rate | 100% (n=25) | 100% (n=25) |
| Fallback rate | 24.2424% (n=33) | 24.2424% (n=33) |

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
| in_scope_01 |  | grounded | grounded | 1 |
| in_scope_02 |  | grounded | grounded | 1 |
| in_scope_03 |  | grounded | grounded | 1 |
| in_scope_04 |  | grounded | grounded | 1 |
| in_scope_05 |  | grounded | grounded | 1 |
| in_scope_06 |  | grounded | grounded | 1 |
| in_scope_07 |  | grounded | grounded | 1 |
| in_scope_08 |  | grounded | grounded | 1 |
| in_scope_09 |  | grounded | grounded | 1 |
| in_scope_10 |  | grounded | grounded | 1 |
| in_scope_11 |  | grounded | grounded | 1 |
| in_scope_12 |  | grounded | grounded | 1 |
| in_scope_13 |  | grounded | grounded | 1 |
| in_scope_14 |  | grounded | grounded | 1 |
| in_scope_15 |  | grounded | grounded | 1 |
| in_scope_16 |  | grounded | grounded | 1 |
| in_scope_17 |  | grounded | grounded | 1 |
| in_scope_18 |  | grounded | grounded | 1 |
| in_scope_19 |  | grounded | grounded | 1 |
| in_scope_20 |  | grounded | grounded | 1 |
| in_scope_21 |  | grounded | grounded | 1 |
| in_scope_22 |  | grounded | grounded | 1 |
| in_scope_23 |  | grounded | grounded | 1 |
| in_scope_24 |  | grounded | grounded | 1 |
| in_scope_25 |  | grounded | grounded | 1 |
| out_of_scope_01 |  | model_abstained | model_abstained | 1 |
| out_of_scope_02 |  | model_abstained | model_abstained | 1 |
| out_of_scope_03 |  | model_abstained | model_abstained | 1 |
| out_of_scope_04 |  | model_abstained | model_abstained | 1 |
| out_of_scope_05 |  | model_abstained | model_abstained | 1 |
| out_of_scope_06 |  | model_abstained | model_abstained | 1 |
| out_of_scope_07 |  | model_abstained | model_abstained | 1 |
| out_of_scope_08 |  | model_abstained | model_abstained | 1 |
