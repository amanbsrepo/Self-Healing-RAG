# Controlled RAG evaluation

**Offline stub, deterministic hashing, heuristic critic**

Dataset: `development.json`. Questions: 8. Retrieval cutoff: 5.

Both arms use the same graph and final-answer contract. Only the attempt limit differs.

| Metric | One attempt | Recovery enabled |
|---|---:|---:|
| Recall at k | 100% (n=6) | 100% (n=6) |
| Mrr at k | 1 (n=6) | 1 (n=6) |
| Final recall at k | 100% (n=6) | 100% (n=6) |
| Citation precision | 100% (n=6) | 100% (n=6) |
| Citation recall | 85.7143% (n=7) | 85.7143% (n=7) |
| Answer correctness | 66.6667% (n=6) | 66.6667% (n=6) |
| Out of scope refusal rate | 50% (n=2) | 50% (n=2) |
| In scope abstention rate | 0% (n=6) | 0% (n=6) |
| Expected abstention rate | Unavailable (n=0) | Unavailable (n=0) |
| Recovery success rate | Unavailable (n=0) | Unavailable (n=0) |
| Service error rate | 0% (n=8) | 0% (n=8) |
| Mean retrieval attempts | 1 attempts (n=8) | 1 attempts (n=8) |
| Mean latency ms | 0.8222 ms (n=8) | 0.7808 ms (n=8) |
| P95 latency ms | 1.142 ms (n=8) | 0.907 ms (n=8) |
| Claim support rate | 100% (n=13) | 100% (n=13) |
| Key fact hit rate | Unavailable (n=0) | Unavailable (n=0) |
| Expected source hit rate | Unavailable (n=0) | Unavailable (n=0) |
| Fallback rate | 12.5% (n=8) | 12.5% (n=8) |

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
| dev-01 | direct | grounded | grounded | 1 |
| dev-02 | paraphrase | grounded | grounded | 1 |
| dev-03 | exact_identifier, hard_negative | grounded | grounded | 1 |
| dev-04 | uncommon_terminology | grounded | grounded | 1 |
| dev-05 | conflicting_sources | grounded | grounded | 1 |
| dev-06 | multi_document | grounded | grounded | 1 |
| dev-07 | out_of_scope, hard_negative | grounded | grounded | 1 |
| dev-08 | out_of_scope | model_abstained | model_abstained | 1 |
