# Controlled RAG evaluation

**Offline stub, deterministic hashing, heuristic critic**

Dataset: `questions_100.json`. Questions: 100. Retrieval cutoff: 5.

Both arms use the same graph and final-answer contract. Only the attempt limit differs.

| Metric | One attempt | Recovery enabled |
|---|---:|---:|
| Recall at k | Unavailable (n=0) | Unavailable (n=0) |
| Mrr at k | Unavailable (n=0) | Unavailable (n=0) |
| Final recall at k | Unavailable (n=0) | Unavailable (n=0) |
| Citation precision | Unavailable (n=0) | Unavailable (n=0) |
| Citation recall | Unavailable (n=0) | Unavailable (n=0) |
| Answer correctness | Unavailable (n=0) | Unavailable (n=0) |
| Out of scope refusal rate | 100% (n=30) | 100% (n=30) |
| In scope abstention rate | 0% (n=70) | 0% (n=70) |
| Expected abstention rate | Unavailable (n=0) | Unavailable (n=0) |
| Recovery success rate | Unavailable (n=0) | Unavailable (n=0) |
| Service error rate | 0% (n=100) | 0% (n=100) |
| Mean retrieval attempts | 1 attempts (n=100) | 1 attempts (n=100) |
| Mean latency ms | 0.9724 ms (n=100) | 0.9682 ms (n=100) |
| P95 latency ms | 1.179 ms (n=100) | 1.21 ms (n=100) |
| Claim support rate | 100% (n=151) | 100% (n=151) |
| Key fact hit rate | 100% (n=88) | 100% (n=88) |
| Expected source hit rate | 100% (n=70) | 100% (n=70) |
| Fallback rate | 30% (n=100) | 30% (n=100) |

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
| in_scope_001 |  | grounded | grounded | 1 |
| in_scope_002 |  | grounded | grounded | 1 |
| in_scope_003 |  | grounded | grounded | 1 |
| in_scope_004 |  | grounded | grounded | 1 |
| in_scope_005 |  | grounded | grounded | 1 |
| in_scope_006 |  | grounded | grounded | 1 |
| in_scope_007 |  | grounded | grounded | 1 |
| in_scope_008 |  | grounded | grounded | 1 |
| in_scope_009 |  | grounded | grounded | 1 |
| in_scope_010 |  | grounded | grounded | 1 |
| in_scope_011 |  | grounded | grounded | 1 |
| in_scope_012 |  | grounded | grounded | 1 |
| in_scope_013 |  | grounded | grounded | 1 |
| in_scope_014 |  | grounded | grounded | 1 |
| in_scope_015 |  | grounded | grounded | 1 |
| in_scope_016 |  | grounded | grounded | 1 |
| in_scope_017 |  | grounded | grounded | 1 |
| in_scope_018 |  | grounded | grounded | 1 |
| in_scope_019 |  | grounded | grounded | 1 |
| in_scope_020 |  | grounded | grounded | 1 |
| in_scope_021 |  | grounded | grounded | 1 |
| in_scope_022 |  | grounded | grounded | 1 |
| in_scope_023 |  | grounded | grounded | 1 |
| in_scope_024 |  | grounded | grounded | 1 |
| in_scope_025 |  | grounded | grounded | 1 |
| in_scope_026 |  | grounded | grounded | 1 |
| in_scope_027 |  | grounded | grounded | 1 |
| in_scope_028 |  | grounded | grounded | 1 |
| in_scope_029 |  | grounded | grounded | 1 |
| in_scope_030 |  | grounded | grounded | 1 |
| in_scope_031 |  | grounded | grounded | 1 |
| in_scope_032 |  | grounded | grounded | 1 |
| in_scope_033 |  | grounded | grounded | 1 |
| in_scope_034 |  | grounded | grounded | 1 |
| in_scope_035 |  | grounded | grounded | 1 |
| in_scope_036 |  | grounded | grounded | 1 |
| in_scope_037 |  | grounded | grounded | 1 |
| in_scope_038 |  | grounded | grounded | 1 |
| in_scope_039 |  | grounded | grounded | 1 |
| in_scope_040 |  | grounded | grounded | 1 |
| in_scope_041 |  | grounded | grounded | 1 |
| in_scope_042 |  | grounded | grounded | 1 |
| in_scope_043 |  | grounded | grounded | 1 |
| in_scope_044 |  | grounded | grounded | 1 |
| in_scope_045 |  | grounded | grounded | 1 |
| in_scope_046 |  | grounded | grounded | 1 |
| in_scope_047 |  | grounded | grounded | 1 |
| in_scope_048 |  | grounded | grounded | 1 |
| in_scope_049 |  | grounded | grounded | 1 |
| in_scope_050 |  | grounded | grounded | 1 |
| in_scope_051 |  | grounded | grounded | 1 |
| in_scope_052 |  | grounded | grounded | 1 |
| in_scope_053 |  | grounded | grounded | 1 |
| in_scope_054 |  | grounded | grounded | 1 |
| in_scope_055 |  | grounded | grounded | 1 |
| in_scope_056 |  | grounded | grounded | 1 |
| in_scope_057 |  | grounded | grounded | 1 |
| in_scope_058 |  | grounded | grounded | 1 |
| in_scope_059 |  | grounded | grounded | 1 |
| in_scope_060 |  | grounded | grounded | 1 |
| in_scope_061 |  | grounded | grounded | 1 |
| in_scope_062 |  | grounded | grounded | 1 |
| in_scope_063 |  | grounded | grounded | 1 |
| in_scope_064 |  | grounded | grounded | 1 |
| in_scope_065 |  | grounded | grounded | 1 |
| in_scope_066 |  | grounded | grounded | 1 |
| in_scope_067 |  | grounded | grounded | 1 |
| in_scope_068 |  | grounded | grounded | 1 |
| in_scope_069 |  | grounded | grounded | 1 |
| in_scope_070 |  | grounded | grounded | 1 |
| out_of_scope_001 |  | model_abstained | model_abstained | 1 |
| out_of_scope_002 |  | model_abstained | model_abstained | 1 |
| out_of_scope_003 |  | model_abstained | model_abstained | 1 |
| out_of_scope_004 |  | model_abstained | model_abstained | 1 |
| out_of_scope_005 |  | model_abstained | model_abstained | 1 |
| out_of_scope_006 |  | model_abstained | model_abstained | 1 |
| out_of_scope_007 |  | model_abstained | model_abstained | 1 |
| out_of_scope_008 |  | model_abstained | model_abstained | 1 |
| out_of_scope_009 |  | model_abstained | model_abstained | 1 |
| out_of_scope_010 |  | model_abstained | model_abstained | 1 |
| out_of_scope_011 |  | model_abstained | model_abstained | 1 |
| out_of_scope_012 |  | model_abstained | model_abstained | 1 |
| out_of_scope_013 |  | model_abstained | model_abstained | 1 |
| out_of_scope_014 |  | model_abstained | model_abstained | 1 |
| out_of_scope_015 |  | model_abstained | model_abstained | 1 |
| out_of_scope_016 |  | model_abstained | model_abstained | 1 |
| out_of_scope_017 |  | model_abstained | model_abstained | 1 |
| out_of_scope_018 |  | model_abstained | model_abstained | 1 |
| out_of_scope_019 |  | model_abstained | model_abstained | 1 |
| out_of_scope_020 |  | model_abstained | model_abstained | 1 |
| out_of_scope_021 |  | model_abstained | model_abstained | 1 |
| out_of_scope_022 |  | model_abstained | model_abstained | 1 |
| out_of_scope_023 |  | model_abstained | model_abstained | 1 |
| out_of_scope_024 |  | model_abstained | model_abstained | 1 |
| out_of_scope_025 |  | model_abstained | model_abstained | 1 |
| out_of_scope_026 |  | model_abstained | model_abstained | 1 |
| out_of_scope_027 |  | model_abstained | model_abstained | 1 |
| out_of_scope_028 |  | model_abstained | model_abstained | 1 |
| out_of_scope_029 |  | model_abstained | model_abstained | 1 |
| out_of_scope_030 |  | model_abstained | model_abstained | 1 |
