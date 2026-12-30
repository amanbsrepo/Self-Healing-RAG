# Hosted LLM evaluation

Model `qwen3:8b` · heldout questions · reasoning off · deadline 180 s · prompts v1.1 · 2026-12-29

Answers count as correct when every required fact appears. Unanswerable questions count as correct only when the system abstains. The corpus is a small synthetic company handbook.

| Metric | baseline | agent |
| --- | --- | --- |
| cases | 20 | 20 |
| errors | 0 | 0 |
| correct | 15/20 | 17/20 |
| single | 5/8 | 7/8 |
| multi | 5/6 | 6/6 |
| unanswerable | 4/4 | 3/4 |
| false premise | 1/2 | 1/2 |
| all sources retrieved | 13/16 | 16/16 |
| latency p50 ms | 4880.7 | 41657.6 |
| latency p95 ms | 6011.4 | 66685.6 |
| mean tokens | 526 | 6070 |
| mean llm calls | 1.0 | 6.5 |
| mean cost usd | n/a | n/a |
| total cost usd | n/a | n/a |
| retried then correct | n/a | 4/6 |

## baseline: cases to review (5)

- **h-password-length** — What is the shortest password I can set? → I don't have enough information.
- **h-rotation** — When does the on-call shift hand over? → I don't have enough information.
- **h-late-claim** — I forgot to file a claim and it has been six weeks. Who has to approve it? → I don't have enough information.
- **h-metro-meal** — On a work trip to Mumbai, what are the hotel cap for a metro city and the daily food limit? → I don't have enough information.
- **h-fp-gym** — What is the monthly limit for claiming my gym membership? → I don't have enough information.

## agent: cases to review (3)

- **h-password-length** — What is the shortest password I can set? → I don't have enough information.
- **h-founder** — In which year was Kestrel Cloud founded? → Kestrel Cloud was founded in 2026. [1]
- **h-fp-gym** — What is the monthly limit for claiming my gym membership? → I don't have enough information.
