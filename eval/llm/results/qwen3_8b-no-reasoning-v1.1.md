# Hosted LLM evaluation

Model `qwen3:8b` · dev questions · reasoning off · deadline 180 s · prompts v1.1 · 2026-12-29

Answers count as correct when every required fact appears. Unanswerable questions count as correct only when the system abstains. The corpus is a small synthetic company handbook.

| Metric | baseline | agent |
| --- | --- | --- |
| cases | 40 | 40 |
| errors | 0 | 0 |
| correct | 29/40 | 35/40 |
| single | 12/16 | 15/16 |
| multi | 8/12 | 10/12 |
| unanswerable | 8/8 | 8/8 |
| false premise | 1/4 | 2/4 |
| all sources retrieved | 31/32 | 32/32 |
| latency p50 ms | 4994.6 | 47953.3 |
| latency p95 ms | 8813.0 | 79944.1 |
| mean tokens | 539 | 6860 |
| mean llm calls | 1.0 | 6.83 |
| mean cost usd | n/a | n/a |
| total cost usd | n/a | n/a |
| retried then correct | n/a | 10/13 |

## baseline: cases to review (11)

- **sick-cert** — I was ill for two days. Do I have to bring a doctor's note? → I don't have enough information.
- **internet** — What does the company pay towards broadband at home? → I don't have enough information.
- **hotel-small** — What is the nightly hotel limit in a non-metro city? → I don't have enough information.
- **payment-fail** — When is my data erased if my card keeps failing? → I don't have enough information.
- **growth-limits** — For the Growth plan, what is the monthly price and the API rate limit? → The monthly price for the Growth plan is INR 9,999. The passage does not provide information about the API rate limit.
- **abroad** — I want to work from Portugal for two weeks. Whose approval do I need, and is that length allowed? → I don't have enough information.
- **travel-abroad** — For a 10-hour international flight, can I fly business class, and what is the daily meal limit abroad? → For a 10-hour international flight, you can fly business class as it is allowed on flights longer than eight hours. The daily meal limit abroad is USD 60 per day.
- **credit-growth** — Growth had 98.5 percent uptime last month. What credit applies, and how long do I have to ask? → Based on the provided information, since the uptime was 98.5 percent, which is below 99 percent, a service credit of 25 percent of that month's fee applies. The question about how long you have to ask is not addressed in the provided passages.
- **fp-refund** — Why does the company give monthly customers a full refund for 60 days? → The company gives monthly customers a full refund for 60 days because, according to the information provided, failed payments are retried three times over nine days, and the account becomes read-only after the third failure, with data being deleted 60 days later. This implies that the 60-day period 
- **fp-password** — How do I do the mandatory monthly password change? → I don't have enough information.
- **fp-paternity** — Non-birthing parents get 12 weeks off. By when must they use it? → I don't have enough information.

## agent: cases to review (5)

- **lost-laptop** — My laptop was stolen. Who do I contact and how fast? → You should contact the Security team. [1] You need to report the theft within one hour. [1]
- **growth-limits** — For the Growth plan, what is the monthly price and the API rate limit? → The monthly price for the Growth plan is INR 9,999. [1]  Not found in the documents: What is the API rate limit for the Growth plan?
- **credit-growth** — Growth had 98.5 percent uptime last month. What credit applies, and how long do I have to ask? → The credit that applies for having 98.5 percent uptime last month is 10 percent of that month's fee. [1] You have 30 days to ask for the credit after achieving 98.5 percent uptime last month. [1]
- **fp-refund** — Why does the company give monthly customers a full refund for 60 days? → I don't have enough information.
- **fp-password** — How do I do the mandatory monthly password change? → I don't have enough information.
