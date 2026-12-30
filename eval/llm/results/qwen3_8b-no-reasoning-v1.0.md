# Hosted LLM evaluation

Model `qwen3:8b` · reasoning off · deadline 180 s · prompts v1.0 · 2026-12-29

Answers count as correct when every required fact appears. Unanswerable questions count as correct only when the system abstains. The corpus is a small synthetic company handbook.

| Metric | baseline | agent |
| --- | --- | --- |
| cases | 40 | 40 |
| errors | 0 | 0 |
| correct | 30/40 | 26/40 |
| single | 12/16 | 10/16 |
| multi | 8/12 | 7/12 |
| unanswerable | 8/8 | 8/8 |
| false premise | 2/4 | 1/4 |
| all sources retrieved | 31/32 | 31/32 |
| latency p50 ms | 4976.1 | 39097.3 |
| latency p95 ms | 9064.4 | 104419.7 |
| mean tokens | 539 | 5541 |
| mean llm calls | 1.0 | 8.18 |
| mean cost usd | n/a | n/a |
| total cost usd | n/a | n/a |
| retried then correct | n/a | 15/27 |

## baseline: cases to review (10)

- **sick-cert** — I was ill for two days. Do I have to bring a doctor's note? → I don't have enough information.
- **internet** — What does the company pay towards broadband at home? → I don't have enough information.
- **hotel-small** — What is the nightly hotel limit in a non-metro city? → I don't have enough information.
- **payment-fail** — When is my data erased if my card keeps failing? → I don't have enough information.
- **growth-limits** — For the Growth plan, what is the monthly price and the API rate limit? → The monthly price for the Growth plan is INR 9,999. The passage does not provide information about the API rate limit.
- **abroad** — I want to work from Portugal for two weeks. Whose approval do I need, and is that length allowed? → I don't have enough information.
- **travel-abroad** — For a 10-hour international flight, can I fly business class, and what is the daily meal limit abroad? → For a 10-hour international flight, you can fly business class as it is allowed on flights longer than eight hours. The daily meal limit abroad is USD 60 per day.
- **credit-growth** — Growth had 98.5 percent uptime last month. What credit applies, and how long do I have to ask? → Based on the provided information, since the uptime was 98.5 percent, which is below 99 percent, a service credit of 25 percent of that month's fee applies. The question about how long you have to ask is not addressed in the provided passages.
- **fp-password** — How do I do the mandatory monthly password change? → I don't have enough information.
- **fp-paternity** — Non-birthing parents get 12 weeks off. By when must they use it? → I don't have enough information.

## agent: cases to review (14)

- **internet** — What does the company pay towards broadband at home? → I don't have enough information.
- **receipt** — Above what amount do I need to keep a bill for my claim? → I don't have enough information.
- **hotel-small** — What is the nightly hotel limit in a non-metro city? → I don't have enough information.
- **lost-laptop** — My laptop was stolen. Who do I contact and how fast? → You should contact the Security team if your laptop was stolen. [1] You should report the theft of your laptop within one hour. [1]
- **oncall-pay** — How much extra do engineers earn for a week on call? → I don't have enough information.
- **v2-sunset** — When does the old v2 API shut down? → I don't have enough information.
- **growth-limits** — For the Growth plan, what is the monthly price and the API rate limit? → I don't have enough information.
- **ent-compare** — Compare Growth and Enterprise on first response time and backup retention. → The first response time for Growth is within 4 hours. [1] The backup retention policy for Growth is daily backups kept for 14 days. [1]  Not found in the documents: What is the first response time for Enterprise? What is the backup retention policy for Enterprise?
- **abroad** — I want to work from Portugal for two weeks. Whose approval do I need, and is that length allowed? → I don't have enough information.
- **travel-abroad** — For a 10-hour international flight, can I fly business class, and what is the daily meal limit abroad? → Business class is allowed only on flights longer than eight hours. [1] The daily meal limit abroad is USD 60 per day. [1]
- **credit-growth** — Growth had 98.5 percent uptime last month. What credit applies, and how long do I have to ask? → I don't have enough information.
- **fp-refund** — Why does the company give monthly customers a full refund for 60 days? → After that period, monthly subscriptions are not refunded, but service continues until the end of the paid month. [1]  Not found in the documents: What is the reason the company provides a full refund to monthly customers within 60 days? What policy or rule does the company follow regarding refunds 
- **fp-password** — How do I do the mandatory monthly password change? → I don't have enough information.
- **fp-paternity** — Non-birthing parents get 12 weeks off. By when must they use it? → I don't have enough information.
