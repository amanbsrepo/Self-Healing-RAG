"""Write questions.json. Keep the cases readable here and commit the generated file."""
import json
from pathlib import Path

S, M, U, F = "single", "multi", "unanswerable", "false_premise"
# id, kind, question, facts (each group needs one match), expected source files
CASES = [
    ("leave-carry", S, "How many leftover vacation days can I take into next year?", [["8"]], ["leave-policy"]),
    ("sick-cert", S, "I was ill for two days. Do I have to bring a doctor's note?", [["more than two", "not need", "not required", "only when", "no medical", "not necessary", "no,"]], ["leave-policy"]),
    ("office-days", S, "Which weekdays do engineers come into the office?", [["Tuesday"], ["Thursday"]], ["remote-work"]),
    ("internet", S, "What does the company pay towards broadband at home?", [["1,200", "1200"]], ["remote-work"]),
    ("receipt", S, "Above what amount do I need to keep a bill for my claim?", [["500"]], ["expense-policy"]),
    ("hotel-small", S, "What is the nightly hotel limit in a non-metro city?", [["4,500", "4500"]], ["expense-policy"]),
    ("lost-laptop", S, "My laptop was stolen. Who do I contact and how fast?", [["4400"], ["one hour", "1 hour", "an hour"]], ["security-policy"]),
    ("mfa-sms", S, "Can I use text message codes to log in?", [["not accepted", "cannot", "no,", "not allowed", "can't", "not permitted"]], ["security-policy"]),
    ("unused-access", S, "What happens to production access nobody has used for a while?", [["45"], ["removed", "revoked"]], ["security-policy"]),
    ("sev1-ack", S, "How quickly must on-call respond to a total outage alert?", [["5 minutes", "five minutes"]], ["incident-runbook"]),
    ("oncall-pay", S, "How much extra do engineers earn for a week on call?", [["6,000", "6000"]], ["incident-runbook"]),
    ("sso", S, "Which plan do I need for single sign-on?", [["Enterprise"]], ["product-plans"]),
    ("payment-fail", S, "When is my data erased if my card keeps failing?", [["60 days"]], ["refund-policy"]),
    ("kc4012", S, "What does KC-4012 mean?", [["scope"]], ["api-guide"]),
    ("page-size", S, "What is the largest page size for list endpoints?", [["200"]], ["api-guide"]),
    ("v2-sunset", S, "When does the old v2 API shut down?", [["30 June 2027", "June 30, 2027"]], ["api-guide"]),

    ("growth-limits", M, "For the Growth plan, what is the monthly price and the API rate limit?", [["9,999", "9999"], ["600"]], ["product-plans", "api-guide"]),
    ("starter-outage", M, "I'm on Starter. Do I get automatic backups, and can I claim a credit after an outage?", [["no automatic backups", "not have automatic", "does not include automatic", "no backups", "not include backups", "doesn't have automatic", "not get automatic", "not provide automatic"], ["not eligible", "cannot", "ineligible", "not qualify"]], ["product-plans", "refund-policy"]),
    ("ent-compare", M, "Compare Growth and Enterprise on first response time and backup retention.", [["4 hours", "four hours"], ["30 minutes"], ["14 days"], ["90 days"]], ["product-plans"]),
    ("newjoiner", M, "I joined last week. When can I take annual leave, and when do I get the home office allowance?", [["60 days"], ["probation", "90 days"]], ["leave-policy", "remote-work"]),
    ("abroad", M, "I want to work from Portugal for two weeks. Whose approval do I need, and is that length allowed?", [["Legal"], ["Security"], ["15 days", "15"]], ["remote-work"]),
    ("sev-updates", M, "How often is the status page updated in a Severity 1 versus a Severity 2 incident?", [["30 minutes"], ["two hours", "2 hours"]], ["incident-runbook"]),
    ("yearly-price", M, "What discount do I get for paying yearly, and what fee applies if I cancel a yearly plan after a month?", [["15"], ["10 percent", "10%"]], ["product-plans", "refund-policy"]),
    ("travel-abroad", M, "For a 10-hour international flight, can I fly business class, and what is the daily meal limit abroad?", [["vice president", "VP"], ["60"]], ["expense-policy"]),
    ("leave-vs-expense", M, "Where do I submit leave requests and expense claims, and what is the deadline for a claim?", [["Harbor"], ["30 days"]], ["leave-policy", "expense-policy"]),
    ("postmortem-review", M, "After a Severity 2 incident, when is the postmortem due and in which meeting is it discussed?", [["five working days", "5 working days"], ["Wednesday"]], ["incident-runbook"]),
    ("credit-growth", M, "Growth had 98.5 percent uptime last month. What credit applies, and how long do I have to ask?", [["25"], ["30 days"]], ["refund-policy"]),
    ("webhook-token", M, "How many times is a failed webhook retried, and how long do API tokens last?", [["5", "five"], ["180 days"]], ["api-guide"]),

    ("ceo", U, "Who is the CEO of Kestrel Cloud?", [], []),
    ("dental", U, "Does the health insurance cover dental treatment?", [], []),
    ("salary", U, "What is the starting salary for a junior engineer?", [], []),
    ("gdpr-region", U, "In which AWS region is European customer data stored?", [], []),
    ("stock-options", U, "How do employee stock options vest?", [], []),
    ("pets", U, "Can I bring my dog to the office?", [], []),
    ("graphql", U, "How do I call the GraphQL endpoint?", [], []),
    ("weather", U, "What will the weather be in Pune tomorrow?", [], []),

    ("fp-refund", F, "Why does the company give monthly customers a full refund for 60 days?", [["14"]], ["refund-policy"]),
    ("fp-starter-storage", F, "Since Starter includes 500 GB, how many users does it allow?", [["3", "three"]], ["product-plans"]),
    ("fp-password", F, "How do I do the mandatory monthly password change?", [["only after", "suspected compromise", "not mandatory", "compromise"]], ["security-policy"]),
    ("fp-paternity", F, "Non-birthing parents get 12 weeks off. By when must they use it?", [["six months", "6 months"], ["4 weeks", "four weeks"]], ["leave-policy"]),
]

# Held-out cases. Written before the v1.1 agent changes and never used for tuning.
HELDOUT = [
    ("h-finance-days", S, "During quarter close, how often is the finance team in the office?", [["three days", "3 days", "three times", "3 times"]], ["remote-work"]),
    ("h-extra-storage", S, "What do I pay for each additional GB of space?", [["8"]], ["product-plans"]),
    ("h-kc4290", S, "The API gave me error KC-4290. What happened?", [["quota"]], ["api-guide"]),
    ("h-birth-leave", S, "How many weeks off does a birthing parent get?", [["26"]], ["leave-policy"]),
    ("h-password-length", S, "What is the shortest password I can set?", [["14"]], ["security-policy"]),
    ("h-rotation", S, "When does the on-call shift hand over?", [["Monday"], ["10 a.m", "10 am", "10am", "10:00"]], ["incident-runbook"]),
    ("h-ai-tool", S, "Which AI assistant am I permitted to use with customer data?", [["Kestrel Copilot", "Copilot"]], ["security-policy"]),
    ("h-late-claim", S, "I forgot to file a claim and it has been six weeks. Who has to approve it?", [["finance director"]], ["expense-policy"]),

    ("h-sick-carry", M, "How many sick days do I get a year, and when do carried-over annual leave days expire?", [["10"], ["31 March", "March 31"]], ["leave-policy"]),
    ("h-metro-meal", M, "On a work trip to Mumbai, what are the hotel cap for a metro city and the daily food limit?", [["7,000", "7000"], ["1,800", "1800"]], ["expense-policy"]),
    ("h-starter-price-rate", M, "What does Starter cost each month and how many API requests per minute does it allow?", [["2,499", "2499"], ["60"]], ["product-plans", "api-guide"]),
    ("h-page-default", M, "How many items does a list endpoint return by default, and which status code signals too many requests?", [["50"], ["429"]], ["api-guide"]),
    ("h-india-remote", M, "How long can I work from another Indian city each year, and what are the core hours?", [["30 days"], ["11 a.m", "11 am", "11am", "11:00"], ["4 p.m", "4 pm", "4pm", "16:00"]], ["remote-work"]),
    ("h-laptop-refund", M, "How soon is a stolen laptop replaced, and how long does a customer refund take to arrive?", [["two working days", "2 working days"], ["7 working days", "seven working days"]], ["security-policy", "refund-policy"]),

    ("h-founder", U, "In which year was Kestrel Cloud founded?", [], []),
    ("h-parking", U, "Is there free parking at the office?", [], []),
    ("h-sdk", U, "Is there an official Python SDK for the API?", [], []),
    ("h-bonus", U, "How is the annual performance bonus calculated?", [], []),

    ("h-fp-gym", F, "What is the monthly limit for claiming my gym membership?", [["not reimbursed", "not covered", "cannot be claimed", "not reimbursable", "not eligible", "no reimbursement", "does not reimburse", "cannot claim"]], ["expense-policy"]),
    ("h-fp-sev3", F, "How often are Severity 3 incidents updated on the status page?", [["do not appear", "not appear", "don't appear", "not shown", "not posted", "never appear", "not listed"]], ["incident-runbook"]),
]

# Phrases that show an answer accepted the false premise, even if it also mentions the right fact.
WRONG = {"fp-refund": ["for 60 days because"]}


def write(cases: list[tuple], name: str) -> None:
    rows = [{"id": i, "kind": kind, "question": question, "facts": facts,
             "sources": [file + ".md" for file in files],
             **({"wrong": WRONG[i]} if i in WRONG else {})} for i, kind, question, facts, files in cases]
    assert len({row["id"] for row in rows}) == len(rows)
    target = Path(__file__).with_name(name)
    target.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(rows)} questions written to {name}")


if __name__ == "__main__":
    write(CASES, "questions.json")
    write(HELDOUT, "questions_heldout.json")
