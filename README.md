# Self-Healing Agentic RAG

[![Verify](https://github.com/amanbsrepo/Self-Healing-RAG/actions/workflows/verify.yml/badge.svg)](https://github.com/amanbsrepo/Self-Healing-RAG/actions/workflows/verify.yml)
[![Live demo](https://img.shields.io/badge/live-demo-FF4B4B?logo=streamlit&logoColor=white)](https://self-healing-agentic-rag.streamlit.app)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)

Ask questions about your documents and get answers backed by exact quotes. An LLM agent plans the
search, finds the evidence, checks its own answer, and searches again when something is missing.
If the documents do not contain the answer, it is designed to say so instead of guessing.

**[Try the live demo](https://self-healing-agentic-rag.streamlit.app)**

The demo runs on a free model, so it answers only a few questions per day across all visitors. If it is
asleep, wake it with the button on the page.

![The demo answering a two-part question with a quote for each claim](docs/images/demo.png)

**Contents:** [What it is](#what-is-this-project) · [Features](#features) ·
[Architecture](#architecture) · [Results](#results) · [Quick start](#quick-start) ·
[API](#api) · [Project structure](#project-structure) · [Limitations](#limitations)

## What is this project?

**RAG** (retrieval-augmented generation) means that a language model answers from documents you
supply instead of from memory. A simple RAG system searches once and answers once. That causes
three common problems:

- It misses half of a two-part question.
- One poor search leads to a wrong or empty answer.
- Nobody checks whether the document really supports the answer.

This project adds a **self-healing loop**. The agent verifies every claim against the source text.
Failed claims and unanswered parts become feedback for a second search.

### Example

> **Question:** What does Starter cost each month and how many API requests per minute does it allow?
>
> **Answer:** The monthly cost of Starter is INR 2,499. [1] Starter allows 60 API requests per minute. [2]

The two facts are in different documents. The agent split the question, searched for each part, and
cited both sources. This is a real answer from the held-out evaluation.

## Features

- **LLM planning:** splits a question into one to four smaller questions.
- **Tool calling:** the model chooses the search words and the search mode.
- **Hybrid search:** combines keyword search (BM25) with vector search (FAISS).
- **Exact quotes:** code rejects any quote that is not in the retrieved text.
- **Claim checking:** the LLM then judges whether the quotes support each claim.
- **Self-healing:** rejected claims and open questions trigger another search.
- **Limits per question:** caps on time, LLM calls, and searches stop runaway loops.
- **Your own files:** upload PDF, TXT, or Markdown files in the demo.
- **Any OpenAI-compatible model:** use OpenRouter, or run a free local model with Ollama.

## Architecture

```mermaid
flowchart TD
    P["1. Plan the question"] --> R["2. Research"]
    R <--> S[("BM25 + FAISS")]
    R --> A["3. Answer with quotes"]
    A --> V["4. Verify every claim"]
    V -->|Gap found| R
    V -->|All supported| F["Answer with sources"]
    V -->|No attempts left| X["Partial or safe refusal"]
```

1. **Plan.** The LLM breaks the question into self-contained parts.
2. **Research.** The system always searches the user's own words first. The LLM then runs its own searches.
3. **Answer.** The LLM writes short claims and copies a quote for each one.
4. **Verify.** Code checks each quote, then the LLM checks the meaning. Problems go back to step 2.

[LangGraph](https://github.com/langchain-ai/langgraph) runs these steps as a graph. The main code is in
[`self_healing_rag/llm_agent/agent.py`](self_healing_rag/llm_agent/agent.py).

### Tech stack

| Area | Tools |
| --- | --- |
| Agent | LangGraph, native tool calling, versioned prompts |
| Search | FAISS, BM25, reciprocal rank fusion |
| Models | OpenRouter or any OpenAI-compatible API, Ollama for local models |
| Interfaces | Streamlit, FastAPI, command line |
| Quality | pytest, Ruff, GitHub Actions, Docker |

### Offline pipeline

The repository also contains the project's earlier pipeline. It follows fixed rules instead of an
LLM planner, and it runs without a network connection or an API key. The tests and retrieval
benchmarks use it. See the [architecture notes](docs/architecture.md).

## Results

The agent was compared with single-pass RAG, which makes one search and one LLM call. Both used the
same local model, `qwen3:8b`, and the same documents: a made-up company handbook of eight files.

| | Single-pass RAG | Agent |
| --- | ---: | ---: |
| Development set, 40 questions | 29/40 | **35/40** |
| Held-out set, 20 questions | 15/20 | **17/20** |
| Held-out: found every needed document | 13/16 | **16/16** |
| Held-out: median time per question | **4.9 s** | 41.7 s |

- **Held-out** questions were run once, after all changes were final. They were never used for tuning.
- **The first version lost.** It scored 26/40, below single-pass RAG. Studying the errors led to better
  prompts, a guaranteed first search, and more reliable quote matching.
- **The trade-off is time.** The agent makes about seven LLM calls per question instead of one.

The [benchmark report](docs/benchmarks.md) covers every question type, the retrieval experiments, and the
known mistakes. Raw outputs are in [`eval/llm/results/`](eval/llm/results).

## Quick start

You need Python 3.11.

```bash
git clone https://github.com/amanbsrepo/Self-Healing-RAG.git
cd Self-Healing-RAG
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r demo/requirements.txt
cp .env.example .env
```

Then choose a model by editing `.env`.

**Option A: OpenRouter.** Create a key at [openrouter.ai](https://openrouter.ai) and set:

```ini
OPENROUTER_API_KEY=your-key
RAG_LLM_MODEL=openai/gpt-4o-mini
```

**Option B: a free local model.** Install [Ollama](https://ollama.com), run `ollama pull qwen3:8b`, and set:

```ini
OPENROUTER_API_KEY=ollama
RAG_LLM_BASE_URL=http://127.0.0.1:11434/v1
RAG_LLM_MODEL=qwen3:8b
RAG_LLM_REASONING=off
RAG_LLM_DEADLINE=180
```

Start the demo:

```bash
streamlit run demo/streamlit_app.py
```

Try a sample question, or choose **Upload my own**. With a hosted model, your question and the
matching passages are sent to the provider, so do not upload private documents.

## API

The FastAPI service offers the agent at `POST /api/v1/agent`. It is off by default because it uses a
paid or rate-limited model.

```bash
pip install -r requirements-offline.lock -r requirements-api.lock
export OPENROUTER_API_KEY=your-key API_LLM_ENABLED=true
python -m self_healing_rag.api.main
```

```bash
curl http://127.0.0.1:8000/api/v1/agent \
  -H 'Content-Type: application/json' \
  -d '{"question": "What does FAISS do in the project?"}'
```

The response contains the answer, claims with quotes, the plan, and token usage. Interactive docs are at
`http://127.0.0.1:8000/docs`. `API_LLM_DAILY_LIMIT` caps the questions answered per day.

For Docker, authentication, and the other endpoints, see the [deployment guide](docs/deployment.md).

## Tests and evaluation

```bash
pip install -r requirements-offline.lock -r requirements-api.lock
python scripts/test_offline.py -q -m "not real_models"   # needs no API key
ruff check .

python eval/llm/run_llm_eval.py --limit 3        # quick check with your model
python eval/llm/run_llm_eval.py --set heldout    # full held-out set
```

GitHub Actions runs the offline tests and a Docker check on every push.

## Project structure

```text
self_healing_rag/      Main Python package
  llm_agent/           LLM agent: workflow, prompts, and model client
  retrieval/           BM25, hybrid search, and reranking
  agents/              Rule-based planning for the offline pipeline
  api/                 FastAPI service
  observability/       Optional tracing
demo/                  Streamlit demo of the LLM agent
app.py, main.py        Web and command-line apps for the offline pipeline
eval/llm/              Agent evaluation: documents, questions, runner, and results
eval/datasets/         Data for the offline benchmarks
tests/                 Automated tests
docs/                  Architecture, benchmarks, deployment, and offline demo
```

## Limitations

- **It can still be wrong.** In one held-out test the agent invented a founding year and its own check
  accepted it. Verification lowers this risk but does not remove it.
- **False assumptions are hard.** It handled one of two such held-out questions correctly.
- **It is slower** than single-pass RAG, as the results show.
- **The evaluation is small.** It uses 60 questions, one local model, and made-up documents.
- **Scanned PDFs are not supported.** A PDF must contain selectable text.

## More documentation

- [Architecture and design](docs/architecture.md)
- [Benchmarks](docs/benchmarks.md)
- [Deployment](docs/deployment.md)
- [Offline demo](docs/demo.md)
- [Tracing and privacy](docs/observability.md)
