# Local demo walkthrough

Use Python 3.11 with the [project environment](../README.md#quickstart) active.
Run from the repository root. This setup isolates demo documents and indexes
from the workspace's normal local corpus. All sample passages are synthetic.

```bash
export RAG_DEMO_ROOT="$(mktemp -d)"
mkdir -p "$RAG_DEMO_ROOT/documents"
printf '%s\n' 'The Marlin depot closes at dusk.' > "$RAG_DEMO_ROOT/documents/marlin.md"
printf '%s\n' 'The Onyx valve uses a ceramic handle.' > "$RAG_DEMO_ROOT/documents/onyx.md"

export LLM_PROVIDER=stub EMBEDDING_BACKEND=hashing RETRIEVAL_MODE=hybrid
export RAG_WORKFLOW=agentic RERANKER_ENABLED=false
export TELEMETRY_ENABLED=false LANGSMITH_ENABLED=false
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
export DATA_DIR="$RAG_DEMO_ROOT/data" DOCUMENTS_DIR="$RAG_DEMO_ROOT/documents"
export FAISS_INDEX_PATH="$RAG_DEMO_ROOT/data/unused.faiss"
export CHUNKS_METADATA_PATH="$RAG_DEMO_ROOT/data/chunks.json"
export SNAPSHOT_STORAGE_DIR="$RAG_DEMO_ROOT/data/snapshots"
export CORPUS_STORAGE_DIR="$RAG_DEMO_ROOT/data/corpora"
export CORPUS_ID=portfolio-demo
```

## CLI

Show simple retrieval, then the compound workflow. Explain the cited evidence
and whether the answer covers both information requirements.

```bash
python main.py --workflow direct "When does the Marlin depot close?"
python main.py --workflow agentic "When does the Marlin depot close and what handle does the Onyx valve use?"
python main.py --workflow agentic "Where do humpback whales migrate?"
```

## Streamlit

```bash
streamlit run app.py --server.address=127.0.0.1 --server.port=8501 --browser.gatherUsageStats=false
```

Open [the local UI](http://127.0.0.1:8501). Upload the two synthetic
Markdown files created above and select **Rebuild index with uploads**.
Use the compound CLI question to show synthesis, citations, and attempt details.
The Streamlit session receives uploads independently of the CLI corpus.

## FastAPI and Swagger

The demo API uses its built-in sample documents. Start it in a shell where
you ran the setup above. Stop any service already using port 8000.

```bash
API_HOST=127.0.0.1 API_PORT=8000 API_DEMO_MODE=true API_AUTH_MODE=none \
  API_ALLOW_INGESTION=false API_EMBEDDING_BACKEND=hashing API_RERANKER_ENABLED=false \
  API_LOCAL_TELEMETRY=false API_DATA_DIR="$RAG_DEMO_ROOT/api" \
  python -m self_healing_rag.api.main
```

Open [Swagger UI](http://127.0.0.1:8000/docs), or run:

```bash
curl --fail-with-body http://127.0.0.1:8000/ready
curl --fail-with-body http://127.0.0.1:8000/api/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What does FAISS do in the project?","workflow":"direct","retrieval_mode":"hybrid"}'
```

## Docker

```bash
docker compose --env-file /dev/null up --build
```

Compose publishes only to host loopback. Rerun the API example at port 8000.
The first build may need the public base image and dependency wheels. The
container uses offline stub generation and a named data volume. Stop it
with `docker compose --env-file /dev/null stop`.

For a live interview, start with the hashing setup. The cached neural models
can be a separate local segment. Their artifacts total about 183 MB, and the
measured embedding worker took about 2.9 seconds to reach API readiness in the
cold synthetic load run. Public hosting requires separate approval and
operator controls for authentication, TLS, egress, persistent storage, and
resource use. No public demo URL is supplied.
