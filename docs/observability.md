# Observability and privacy

Telemetry is disabled by default. Local mode writes bounded, redacted JSON
events. Events correlate a request with retrieval, generation, citation
checks, decisions, model-worker timing, and agentic task activity. The exporter
allowlists metadata such as counts, timings, result codes, and generated
identifiers. Queries, source text, draft answers, and credentials are excluded.
An exporter failure does not invalidate a completed RAG response.

To enable local telemetry for the CLI, use
`TELEMETRY_ENABLED=true TELEMETRY_BACKEND=local` with the
[offline demo environment](demo.md). Set `TELEMETRY_DIR` for the destination
and `TELEMETRY_RETENTION` for file retention. The default is
`data/telemetry` for the default data directory. For the HTTP service, use
`API_LOCAL_TELEMETRY=true`. The HTTP service supports local tracing only.

The optional LangSmith integration maps the same redacted metadata to explicit
client spans. The CLI and Streamlit use `TELEMETRY_ENABLED=true`,
`TELEMETRY_BACKEND=langsmith`, `LANGSMITH_ENABLED=true`, and
`LANGSMITH_PROJECT` when configured for this backend. Credentials belong in a
local secret store. The in-process exporter has a bounded queue, so delivery
can drop under saturation. The adapter is tested with mocked transport.
Live delivery requires separate authorization and a synthetic test corpus.

Keep generated events and logs off the release branch. Even allowlisted
metadata can contain workload timing and identifiers.
