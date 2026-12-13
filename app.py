import streamlit as st

from self_healing_rag.config import Settings
from self_healing_rag.ingestion import Upload
from self_healing_rag.model_artifacts import ModelCacheError
from self_healing_rag.session_corpus import SessionCorpus


st.set_page_config(
    page_title="Self-Healing RAG",
    page_icon="🔎",
    layout="wide",
)
st.title("Self-Healing RAG Pipeline")
st.caption(
    "LangGraph • FAISS • Per-claim grounding • Citation-aware answers"
)

if "corpus" not in st.session_state:
    st.session_state["corpus"] = SessionCorpus(Settings.from_env())
corpus = st.session_state["corpus"]
st.caption(f"Retrieval mode: {corpus.settings.retrieval_mode}")
if corpus.settings.reranker_enabled:
    st.caption("Local cross-encoder reranking enabled")

uploaded_files = st.file_uploader(
    "Optional documents (.txt, .md, .pdf)",
    type=[suffix.removeprefix(".") for suffix in corpus.settings.supported_file_types],
    accept_multiple_files=True,
)

if uploaded_files and st.button("Rebuild index with uploads", type="primary"):
    with st.spinner("Validating documents and building the index..."):
        update = corpus.ingest([Upload(uploaded.name, uploaded) for uploaded in uploaded_files])
    if update.error:
        st.error(update.error)
    elif update.published:
        st.success("The FAISS index was rebuilt for this session.")
    else:
        st.info("No new documents were added.")
    for item in update.results:
        st.text(f"{item.filename} — {item.message}")

query = st.text_input(
    "Ask a question",
    value="How does the self-healing RAG workflow decide to retry?",
)

if st.button("Run pipeline", type="primary"):
    if not query.strip():
        st.warning("Enter a non-empty question.")
    else:
        with st.spinner(
            "Retrieving, generating, and checking claims..."
        ):
            try:
                result = corpus.runtime().pipeline.run(query)
            except ModelCacheError as exc:
                st.error(str(exc))
                st.stop()
            except Exception:
                st.error("The document index or pipeline could not be opened.")
                st.stop()

        st.subheader("Answer")
        st.write(result.answer)

        columns = st.columns(3)
        columns[0].metric("Status", result.status)
        columns[1].metric("Attempts", result.attempts)
        columns[2].metric("Grounded", result.grounded)

        st.caption(f"Run ID: {result.run_id}")
        if result.agency:
            st.caption(f"{result.agency.workflow.title()} workflow · {result.agency.category} route · "
                       f"{result.agency.covered_tasks}/{result.agency.task_count} tasks covered · "
                       f"{result.agency.tool_calls} tool calls")
            if result.agency.clarification:
                st.info(result.agency.clarification)
        if corpus.settings.telemetry_enabled and corpus.settings.telemetry_redaction_enabled:
            elapsed = sum(event["latency_ms"] for event in result.trace)
            st.caption(f"Graph stages {elapsed:.1f} ms · Model calls {result.model_calls}")

        if result.error:
            st.warning(result.error)
        if result.fallback_reason:
            st.caption(f"Reason: {result.fallback_reason}")

        st.subheader("Sources")
        if result.sources:
            for source in result.sources:
                with st.container(border=True):
                    st.text(f"[{source.chunk_id}] {source.source}")
                    st.text(source.snippet)
        else:
            st.info("No sources are available for this result.")

        st.subheader("Attempt trace")
        if result.attempt_trace:
            for attempt in result.attempt_trace:
                number = attempt.get("attempt", "?")
                with st.expander(f"Attempt {number}"):
                    st.write("Retrieval query changed:", attempt.get("query_changed", False))
                    st.write("Top-k:", attempt.get("top_k", ""))
                    st.write(
                        "Strategy:",
                        attempt.get("strategy", ""),
                    )
                    st.write(
                        "Grounding verdict:",
                        attempt.get("grounding_verdict", ""),
                    )
                    st.write("Decision:", attempt.get("decision", ""))
                    st.write("Model calls:", attempt.get("model_calls", 0))
                    if attempt.get("validation_errors"):
                        st.write("Validation:", attempt["validation_errors"])
                    st.json(attempt.get("retrieved_chunks", []))
        else:
            st.info("No attempt trace is available.")
