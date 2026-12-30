"""Public demo of the LLM agent. Run: streamlit run demo/streamlit_app.py"""
import os
import sys
import tempfile
from datetime import date
from pathlib import Path
from threading import Lock
from uuid import uuid4

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from self_healing_rag.llm_agent import ChatClient, LLMSettings  # noqa: E402
from self_healing_rag.llm_agent.agent import sources  # noqa: E402
from self_healing_rag.llm_agent.factory import (  # noqa: E402
    build_agent, documents_from_folder, documents_from_uploads, index_settings,
)

SAMPLES = [
    "For the Growth plan, what is the monthly price and the API rate limit?",
    "I'm on Starter. Do I get automatic backups, and can I claim a credit after an outage?",
    "Since Starter includes 500 GB, how many users does it allow?",
    "Who is the CEO of Kestrel Cloud?",
]
STATUS = {"answered": "✅ Verified", "partial": "🟡 Partly answered", "abstained": "⚪ Not in documents",
          "rejected": "⛔ Rejected", "error": "🔴 Error"}

st.set_page_config(page_title="Self-Healing Agentic RAG", page_icon="🔎", layout="wide")
load_dotenv(ROOT / ".env")
try:
    for name in ("OPENROUTER_API_KEY", "RAG_LLM_MODEL", "RAG_LLM_BASE_URL", "RAG_LLM_REASONING",
                 "RAG_LLM_DEADLINE", "DEMO_DAILY_LIMIT", "DEMO_SESSION_LIMIT"):
        if name in st.secrets:
            os.environ[name] = str(st.secrets[name])
except FileNotFoundError:
    pass  # No secrets file. Local runs use .env.


class DailyLimit:
    """Cap spending across all visitors. The count resets each day or when the app restarts."""
    def __init__(self, limit):
        self.limit, self.day, self.used, self.lock = limit, date.today(), 0, Lock()

    def take(self):
        with self.lock:
            if self.day != date.today():
                self.day, self.used = date.today(), 0
            if self.used >= self.limit:
                return False
            self.used += 1
            return True


@st.cache_resource
def shared():
    settings = LLMSettings.from_env()
    return (ChatClient(settings) if settings else None,
            DailyLimit(int(os.getenv("DEMO_DAILY_LIMIT", "150"))))


@st.cache_resource
def sample_agent():
    settings = index_settings(Path(tempfile.mkdtemp(prefix="rag-sample-")), "demo-sample")
    return build_agent(shared()[0], settings, documents_from_folder(ROOT / "eval/llm/corpus", settings))


client, daily = shared()
st.title("🔎 Self-Healing Agentic RAG")
st.caption("An LLM agent plans the search, calls retrieval tools, answers with exact quotes, "
           "then checks every claim and searches again if something is missing.")
if client is None:
    st.error("Set OPENROUTER_API_KEY in .env or in the app's secrets to use the demo.")
    st.stop()

with st.sidebar:
    st.header("Documents")
    choice = st.radio("Source", ["Sample company handbook", "Upload my own"])
    agent = None
    if choice == "Sample company handbook":
        agent = sample_agent()
        with st.expander("View the sample documents"):
            for path in sorted((ROOT / "eval/llm/corpus").glob("*.md")):
                st.markdown(path.read_text(encoding="utf-8"))
                st.divider()
    else:
        st.caption("Uploads are sent to the model provider. Do not upload private documents.")
        files = st.file_uploader("PDF, TXT, or Markdown", type=["pdf", "txt", "md"], accept_multiple_files=True)
        if files:
            key = tuple((item.name, item.file_id) for item in files)
            if st.session_state.get("upload_key") != key:
                try:
                    settings = index_settings(Path(tempfile.mkdtemp(prefix="rag-upload-")), f"session-{uuid4().hex}",
                                              max_upload_bytes=5 * 1024 * 1024, max_corpus_documents=10)
                    documents = documents_from_uploads([(item.name, item.getvalue()) for item in files], settings)
                    st.session_state["upload_agent"] = build_agent(client, settings, documents)
                    st.session_state["upload_key"] = key
                except ValueError as exc:
                    st.error(str(exc))
            if st.session_state.get("upload_key") == key:
                agent = st.session_state["upload_agent"]
    st.caption(f"Model: {client.settings.model}")

if choice == "Sample company handbook":
    st.write("Try one:")
    for column, sample in zip(st.columns(len(SAMPLES)), SAMPLES):
        if column.button(sample, width="stretch"):
            st.session_state["question"] = sample
question = st.text_input("Question", key="question", max_chars=500)

if st.button("Ask", type="primary", disabled=agent is None):
    used = st.session_state.get("used", 0)
    if not question.strip():
        st.warning("Enter a question.")
    elif used >= int(os.getenv("DEMO_SESSION_LIMIT", "15")):
        st.warning("You have reached this session's question limit.")
    elif not daily.take():
        st.warning("The demo has reached today's limit. Please come back tomorrow.")
    else:
        st.session_state["used"] = used + 1
        with st.spinner("Planning, searching, and verifying..."):
            st.session_state["result"] = agent.run(question)

result = st.session_state.get("result")
if result:
    st.subheader(result.question)
    st.write(result.answer.replace("$", "\\$"))
    if result.error:
        st.caption(f"Reason: {result.error}")
    cells = st.columns(6)
    cells[0].metric("Status", STATUS[result.status])
    cells[1].metric("Attempts", result.attempts)
    cells[2].metric("Tool calls", result.tool_calls)
    cells[3].metric("LLM calls", result.llm_calls)
    cells[4].metric("Time", f"{result.latency_ms / 1000:.1f} s")
    cells[5].metric("Cost", f"${result.cost_usd:.5f}" if result.cost_usd is not None else "n/a")
    if result.claims:
        st.subheader("Evidence")
        numbers = {name: number for number, name in enumerate(sources(result.claims), 1)}
        for claim in result.claims:
            with st.container(border=True):
                st.text(claim.text)
                for item in dict.fromkeys(claim.evidence):  # Models may repeat a quote.
                    st.caption(f"[{numbers[item.source]}] {item.source}")
                    st.text(f"“{item.quote}”")
    st.subheader("How the agent worked")
    for number, step in enumerate(result.steps, 1):
        with st.expander(f"{number}. {step['step'].replace('_', ' ').title()}"
                         + (f": {step['query']} ({step['mode']})" if step.get("query") else "")):
            st.json({key: value for key, value in step.items() if key != "step"})
