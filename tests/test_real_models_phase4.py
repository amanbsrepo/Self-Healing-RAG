"""Opt-in tests. The suite loads the two pinned artifacts from cache only."""
import json
import os
import subprocess
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from self_healing_rag.config import PROJECT_ROOT, Settings
from self_healing_rag.ingestion import Upload
from self_healing_rag.local_models import load_model
from self_healing_rag.model_artifacts import ARTIFACTS, MODEL_CACHE, cached_path
from self_healing_rag.retrieval.reranker import CrossEncoderReranker
from self_healing_rag.retriever import SentenceTransformerEmbedder
from self_healing_rag.runtime import build_runtime
from self_healing_rag.session_corpus import SessionCorpus


pytestmark = [
    pytest.mark.real_models,
    pytest.mark.skipif(os.getenv("RAG_RUN_REAL_MODELS") != "1", reason="Requires cached ML artifacts and explicit opt-in"),
]


@pytest.fixture(scope="module")
def cache():
    root = Path(os.getenv("RAG_TEST_MODEL_CACHE", str(MODEL_CACHE)))
    for artifact in ARTIFACTS.values():
        cached_path(artifact, root)
    return root


def test_real_cached_embedding_and_cross_encoder_on_cpu(cache):
    artifact = ARTIFACTS["embedding"]
    first = load_model("embedding", artifact, cache, "cpu")
    assert load_model("embedding", artifact, cache, "cpu") is first
    embedder = SentenceTransformerEmbedder(artifact.model_id, cache=cache, batch_size=2)
    texts = ["The Juniper beacon uses a violet lamp.", "A bakery sells sourdough bread."]
    vectors = embedder.encode(texts)
    assert vectors.shape == (2, 384) and np.isfinite(vectors).all()
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1, 1], abs=1e-6)
    query = "What color lamp does the Juniper beacon use?"
    scores = CrossEncoderReranker.from_settings(Settings(model_cache_dir=cache)).score(query, texts)
    assert scores.shape == (2,) and np.isfinite(scores).all() and scores[0] > scores[1]


def test_real_neural_snapshot_rebuild_and_cached_restore(cache, tmp_path):
    docs = tmp_path / "documents"
    docs.mkdir()
    (docs / "north.md").write_text("The North gate uses a red lamp.")
    (docs / "south.md").write_text("The South gate uses an amber lamp.")
    settings = Settings(
        data_dir=tmp_path, documents_dir=docs, index_path=tmp_path / "legacy.bin",
        embedding_backend="hashing", model_cache_dir=cache,
    )
    hashing = build_runtime(settings, include_builtin_documents=False).retriever.snapshot
    neural_settings = replace(settings, embedding_backend="sentence_transformers")
    neural = build_runtime(neural_settings, include_builtin_documents=False).retriever.snapshot
    assert hashing.snapshot_id != neural.snapshot_id
    assert hashing.chunks == neural.chunks and hashing.index.d == 512 and neural.index.d == 384
    manifest = json.loads((neural.path / "manifest.json").read_bytes())
    assert manifest["embedding_revision"] == ARTIFACTS["embedding"].revision
    assert build_runtime(neural_settings, include_builtin_documents=False).retriever.snapshot.snapshot_id == (
        neural.snapshot_id
    )
    changed = replace(neural_settings, embedding_batch_size=2)
    assert build_runtime(changed, include_builtin_documents=False).retriever.snapshot.snapshot_id != (
        neural.snapshot_id
    )


def test_real_hybrid_reranking_is_session_isolated(cache, tmp_path):
    settings = Settings(
        data_dir=tmp_path, index_path=tmp_path / "legacy.bin", llm_provider="stub",
        embedding_backend="sentence_transformers", retrieval_mode="hybrid", reranker_enabled=True,
        model_cache_dir=cache,
    )
    first, second = SessionCorpus(settings), SessionCorpus(settings)
    assert first.ingest([Upload("observatory.md", BytesIO(b"The Juniper access code is JN-1492."))]).published
    assert second.ingest([Upload("observatory.md", BytesIO(b"The Juniper access code is JN-7531."))]).published
    question = "What is the Juniper access code?"
    for session, allowed, forbidden in ((first, "JN-1492", "JN-7531"), (second, "JN-7531", "JN-1492")):
        runtime = session.runtime()
        result = runtime.pipeline.run(question)
        assert result.grounded and allowed in result.answer and forbidden not in result.answer
        assert result.attempt_trace[0]["rerank_status"] == "applied"
        assert {hit["snapshot_id"] for hit in result.attempt_trace[0]["retrieved_chunks"]} == {
            runtime.retriever.snapshot.snapshot_id,
        }


def _environment(cache, tmp_path):
    return {
        "PYTHON_DOTENV_DISABLED": "1", "LLM_PROVIDER": "stub",
        "EMBEDDING_BACKEND": "sentence_transformers", "RETRIEVAL_MODE": "hybrid",
        "RERANKER_ENABLED": "true", "MODEL_CACHE_DIR": str(cache), "MODEL_DEVICE": "cpu",
        "DATA_DIR": str(tmp_path), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false", "OMP_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    }


def test_real_cli_offline_smoke(cache, tmp_path):
    code = """
import sys
def guard(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.sendto'}:
        raise AssertionError('Unexpected network access')
sys.addaudithook(guard)
from dataclasses import replace
from self_healing_rag.config import Settings
from self_healing_rag.runtime import build_runtime
hashing = replace(Settings.from_env(), embedding_backend='hashing', reranker_enabled=False)
assert build_runtime(hashing).pipeline.run('Which FAISS index type does the project create?').grounded
from self_healing_rag.cli import main
raise SystemExit(main(['--verbose', 'Which FAISS index type does the project create?']))
"""
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=PROJECT_ROOT,
        env=_environment(cache, tmp_path), capture_output=True, text=True, timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Status: grounded" in completed.stdout and "IndexFlatIP" in completed.stdout
    assert '"rerank_status": "applied"' in completed.stdout


def test_real_streamlit_offline_smoke(cache, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    for key, value in _environment(cache, tmp_path).items():
        monkeypatch.setenv(key, value)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=25).run()
    app.text_input[0].set_value("Which FAISS index type does the project create?")
    app.button[0].click().run()
    assert not app.exception and app.metric[0].value == "grounded"
    assert "Local cross-encoder reranking enabled" in [item.value for item in app.caption]
