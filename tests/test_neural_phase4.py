import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from self_healing_rag.config import PROJECT_ROOT, Settings
from self_healing_rag.critic import Critic
from self_healing_rag.index_store import IndexSpec, SnapshotError, SnapshotStore
from self_healing_rag.llm import StubBackend
from self_healing_rag.model_artifacts import ARTIFACTS, EMBEDDING_MODEL, ModelCacheError, cached_path
from self_healing_rag.models import Chunk, RetrievedChunk, RetrievalProvenance
from self_healing_rag.pipeline import RAGPipeline
from self_healing_rag.retrieval.reranker import CrossEncoderReranker, RerankError
from self_healing_rag.retriever import FAISSRetriever, HashingEmbedder, SentenceTransformerEmbedder
from self_healing_rag.runtime import build_runtime


def _hit(name, rank):
    return RetrievedChunk(
        Chunk(name, f"Synthetic evidence {name}.", f"{name}.md"), 0.03,
        RetrievalProvenance("snapshot", rank, rank, 0.4, rank, 2.5, 0.03),
    )


def test_embedding_shape_normalization_and_batch_size(monkeypatch):
    calls = []

    def encode(texts, **kwargs):
        calls.append(kwargs)
        return np.full((len(texts), 384), 5.0)

    model = SimpleNamespace(encode=encode)
    monkeypatch.setattr("self_healing_rag.retriever.load_model", lambda *_: model)
    embedder = SentenceTransformerEmbedder(EMBEDDING_MODEL, batch_size=5)
    vectors = embedder.encode(["alpha", "beta"])
    assert vectors.shape == (2, 384) and vectors.dtype == np.float32
    assert np.linalg.norm(vectors, axis=1) == pytest.approx([1, 1])
    assert embedder.encode([]).shape == (0, 384)
    assert len(calls) == 1 and calls[0]["batch_size"] == 5


@pytest.mark.parametrize("vectors", [
    np.ones((1, 99)), np.full((1, 384), np.nan), np.empty((0, 384)),
    np.zeros((1, 384)), np.full((1, 384), 1j), np.full((1, 384), 1e30),
])
def test_invalid_neural_vectors_are_rejected(monkeypatch, vectors):
    model = SimpleNamespace(encode=lambda *a, **k: vectors)
    monkeypatch.setattr("self_healing_rag.retriever.load_model", lambda *_: model)
    with pytest.raises(ValueError):
        SentenceTransformerEmbedder(EMBEDDING_MODEL).encode(["alpha"])


def test_embedding_requires_an_approved_revision():
    with pytest.raises(ValueError, match="Unapproved"):
        SentenceTransformerEmbedder(EMBEDDING_MODEL, revision="main")


def test_cache_detects_missing_and_modified_artifacts(tmp_path):
    original = ARTIFACTS["embedding"]
    payload = b"test only"
    digest = hashlib.sha256(payload).hexdigest()
    artifact = replace(original, files=("model.safetensors",), weights_sha256=digest)
    with pytest.raises(ModelCacheError, match="missing"):
        cached_path(artifact, tmp_path)
    path = artifact.path(tmp_path)
    path.mkdir(parents=True)
    weights = path / "model.safetensors"
    weights.write_bytes(payload)
    (path / "artifact.json").write_text(json.dumps({
        "model_id": artifact.model_id, "revision": artifact.revision,
        "files": {"model.safetensors": digest},
    }))
    assert cached_path(artifact, tmp_path) == path
    weights.write_bytes(b"corruption")
    with pytest.raises(ModelCacheError, match="SHA-256"):
        cached_path(artifact, tmp_path)


def test_snapshot_rebuilds_for_embedding_revision_and_configuration(tmp_path):
    store = SnapshotStore(tmp_path / "snapshots", "test")
    spec = IndexSpec("fake-neural", 512, embedding_revision="revision-a",
                     embedding_options={"batch_size": 1})
    chunks = [Chunk("one", "A test index passage.", "fixture.md")]

    def retriever(active_spec):
        return FAISSRetriever(
            tmp_path / "index.bin", tmp_path / "chunks.json", active_spec.embedding_model,
            HashingEmbedder(), store=store, spec=active_spec,
        )

    initial = retriever(spec)
    initial.build(chunks)
    changed_spec = replace(spec, embedding_revision="revision-b", embedding_options={"batch_size": 2})
    with pytest.raises(SnapshotError, match="configuration"):
        store.current(changed_spec)
    changed = retriever(changed_spec)
    changed.build_or_load(chunks)
    assert changed.snapshot.snapshot_id != initial.snapshot.snapshot_id
    assert changed.snapshot.chunks == initial.snapshot.chunks
    manifest = json.loads((changed.snapshot.path / "manifest.json").read_bytes())
    assert manifest["embedding_revision"] == "revision-b"
    assert manifest["embedding_options"] == {"batch_size": 2}


def test_bm25_and_hashing_inference_require_no_heavy_imports(tmp_path):
    code = """
import importlib.abc, sys
from pathlib import Path
class RejectML(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers', 'sentence_transformers'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, RejectML())
from self_healing_rag.config import Settings
from self_healing_rag.runtime import build_runtime
root = Path(sys.argv[1])
(root / 'notes.md').write_text('The synthetic observatory opens at noon.')
for mode, embedding in [('bm25', 'sentence_transformers'), ('vector', 'hashing')]:
    settings = Settings(data_dir=root, documents_dir=root, index_path=root / 'old.bin',
        retrieval_mode=mode, embedding_backend=embedding, llm_provider='stub')
    result = build_runtime(settings, include_builtin_documents=False).pipeline.run(
        'When does the synthetic observatory open?')
    assert result.grounded
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", code, str(tmp_path)], cwd=PROJECT_ROOT,
        env={"OMP_NUM_THREADS": "1", "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"},
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr


def test_rerank_preserves_candidate_metadata_and_keeps_original_order_in_ties(monkeypatch):
    ranker = CrossEncoderReranker.from_settings(Settings())
    candidates = [_hit("a", 1), _hit("b", 2), _hit("c", 3)]
    monkeypatch.setattr(ranker, "score", lambda *_: np.array([-3.0, 8.0, 8.0]))
    ranked = ranker.rerank("Which one?", candidates)
    assert [item.id for item in ranked] == ["b", "c", "a"]
    assert [item.provenance.candidate_rank for item in ranked] == [2, 3, 1]
    assert [item.provenance.reranked_rank for item in ranked] == [1, 2, 3]
    assert ranked[0].chunk is candidates[1].chunk
    assert ranked[0].score == candidates[1].score
    assert ranked[0].provenance.rrf_score == candidates[1].provenance.rrf_score
    assert ranked[0].provenance.snapshot_id == "snapshot"


@pytest.mark.parametrize("scores", [np.array([np.nan]), np.ones((1, 1)), np.array([]), np.array([1j])])
def test_rerank_rejects_nonfinite_or_invalid_scores(monkeypatch, scores):
    ranker = CrossEncoderReranker.from_settings(Settings())
    monkeypatch.setattr(ranker, "score", lambda *_: scores)
    with pytest.raises(RerankError, match="invalid_scores"):
        ranker.rerank("query", [_hit("a", 1)])


def test_empty_reranker_does_not_load_the_model(monkeypatch):
    ranker = CrossEncoderReranker.from_settings(Settings())
    monkeypatch.setattr(ranker, "score", lambda *_: pytest.fail("Empty candidates triggered inference"))
    assert ranker.rerank("query", []) == []


def _runtime(tmp_path, **kwargs):
    docs = tmp_path / "docs"
    docs.mkdir()
    for name in "abc":
        (docs / f"{name}.md").write_text(f"The {name} test observatory operates a violet lamp.")
    settings = Settings(
        data_dir=tmp_path, documents_dir=docs, index_path=tmp_path / "legacy.bin",
        embedding_backend="hashing", retrieval_mode="hybrid", reranker_enabled=True, **kwargs,
    )
    return build_runtime(settings, include_builtin_documents=False)


def test_bounded_shortlist_and_final_top_k(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, max_top_k=2, rerank_candidate_k=9)
    calls = []

    def score(query, texts):
        calls.append((query, len(texts)))
        return np.arange(len(texts))

    monkeypatch.setattr(runtime.retriever.reranker, "score", score)
    view = runtime.retriever.pin()
    query = "observatory violet lamp"
    profile = view.profile(query, 1)
    base = runtime.retriever.pin(rerank=False)
    assert [hit.id for hit in profile.pre_rerank] == [hit.id for hit in base.search(query, 2)]
    assert calls == [(query, 2)]
    assert len(profile.hits) == 1 and profile.rerank_status == "applied"


def test_missing_reranker_is_an_explicit_retrieval_failure(tmp_path):
    runtime = _runtime(tmp_path, model_cache_dir=tmp_path / "empty-cache")
    result = runtime.pipeline.run("What kind of lamp does the observatory operate?")
    assert result.fallback_reason == "retrieval_error"
    assert result.failure_code == "reranker_model_unavailable"
    assert result.model_calls == 0 and result.sources == []
    assert result.attempt_trace[0]["rerank_status"] == "failed"


def test_reranker_cannot_publish_after_request_deadline(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, request_deadline_seconds=0.2)
    started, release = Event(), Event()

    def slow(_query, texts):
        started.set()
        release.wait(timeout=2)
        return np.zeros(len(texts))

    monkeypatch.setattr(runtime.retriever.reranker, "score", slow)
    try:
        result = runtime.pipeline.run("What lamp does the observatory use?")
    finally:
        release.set()
    assert started.is_set()
    assert result.fallback_reason == "budget_exhausted" and result.model_calls == 0
    assert result.citations == [] and result.attempt_trace[0]["rerank_status"] == "incomplete"


def test_reranking_participates_in_retries_and_preserves_evidence(tmp_path, monkeypatch):
    runtime = _runtime(tmp_path, top_k=1, max_top_k=2)
    queries = []

    def score(query, texts):
        queries.append(query)
        return np.zeros(len(texts))

    monkeypatch.setattr(runtime.retriever.reranker, "score", score)

    class RetryStub(StubBackend):
        attempts = 0

        def generate_answer(self, query, chunks):
            self.attempts += 1
            if self.attempts == 1:
                return "A made-up claim is unsupported."
            assert query == question
            return super().generate_answer(query, chunks)

    question = "What lamp does the test observatory operate?"
    backend = RetryStub()
    pipeline = RAGPipeline(runtime.settings, runtime.retriever.pin(), backend, Critic(backend))
    result = pipeline.run(question)
    assert result.grounded and result.attempts == 2 and queries == [question, question]
    assert {attempt["rerank_status"] for attempt in result.attempt_trace} == {"applied"}
    assert {citation.chunk_id for citation in result.citations} <= {
        chunk.id for chunk in runtime.retriever.snapshot.chunks
    }
