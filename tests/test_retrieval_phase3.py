import json
import math
import os
import socket
import subprocess
import sys
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest

from self_healing_rag.config import PROJECT_ROOT, RETRIEVAL_MODES, Settings
from self_healing_rag.critic import Critic
from self_healing_rag.ingestion import Upload
from self_healing_rag.llm import StubBackend
from self_healing_rag.models import Chunk, RetrievedChunk, RetrievalProvenance
from self_healing_rag.pipeline import RAGPipeline
from self_healing_rag.retrieval.bm25 import BM25Index, tokenize
from self_healing_rag.retrieval.fusion import fuse
from self_healing_rag.retrieval.hybrid import StrategyRetriever
from self_healing_rag.retrieval_benchmark import load_challenge, main
from self_healing_rag.retrieval_evaluation import retrieval_metrics
from self_healing_rag.runtime import build_runtime
from self_healing_rag.session_corpus import SessionCorpus


def chunk(name, text):
    return Chunk(name, text, f"{name}.md")


def lexical(*chunks):
    return BM25Index(chunks, fingerprint="fixture", k1=1.2, b=0.75)


def test_bm25_scores_match_hand_calculated_term_frequency_and_length():
    index = lexical(chunk("long", "alpha alpha beta"), chunk("short", "alpha"))
    a, b = index.search("alpha alpha", 2)
    idf = math.log1p(0.5 / 2.5)
    assert a.id == "short" and b.id == "long"
    assert a.score == pytest.approx(idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 / 2)))
    assert b.score == pytest.approx(idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2)))
    assert index.search("alpha", 2) == index.search("alpha alpha", 2)


def test_tokenization_preserves_identifiers_and_normalizes_case_and_dash():
    assert tokenize(" NXB‑2047, PYTHON3.11; tls_cert! ÉLAN ") == [
        "nxb-2047", "nxb", "2047", "python3.11", "python3", "11", "tls_cert", "tls", "cert", "élan",
    ]
    exact = chunk("exact", "NXB‑2047 indicates an open guard.")
    index = lexical(chunk("other", "NXB-2041 indicates 2047 sensor cycles."), exact)
    assert index.search("nxb-2047", 1)[0].chunk == exact


def test_bm25_zero_results_and_deterministic_ties():
    index = lexical(chunk("b", "same token"), chunk("a", "same token"))
    assert [hit.id for hit in index.search("same", 3)] == ["a", "b"]
    assert index.search("☆☆", 2) == index.search("unknown", 2) == []
    assert index.search("same", 0) == lexical().search("same", 2) == []


def test_bm25_rejects_duplicate_ids():
    with pytest.raises(ValueError, match="unique"):
        lexical(chunk("x", "one"), chunk("x", "two"))


def test_rrf_hand_calculated_scores_deduplication_and_provenance():
    a = RetrievedChunk(chunk("a", "Alpha"), 0.91)
    b = RetrievedChunk(chunk("b", "Beta"), 0.72)
    c = RetrievedChunk(chunk("c", "Gamma"), 24.5)
    results = fuse([a, b, b], [c, RetrievedChunk(a.chunk, 10.0)], k=4,
                   rank_constant=10, snapshot_id="snapshot")
    assert [hit.id for hit in results] == ["a", "c", "b"]
    assert [hit.score for hit in results] == pytest.approx([1 / 11 + 1 / 12, 1 / 11, 1 / 12])
    assert results[0].provenance == RetrievalProvenance(
        "snapshot", 1, 1, 0.91, 2, 10.0, 1 / 11 + 1 / 12,
    )
    assert results[1].provenance.vector_rank is None
    assert results[2].provenance.bm25_rank is None


def test_rrf_ties_and_empty_rankings():
    a = RetrievedChunk(chunk("a", "Alpha"), 0.4)
    b = RetrievedChunk(chunk("b", "Beta"), 0.5)
    options = {"k": 2, "rank_constant": 60, "snapshot_id": "snapshot"}
    assert [item.id for item in fuse([b, a], [a, b], **options)] == ["a", "b"]
    assert [item.id for item in fuse([], [b, a], **options)] == ["b", "a"]
    assert fuse([], [], **options) == []
    with pytest.raises(ValueError, match="positive"):
        fuse([], [], **(options | {"rank_constant": 0}))


def test_rrf_rejects_mixed_snapshot_or_conflicting_chunk():
    a = RetrievedChunk(chunk("a", "Alpha"), 0.4, RetrievalProvenance("other", 1))
    with pytest.raises(ValueError, match="different snapshots"):
        fuse([a], [], k=2, rank_constant=1, snapshot_id="snapshot")
    with pytest.raises(ValueError, match="different evidence"):
        fuse([replace(a, provenance=None)], [RetrievedChunk(chunk("a", "Different"), 0.7)],
             k=2, rank_constant=1, snapshot_id="snapshot")


@pytest.fixture
def settings(tmp_path):
    docs = tmp_path / "documents"
    docs.mkdir()
    return Settings(
        data_dir=tmp_path, documents_dir=docs,
        index_path=tmp_path / "unused-index.bin", chunks_path=tmp_path / "unused-chunks.json",
        embedding_backend="hashing", llm_provider="stub",
    )


def put_documents(settings):
    for i in range(6):
        (settings.documents_dir / f"fixture-{i}.md").write_text(
            f"The Juniper beacon fixture code is JNP-{100 + i}."
        )


def test_hybrid_uses_independent_candidate_limits_and_pinned_chunk_ids(settings):
    put_documents(settings)
    configured = replace(settings, retrieval_mode="hybrid", retrieval_candidate_k=2, max_top_k=3)
    runtime = build_runtime(configured, include_builtin_documents=False)
    snapshot = runtime.retriever.snapshot
    item_ids = {item.id for item in snapshot.chunks}
    hybrid = runtime.retriever.pin()
    results = hybrid.profile("Juniper beacon", 80)
    assert results.vector_candidates == results.bm25_candidates == 2
    assert len(results.hits) <= 3
    assert len({hit.id for hit in results.hits}) == len(results.hits)
    for mode in RETRIEVAL_MODES:
        view = runtime.retriever.pin(mode)
        assert view.snapshot is snapshot
        hits = view.search("JNP-102", 3)
        assert hits and {hit.id for hit in hits} <= item_ids
        assert {hit.provenance.snapshot_id for hit in hits} == {snapshot.snapshot_id}
    assert runtime.retriever.active.lexical.fingerprint == snapshot.fingerprint


def test_pinned_hybrid_rejects_a_stale_lexical_index(settings):
    put_documents(settings)
    configured = replace(settings, retrieval_mode="hybrid")
    runtime = build_runtime(configured, include_builtin_documents=False)
    active = runtime.retriever.pin()
    with pytest.raises(ValueError, match="same pinned snapshot"):
        StrategyRetriever(active.vector, lexical(chunk("stale", "Other corpus")), configured, "hybrid")


def test_lexical_index_is_reused_per_version_and_refreshes_after_rebuild(settings, monkeypatch):
    configured = replace(settings, retrieval_mode="hybrid")
    (settings.documents_dir / "existing.md").write_text("Aurora uses a ruby lens.")
    runtime = build_runtime(configured, include_builtin_documents=False)
    old = runtime.retriever.pin("bm25")
    previous = runtime.retriever.snapshot

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("A query should not rebuild the sparse index")

    with monkeypatch.context() as patch:
        patch.setattr("self_healing_rag.retriever.BM25Index", unexpected_rebuild)
        for _ in range(2):
            assert runtime.retriever.pin("bm25").search("ruby", 2)
    assert not old.search("satellite", 2)

    runtime.retriever.build([*previous.chunks, chunk("new", "A satellite measures snowfall.")])
    new = runtime.retriever.pin("bm25")
    assert [item.id for item in new.search("satellite", 2)] == ["new"]
    assert new.snapshot.snapshot_id != previous.snapshot_id
    assert not old.search("satellite", 2)
    assert old.search("ruby", 2)[0].id == new.search("ruby", 2)[0].id
    assert new.lexical.fingerprint == new.snapshot.fingerprint


def test_failed_lexical_build_does_not_publish_new_snapshot(settings, monkeypatch):
    configured = replace(settings, retrieval_mode="hybrid")
    (settings.documents_dir / "existing.md").write_text("The amber gate is open.")
    runtime = build_runtime(configured, include_builtin_documents=False)
    before = runtime.retriever.snapshot

    def fail(*args, **kwargs):
        raise RuntimeError("Injected lexical build failure")

    monkeypatch.setattr("self_healing_rag.retriever.BM25Index", fail)
    with pytest.raises(RuntimeError, match="lexical build failure"):
        runtime.retriever.build([chunk("candidate", "The brass gate is closed.")])
    assert runtime.retriever.store.current(runtime.retriever.spec).snapshot_id == before.snapshot_id
    assert runtime.retriever.snapshot is before


@pytest.mark.parametrize("mode", RETRIEVAL_MODES)
def test_session_corpus_isolation_in_every_mode(settings, mode):
    scoped = replace(settings, retrieval_mode=mode)
    first, second = SessionCorpus(scoped), SessionCorpus(scoped)
    assert first.ingest([Upload("same.md", BytesIO(b"The Juniper code is JM-1973."))]).published
    assert second.ingest([Upload("same.md", BytesIO(b"The Juniper code is JM-2494."))]).published
    a, b = first.runtime().retriever, second.runtime().retriever
    query = "What is the Juniper code?"
    first_hits = a.search(query, 10)
    second_hits = b.search(query, 10)
    assert a.snapshot.corpus_id != b.snapshot.corpus_id
    assert any("JM-1973" in item.chunk.text for item in first_hits)
    assert all("JM-2494" not in item.chunk.text for item in first_hits)
    assert any("JM-2494" in item.chunk.text for item in second_hits)
    assert all("JM-1973" not in item.chunk.text for item in second_hits)


def test_hybrid_retry_preserves_snapshot_intent_and_citations(settings):
    (settings.documents_dir / "same.md").write_text("The Juniper code is JM-1973.")
    configured = replace(settings, retrieval_mode="hybrid", top_k=1, max_top_k=2)
    runtime = build_runtime(configured, include_builtin_documents=False)
    before = runtime.retriever.snapshot
    questions = []

    class RebuildingStub(StubBackend):
        def generate_answer(self, question, chunks):
            questions.append(question)
            if len(questions) == 1:
                runtime.retriever.build([chunk("new", "The Juniper code is JM-2494.")])
                return "The unsupported answer is JM-9000."
            return super().generate_answer(question, chunks)

    backend = RebuildingStub()
    question = "What is the Juniper code?"
    pipeline = RAGPipeline(configured, runtime.retriever, backend, Critic(backend))
    result = pipeline.run(question)
    assert result.grounded and "JM-1973" in result.answer and "JM-2494" not in result.answer
    assert result.retrieval_mode == "hybrid" and result.snapshot_version == before.snapshot_id
    assert questions == [question, question]
    assert [row["top_k"] for row in result.attempt_trace] == [1, 2]
    assert {hit["snapshot_id"] for row in result.attempt_trace
            for hit in row["retrieved_chunks"]} == {before.snapshot_id}
    assert result.citations[0].chunk_id == before.chunks[0].id


def test_sentence_transformer_path_can_supply_hybrid_vectors_without_loading_weights(
    settings, monkeypatch,
):
    from self_healing_rag.retriever import SentenceTransformerEmbedder

    encode_calls = []

    def mock_encode(self, texts):
        encode_calls.append(texts)
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(SentenceTransformerEmbedder, "encode", mock_encode)
    (settings.documents_dir / "vector.md").write_text("A synthetic quartz marker.")
    configured = replace(settings, retrieval_mode="hybrid", embedding_backend="sentence_transformers")
    runtime = build_runtime(configured, include_builtin_documents=False)
    hits = runtime.retriever.search("quartz", 1)
    assert len(encode_calls) == 2
    assert hits[0].provenance.vector_rank == hits[0].provenance.bm25_rank == 1


def test_rank_metrics_score_duplicates_and_no_relevance_by_their_definitions():
    rows = [
        {"expected_passage_ids": ["a", "b"], "ranking": ["c", "a", "a", "b"]},
        {"expected_passage_ids": [], "ranking": []},
        {"expected_passage_ids": ["x"], "ranking": ["c"]},
    ]
    metrics = retrieval_metrics(rows, (1, 3, 4))
    assert metrics["recall@3"] == {"value": 0.25, "denominator": 2}
    assert metrics["recall@4"]["value"] == 0.5
    assert metrics["mrr@4"]["value"] == 0.25
    assert metrics["ndcg@3"]["value"] == pytest.approx(
        (1 / math.log2(3)) / (1 + 1 / math.log2(3)) / 2, abs=1e-6,
    )
    assert metrics["precision@4"]["value"] == pytest.approx(1 / 6, abs=1e-6)
    assert metrics["zero_result_rate"]["value"] == pytest.approx(1 / 3, abs=1e-6)
    assert metrics["duplicate_result_rate"] == {"value": 0.2, "denominator": 5}


@pytest.mark.parametrize("changes", [
    {"retrieval_mode": "other"}, {"bm25_k1": 0}, {"bm25_b": 1.1},
    {"rrf_rank_constant": 0}, {"retrieval_candidate_k": 0},
])
def test_config_validates_retrieval_parameters(changes):
    with pytest.raises(ValueError):
        Settings(**changes)


def test_frozen_retrieval_challenge_and_local_benchmark(tmp_path, monkeypatch):
    corpus, splits, freeze = load_challenge()
    assert len(corpus) == 68
    assert set(row["family_id"] for row in splits["development"]).isdisjoint(
        row["family_id"] for row in splits["evaluation"]
    )
    assert freeze["files"]["evaluation.json"] == (
        "a69d3564a649cec65a8ea9d014663d1983b3cfa41f06333f4c85c3cf210bbf29"
    )
    calls = []

    def offline(*args, **kwargs):
        calls.append(True)
        raise AssertionError("Unexpected socket use")

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_BACKEND", "sentence_transformers")
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.setattr(socket.socket, "connect", offline)
    assert main(["--split", "development", "--output-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "retrieval_results.json").read_bytes())
    assert report["config"]["embedder"] == "hashing-512"
    assert set(report["strategies"]) == set(RETRIEVAL_MODES)
    for strategy in report["strategies"].values():
        assert strategy["retrieval"]["duplicate_result_rate"]["value"] == 0
        assert all(rank["snapshot_id"] == report["snapshot"]["id"]
                   for row in strategy["rankings"] for rank in row["provenance"])
    assert not calls


def offline_environment(settings):
    env = {
        "LLM_PROVIDER": "stub", "EMBEDDING_BACKEND": "hashing", "PYTHON_DOTENV_DISABLED": "1",
        "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        "DATA_DIR": str(settings.data_dir), "DOCUMENTS_DIR": str(settings.documents_dir),
    }
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def test_cli_can_select_hybrid(settings):
    result = subprocess.run(
        [sys.executable, "-B", str(PROJECT_ROOT / "main.py"), "--retrieval-mode", "hybrid",
         "Which FAISS index type does the project create?"],
        env=offline_environment(settings), capture_output=True, text=True, timeout=15, check=True,
    )
    assert "Retrieval: hybrid" in result.stdout and "Status: grounded" in result.stdout


def test_streamlit_displays_and_uses_the_configured_retrieval_mode(settings, monkeypatch):
    from streamlit.testing.v1 import AppTest

    for key, value in (offline_environment(settings) | {"RETRIEVAL_MODE": "bm25"}).items():
        monkeypatch.setenv(key, value)
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert "Retrieval mode: bm25" in [item.value for item in app.caption]
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value == "grounded"
    assert app.session_state["corpus"].runtime().retriever.pin().mode == "bm25"
