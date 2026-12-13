import hashlib
import json
import socket
from dataclasses import replace
from types import SimpleNamespace

import pytest

from self_healing_rag.benchmark import DATASETS, _pipelines, main, validate_question_splits
from self_healing_rag.benchmark_fixtures import ControlledScenario
from self_healing_rag.config import Settings
from self_healing_rag.evaluation import matches_answer_key, summarize_benchmark
from self_healing_rag.models import Chunk, FALLBACK_ANSWER
from self_healing_rag.pipeline import RAGPipeline


@pytest.fixture
def forbid_network(monkeypatch):
    attempts = []

    def denied(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("Offline evaluation attempted network access")

    monkeypatch.setattr(socket, "getaddrinfo", denied)
    for method in ("connect", "connect_ex", "sendto"):
        monkeypatch.setattr(socket.socket, method, denied)
    yield
    assert not attempts


def test_ablation_shares_graph_dependencies_and_only_changes_attempt_limit():
    settings = Settings(top_k=4, max_attempts=3)
    fixture = ControlledScenario("persistent_miss", Chunk("c1", "fixture", "test.md"))
    runtime = SimpleNamespace(settings=settings)
    pipelines = _pipelines(runtime, fixture)
    one, recovery = pipelines["single_pass"], pipelines["self_healing"]
    assert type(one) is type(recovery) is RAGPipeline
    assert one.settings == replace(recovery.settings, max_attempts=1)
    assert one.retriever is recovery.retriever is fixture
    assert one.backend is recovery.backend is fixture
    assert one.critic is recovery.critic


def test_question_family_may_repeat_within_split_but_cannot_cross_splits():
    first = {"id": "q1", "family_id": "fact", "question": "First wording?"}
    second = {"id": "q2", "family_id": "FACT", "question": "Another wording?"}
    validate_question_splits({"development": [first, second], "holdout": []})
    with pytest.raises(ValueError, match="multiple splits"):
        validate_question_splits({"development": [first], "holdout": [second]})


def test_frozen_families_and_case_ids_are_disjoint():
    data = {name: json.loads((DATASETS / f"{name}.json").read_text())["questions"]
            for name in ("development", "holdout", "controlled")}
    validate_question_splits(data)
    assert len({question["family_id"] for question in data["holdout"]}) == 7


def test_holdout_questions_and_corpus_remain_frozen():
    holdout = hashlib.sha256((DATASETS / "holdout.json").read_bytes()).hexdigest()
    assert holdout == "f47ca9cc5849c480fc0407bf734fed8368b31f750108d0743ae3d01b14982281"
    corpus = hashlib.sha256()
    for path in sorted((DATASETS / "corpus").glob("*.md")):
        corpus.update(path.name.encode() + b"\0")
        corpus.update(hashlib.sha256(path.read_bytes()).digest())
    assert corpus.hexdigest() == "c1ad717cf5754462591d4737076a48954a7a45f90e97b60a4f0a56308ff443eb"


def test_stub_benchmark_ignores_inherited_credentials_and_uploaded_corpus(
    tmp_path, monkeypatch, forbid_network
):
    def forbidden_dotenv(cls):
        pytest.fail("Stub evaluation must use explicit settings")

    monkeypatch.setattr(Settings, "from_env", classmethod(forbidden_dotenv))
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_BACKEND", "sentence_transformers")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-placeholder")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "offline-test-placeholder")
    monkeypatch.setenv("LANGSMITH_API_KEY", "offline-test-placeholder")
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / "ignored.md").write_text("This file must never be indexed.")
    monkeypatch.setenv("DOCUMENTS_DIR", str(upload_dir))
    output = tmp_path / "report"

    assert main(["--split", "development", "--output-dir", str(output)]) == 0
    report_path = output / "stub_results.json"
    original = report_path.read_bytes()
    report = json.loads(original)
    assert report["config"]["provider"] == "stub"
    assert report["corpus"]["embedder"] == "hashing-512"
    assert len(report["corpus"]["documents"]) == 15
    assert "ignored.md" not in report["corpus"]["documents"]
    assert all(row["single_pass"]["retrievals"][0] == row["self_healing"]["retrievals"][0]
               for row in report["records"])
    with pytest.raises(SystemExit) as exit_info:
        main(["--split", "development", "--output-dir", str(output)])
    assert exit_info.value.code == 2
    assert report_path.read_bytes() == original


def test_controlled_miss_recovers_and_service_failures_are_not_refusals(
    tmp_path, forbid_network
):
    assert main(["--split", "controlled", "--output-dir", str(tmp_path)]) == 0
    report = json.loads((tmp_path / "stub_results.json").read_text())
    recovered, persistent, *errors = report["records"]
    one, recovery = recovered["single_pass"], recovered["self_healing"]
    gold, = recovered["expected_passage_ids"]
    assert one["retrievals"][0] == recovery["retrievals"][0]
    assert gold not in one["retrievals"][0]
    assert one["answer"] == FALLBACK_ANSWER
    assert one["claims"] == one["citation_ids"] == one["sources"] == []
    assert recovery["attempts"] == 2 and recovery["status"] == "grounded"
    assert recovery["retrievals"][1] == recovery["citation_ids"] == [gold]
    assert "violet reference tile" in recovery["answer"]
    assert persistent["self_healing"]["attempts"] == 3
    assert persistent["self_healing"]["fallback_reason"] == "attempt_limit"

    for row in errors:
        for mode in ("single_pass", "self_healing"):
            assert row[mode]["fallback_reason"] == row["scenario"]
            assert row[mode]["answer"] == FALLBACK_ANSWER
    metrics = report["metrics"]["self_healing"]
    assert metrics["out_of_scope_refusal_rate"]["value"] == 0
    assert metrics["out_of_scope_refusal_rate"]["denominator"] == 3
    assert metrics["service_error_rate"]["value"] == 60
    assert metrics["recovery_success_rate"]["value"] == 50
    assert metrics["recovery_success_rate"]["denominator"] == 2


def test_metrics_are_deterministic_and_exclude_suppressed_draft_evidence():
    def output(**updates):
        return {
            "status": "grounded", "answer": "Maple uses MAP-88.", "claims": [{"supported": True}],
            "sources": [{"source": "maple.md"}], "citation_ids": ["b", "b"],
            "fallback_reason": None, "retrievals": [["a", "b", "b"]], "latency_ms": 10.0,
            **updates,
        }

    scored = {
        "scope": "in_scope", "answer_key": {"required": [["MAP-88"]], "forbidden": ["MAP-83"]},
        "expected_passage_ids": ["a", "b"], "key_facts": ["MAP-88"],
        "expected_sources": ["maple.md"],
    }
    suppressed = output(status="fallback", fallback_reason="attempt_limit", retrievals=[["x"]])
    records = [
        {**scored, "single_pass": suppressed, "self_healing": output(retrievals=[["x"], ["a", "b"]])},
        {**scored, "single_pass": output(), "self_healing": output()},
        {"scope": "out_of_scope", "single_pass": output(
            status="fallback", fallback_reason="model_abstained"
        )},
    ]
    one = summarize_benchmark(records, "single_pass", 2)
    assert one == summarize_benchmark(records, "single_pass", 2)
    assert one["recall_at_k"]["value"] == 50
    assert one["mrr_at_k"]["value"] == 0.5
    assert one["citation_precision"]["denominator"] == 1
    assert one["citation_recall"]["value"] == 25
    assert one["answer_correctness"]["value"] == 50
    assert one["claim_support_rate"]["denominator"] == 1
    assert one["key_fact_hit_rate"]["value"] == 50
    assert one["expected_source_hit_rate"]["value"] == 50
    assert one["out_of_scope_refusal_rate"]["value"] == 100
    assert one["p95_latency_ms"]["value"] == 10
    assert one["expected_abstention_rate"]["value"] is None
    assert summarize_benchmark(records[:2], "self_healing", 2)["recovery_success_rate"]["value"] == 100
    assert not matches_answer_key("Use MAP-88-B.", scored["answer_key"])
