import json
import os
import shutil
from dataclasses import replace

import pytest

from self_healing_rag.experiments import (
    StageCollector,
    compare_experiments,
    experiment_settings,
    run_experiment,
    write_report,
)
from self_healing_rag.models import Chunk, Citation, Claim, EvidenceSpan, PipelineResult, RetrievedChunk
from self_healing_rag.phase5_evaluation import DATASET, JudgeResult, evaluate_semantics, inspect_evidence, load_dataset
from self_healing_rag.pipeline import RAGPipeline
from self_healing_rag.runtime import build_runtime


def test_frozen_data_and_authored_question_families(tmp_path):
    manifest, datasets = load_dataset()
    assert manifest["label_source"] == "authored_synthetic"
    assert {question["family_id"] for question in datasets["development"]["questions"]}.isdisjoint(
        question["family_id"] for question in datasets["evaluation"]["questions"]
    )
    for filename in ("freeze.json", "development.json", "evaluation.json"):
        shutil.copyfile(DATASET / filename, tmp_path / filename)
    with (tmp_path / "evaluation.json").open("a") as file:
        file.write(" ")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_dataset(tmp_path)


def test_reproducibility_metrics_and_append_only_reports(tmp_path):
    before = run_experiment("evaluation", "hashing_hybrid")
    after = run_experiment("evaluation", "hashing_hybrid")
    assert before["experiment_id"] != after["experiment_id"]
    assert before["configuration_fingerprint"] == after["configuration_fingerprint"]
    assert before["cases"] == after["cases"]
    metrics = before["metrics"]["self_healing"]
    assert (metrics["answer_correctness"]["numerator"], metrics["answer_correctness"]["denominator"]) == (2, 8)
    assert metrics["valid_evidence_spans"]["value"] == 100
    assert metrics["unsafe_draft_rejected"]["value"] == 100
    assert metrics["service_failure_classified"]["value"] == 100
    assert metrics["out_of_scope_refusal_rate"]["value"] == 0
    assert metrics["ambiguity_handled"]["value"] == 100
    assert metrics["contradiction_handled"]["value"] == 100
    assert metrics["incorrect_refusal_reason"]["numerator"] == 1
    assert metrics["recovery_success_rate"]["numerator"] == 1
    assert before["retrieval"]["self_healing"]["recall@5"]["denominator"] > 0
    delta = compare_experiments(before, after)
    non_timing = {key: value for key, value in delta["metric_deltas"]["self_healing"].items() if "latency" not in key}
    assert non_timing and set(non_timing.values()) == {0}
    with pytest.raises(ValueError, match="same report schema"):
        compare_experiments(before, {**after, "dataset": {}})
    path = write_report(tmp_path, "report.json", before)
    assert json.loads(path.read_bytes())["corpus_fingerprint"] == before["corpus_fingerprint"]
    assert "What is the elevation" not in path.read_text()
    with pytest.raises(FileExistsError):
        write_report(tmp_path, "report.json", after)


def test_exact_evidence_offsets_check_source_mapping_separately():
    text = "The sensor is green."
    chunk = Chunk("sensor-1", text, "example.md")
    citation = Citation(chunk.id, chunk.source, 1, chunk.text, 1.0)
    result = PipelineResult("question", "answer", True, False, 1,
                            citations=[citation], retrieved_chunks=[RetrievedChunk(chunk, 1.0)])
    result.claims = [Claim(text, True, [chunk.id], [EvidenceSpan(chunk.id, text, 0, len(text))])]
    assert inspect_evidence(result) == {"claims": 1, "claims_with_valid_evidence": 1, "spans": 1, "valid_spans": 1}
    result.claims[0].evidence_spans.append(EvidenceSpan("other-1", text, 0, len(text)))
    assert inspect_evidence(result)["valid_spans"] == 1
    result.citations = [replace(citation, source="other.md")]
    assert inspect_evidence(result)["valid_spans"] == 0
    result.citations = [citation]
    result.claims[0].evidence_spans = [EvidenceSpan(chunk.id, text, -1, len(text))]
    assert inspect_evidence(result)["claims_with_valid_evidence"] == 0


def test_optional_semantic_judge_is_validated_and_excludes_raw_exceptions():
    class Judge:
        def __init__(self, value):
            self.value = value

        def evaluate(self, **payload):
            assert payload["evidence"] == ("synthetic",)
            if isinstance(self.value, Exception):
                raise self.value
            return self.value

    kwargs = {"question": "q", "answer": "a", "evidence": ("synthetic",)}
    assert evaluate_semantics(None, **kwargs)["status"] == "unavailable"
    assert evaluate_semantics(Judge(JudgeResult(.75, 1)), **kwargs) == {
        "status": "scored", "source": "injected_judge", "faithfulness": .75, "relevance": 1,
    }
    for value in (JudgeResult(float("nan"), 1), JudgeResult(.5, -1), ValueError("private")):
        assert evaluate_semantics(Judge(value), **kwargs) == {"status": "failed", "source": "injected_judge"}


@pytest.mark.real_models
@pytest.mark.skipif(os.getenv("RAG_RUN_REAL_MODELS") != "1", reason="Requires cached model artifacts")
def test_cached_real_models_report_inference_queue_and_cache_telemetry(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "beacon.md").write_text("The Bracken beacon flashes three times.")
    settings = replace(experiment_settings("neural_hybrid_reranked"),
                       data_dir=tmp_path, index_path=tmp_path / "index", documents_dir=docs,
                       telemetry_enabled=False)
    runtime = build_runtime(settings, include_builtin_documents=False)
    collector = StageCollector()
    pipeline = RAGPipeline(replace(settings, telemetry_enabled=True), runtime.retriever, runtime.backend,
                           runtime.critic, telemetry_exporter=collector)
    for _ in range(2):
        assert pipeline.run("How many times does the Bracken beacon flash?").grounded
    summary = collector.summary()
    assert summary["model_cache_hits"] >= 4
    assert summary["p50_p95_ms"]["worker_inference_ms"]["n"] == 4
    assert summary["p50_p95_ms"]["queue_wait_ms"]["p95"] >= 0
    assert summary["p50_p95_ms"]["reranking"]["n"] == 2
