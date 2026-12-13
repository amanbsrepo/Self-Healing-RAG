import os
import subprocess
import sys
from dataclasses import replace
from io import BytesIO

import pytest

from self_healing_rag.config import PROJECT_ROOT, Settings
from self_healing_rag.index_store import ACTIVE_FILE, MANIFEST_FILE, SnapshotStore
from self_healing_rag.ingestion import Upload
from self_healing_rag.runtime import build_runtime
from self_healing_rag.session_corpus import SessionCorpus


@pytest.fixture
def settings(tmp_path):
    documents = tmp_path / "library"
    documents.mkdir()
    return Settings(
        documents_dir=documents, data_dir=tmp_path,
        snapshot_storage_dir=tmp_path / "snapshots",
        index_path=tmp_path / "legacy.bin", chunks_path=tmp_path / "legacy.json",
        llm_provider="stub", embedding_backend="hashing",
    )


def upload(name, content):
    return Upload(name, BytesIO(content.encode()))


def _texts(runtime):
    return {item.chunk.text for item in runtime.retriever.search("fixture", 100)}


def test_cli_corpus_ids_are_validated_and_index_paths_are_disjoint(settings, tmp_path):
    (settings.documents_dir / "same.md").write_text("Alpine private fixture for A.")
    second_dir = tmp_path / "another"
    second_dir.mkdir()
    (second_dir / "same.md").write_text("Brook private fixture for B.")
    a = build_runtime(replace(settings, corpus_id="corpus-a"), include_builtin_documents=False)
    b = build_runtime(replace(settings, corpus_id="corpus-b", documents_dir=second_dir),
                      include_builtin_documents=False)
    assert _texts(a) == {"Alpine private fixture for A."}
    assert _texts(b) == {"Brook private fixture for B."}
    assert a.retriever.snapshot.chunks[0].document_id != b.retriever.snapshot.chunks[0].document_id
    assert a.retriever.snapshot.path.parent.parent != b.retriever.snapshot.path.parent.parent
    with pytest.raises(ValueError, match="identifier"):
        build_runtime(replace(settings, corpus_id="../corpus-b"))
    with pytest.raises(ValueError, match="Session corpus"):
        build_runtime(replace(settings, corpus_id="session-other"))


def test_rejected_local_import_keeps_existing_corpus_and_logs_no_payload(settings, caplog):
    stable = settings.documents_dir / "valid.md"
    stable.write_text("Known good synthetic evidence.")
    old = build_runtime(settings, include_builtin_documents=False)
    stable.write_text("A changed synthetic evidence passage.")
    marker = "REDACTED_SYNTHETIC_CONTENT"
    (settings.documents_dir / "bad.pdf").write_bytes(b"%PDF-1.7\n" + marker.encode())
    with caplog.at_level("WARNING"):
        new = build_runtime(settings, force_rebuild=True, include_builtin_documents=False)
    assert new.retriever.snapshot.snapshot_id == old.retriever.snapshot.snapshot_id
    assert _texts(new) == {"Known good synthetic evidence."}
    assert any(item.code == "malformed" for item in new.ingestion_results)
    assert marker not in caplog.text and "Using the previous snapshot" in caplog.text


def test_source_binding_prevents_fallback_to_another_directory(settings, tmp_path):
    (settings.documents_dir / "first.md").write_text("First library private synthetic data.")
    first = build_runtime(settings, include_builtin_documents=False)
    other = tmp_path / "other"
    other.mkdir()
    (other / "malformed.md").write_bytes(b"\xff")
    second = build_runtime(
        replace(settings, documents_dir=other), include_builtin_documents=False
    )
    assert first.retriever.snapshot.snapshot_id != second.retriever.snapshot.snapshot_id
    assert not _texts(second)
    assert _texts(first) == {"First library private synthetic data."}
    assert first.retriever.store.directory != second.retriever.store.directory
    assert first.retriever.store.current(first.retriever.spec).snapshot_id == (
        first.retriever.snapshot.snapshot_id
    )


def test_missing_local_directory_preserves_last_snapshot(settings):
    (settings.documents_dir / "first.md").write_text("Synthetic evidence from a managed directory.")
    before = build_runtime(settings, include_builtin_documents=False)
    settings.documents_dir.rename(settings.documents_dir.with_name("offline-directory"))
    after = build_runtime(settings, include_builtin_documents=False)
    assert after.ingestion_results[0].code == "missing_directory"
    assert after.retriever.snapshot.snapshot_id == before.retriever.snapshot.snapshot_id


def test_session_uploads_are_atomic_private_and_pinned(settings, monkeypatch, caplog):
    (settings.documents_dir / "operator.md").write_text("Operator corpus fixture text.")
    first, second = SessionCorpus(settings), SessionCorpus(settings)
    demo = first.runtime()
    assert demo.retriever.snapshot.chunks and "Operator corpus fixture text." not in _texts(demo)
    one = first.ingest([upload("same.md", "First session private fixture.")])
    two = second.ingest([upload("same.md", "Second session private fixture.")])
    assert one.published and two.published
    a, b = first.runtime(), second.runtime()
    assert "First session private fixture." in _texts(a) - _texts(b)
    assert "Second session private fixture." in _texts(b) - _texts(a)
    assert a.settings.corpus_id != b.settings.corpus_id
    assert "First session private fixture." not in _texts(demo)
    a_path, b_path = a.retriever.snapshot.path, b.retriever.snapshot.path
    assert (a_path / "documents" / one.results[0].document_id).read_bytes() == (
        b"First session private fixture."
    )
    assert (a_path / MANIFEST_FILE).exists() and (b_path / MANIFEST_FILE).exists()
    assert list(settings.documents_dir.iterdir()) == [settings.documents_dir / "operator.md"]

    duplicate = first.ingest([upload("copy.md", "First session private fixture.")])
    assert duplicate.results[0].status == "duplicate" and first.runtime() is a
    rejected = first.ingest([
        upload("new.md", "This batch must remain unpublished."),
        upload("same.md", "Attempted silent overwrite."),
    ])
    assert rejected.error and not rejected.published
    assert rejected.results[1].code == "collision"
    assert first.runtime() is a and second.runtime() is b

    def failed(_self, *_args):
        raise OSError("UNPUBLISHED_SENSITIVE_MARKER")

    with monkeypatch.context() as patch:
        patch.setattr(SnapshotStore, "_activate", failed)
        interrupted = first.ingest([upload("new.md", "Unpublished candidate.")])
    assert interrupted.error and first.runtime() is a and second.runtime() is b
    assert "UNPUBLISHED_SENSITIVE_MARKER" not in caplog.text
    assert (a.retriever.store.directory / ACTIVE_FILE).exists()
    assert a.retriever.store.current(a.retriever.spec).snapshot_id == a.retriever.snapshot.snapshot_id
    assert b.retriever.store.current(b.retriever.spec).snapshot_id == b.retriever.snapshot.snapshot_id


def _offline_env(settings):
    env = {
        "LLM_PROVIDER": "stub", "EMBEDDING_BACKEND": "hashing",
        "PYTHON_DOTENV_DISABLED": "1", "LANGSMITH_TRACING": "false",
        "LANGCHAIN_TRACING_V2": "false", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false", "OMP_NUM_THREADS": "1",
        "DOCUMENTS_DIR": str(settings.documents_dir), "DATA_DIR": str(settings.data_dir),
        "SNAPSHOT_STORAGE_DIR": str(settings.snapshot_root),
    }
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def test_cli_entry_point_reads_configured_documents(settings):
    (settings.documents_dir / "permit.md").write_text(
        "The Zinnia library access permit uses the authorization PIN 7321."
    )
    process = subprocess.run(
        [sys.executable, "-B", str(PROJECT_ROOT / "main.py"),
         "What is the Zinnia library access permit PIN?"],
        env=_offline_env(settings), capture_output=True, text=True, timeout=15, check=True,
    )
    assert "Status: grounded" in process.stdout
    assert "7321" in process.stdout and "permit.md" in process.stdout


def test_streamlit_sessions_hold_different_corpora(settings, monkeypatch):
    from streamlit.testing.v1 import AppTest

    for key, value in _offline_env(settings).items():
        monkeypatch.setenv(key, value)
    first = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    second = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20).run()
    assert not first.exception and not second.exception
    a = first.session_state["corpus"]
    b = second.session_state["corpus"]
    assert a.settings.corpus_id != b.settings.corpus_id
    assert a.ingest([upload("private.md", "The first session private fixture.")]).published
    first.button[0].click().run()
    second.button[0].click().run()
    assert not first.exception and not second.exception
    assert first.metric[0].value == second.metric[0].value == "grounded"
    assert "The first session private fixture." in _texts(a.runtime()) - _texts(b.runtime())
