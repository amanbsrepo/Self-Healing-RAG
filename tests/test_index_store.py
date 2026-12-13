import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import faiss
import pytest

from self_healing_rag.index_store import (
    ACTIVE_FILE,
    CHUNKS_FILE,
    INDEX_FILE,
    MANIFEST_FILE,
    IndexSpec,
    SnapshotError,
    SnapshotStore,
)
from self_healing_rag.models import Chunk
from self_healing_rag.retriever import FAISSRetriever, HashingEmbedder


def make_retriever(tmp_path, store):
    return FAISSRetriever(
        tmp_path / "legacy.bin", tmp_path / "legacy.json", "hashing-512", HashingEmbedder(),
        store=store, spec=IndexSpec("hashing-512", 512, 100, 20),
    )


def test_snapshot_publication_validates_manifest_and_keeps_legacy_files(tmp_path):
    store = SnapshotStore(tmp_path / "snapshots", "library")
    retriever = make_retriever(tmp_path, store)
    retriever.index_path.write_bytes(b"Old index is never used for native loading.")
    retriever.chunks_path.write_text("Old metadata remains intact.")
    chunks = [Chunk("c1", "Green lighthouse", "beacon.md")]
    retriever.build_or_load(chunks)
    snapshot = retriever.snapshot
    pointer = json.loads((store.directory / ACTIVE_FILE).read_bytes())
    assert pointer["snapshot_id"] == snapshot.snapshot_id
    manifest_data = (snapshot.path / MANIFEST_FILE).read_bytes()
    assert pointer["manifest_sha256"] == hashlib.sha256(manifest_data).hexdigest()
    manifest = json.loads(manifest_data)
    assert manifest["schema_version"] == 2
    assert manifest["corpus_id"] == "library"
    assert manifest["corpus_fingerprint"] == snapshot.fingerprint
    assert manifest["embedding_model"] == "hashing-512"
    assert manifest["embedding_dimension"] == 512
    assert manifest["document_count"] == manifest["chunk_count"] == 1
    assert manifest["chunking"] == {"size_words": 100, "overlap_words": 20}
    for filename in (INDEX_FILE, CHUNKS_FILE):
        assert manifest["hashes"][filename] == hashlib.sha256(
            (snapshot.path / filename).read_bytes()
        ).hexdigest()
    assert retriever.index_path.read_bytes() == b"Old index is never used for native loading."
    assert retriever.chunks_path.read_text() == "Old metadata remains intact."
    reloaded = make_retriever(tmp_path, store)
    assert reloaded.restore(chunks)
    assert reloaded.snapshot.snapshot_id == snapshot.snapshot_id
    assert reloaded.search("lighthouse", 1)[0].chunk == chunks[0]


@pytest.mark.parametrize("filename", [INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE])
def test_corruption_is_rejected_before_native_loading(tmp_path, monkeypatch, filename):
    store = SnapshotStore(tmp_path / "snapshots", "corpus")
    retriever = make_retriever(tmp_path, store)
    chunks = [Chunk("c1", "Test data", "fixture.md")]
    retriever.build(chunks)
    path = retriever.snapshot.path / filename
    path.write_bytes(path.read_bytes() + b"corrupted")

    def unexpected_native_load(_):
        pytest.fail("Invalid snapshot reached the FAISS loader")

    with monkeypatch.context() as patch:
        patch.setattr(faiss, "deserialize_index", unexpected_native_load)
        with pytest.raises(SnapshotError, match="integrity"):
            store.current(retriever.spec)
    rebuilt = make_retriever(tmp_path, store)
    rebuilt.build_or_load(chunks)
    assert rebuilt.snapshot.snapshot_id != retriever.snapshot.snapshot_id
    assert rebuilt.search("data", 1)[0].chunk.id == "c1"


def test_incompatible_incomplete_and_unsafe_snapshots_are_rejected(tmp_path, monkeypatch):
    store = SnapshotStore(tmp_path / "snapshots", "corpus")
    retriever = make_retriever(tmp_path, store)
    retriever.build([Chunk("c1", "Test data", "fixture.md")])

    def unexpected_native_load(_):
        pytest.fail("Invalid snapshot reached the FAISS loader")

    monkeypatch.setattr(faiss, "deserialize_index", unexpected_native_load)
    with pytest.raises(SnapshotError, match="configuration"):
        store.current(replace(retriever.spec, dimension=384))
    (retriever.snapshot.path / CHUNKS_FILE).unlink()
    with pytest.raises(SnapshotError, match="incomplete"):
        store.current(retriever.spec)
    pointer = store.directory / ACTIVE_FILE
    pointer.write_text(json.dumps({"snapshot_id": "../other", "manifest_sha256": "0" * 64}))
    with pytest.raises(SnapshotError, match="reference"):
        store.current(retriever.spec)


def test_interrupted_publish_preserves_pointer_and_pinned_readers(tmp_path, monkeypatch):
    store = SnapshotStore(tmp_path / "snapshots", "corpus")
    retriever = make_retriever(tmp_path, store)
    retriever.build([Chunk("old", "Violet lighthouse", "old.md")])
    old = retriever.snapshot
    old_reader = retriever.pin()
    pointer = store.directory / ACTIVE_FILE
    pointer_before = pointer.read_bytes()

    def interrupted(*args):
        raise OSError("Build interrupted before activation")

    with monkeypatch.context() as patch:
        patch.setattr(store, "_activate", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            retriever.build([Chunk("new", "Amber bridge", "new.md")])
    assert pointer.read_bytes() == pointer_before
    assert store.current(retriever.spec).snapshot_id == retriever.snapshot.snapshot_id == old.snapshot_id
    assert not list((store.directory / "versions").glob(".staging-*"))

    retriever.build([Chunk("new", "Amber bridge", "new.md")])
    assert retriever.search("bridge", 1)[0].chunk.id == "new"
    assert old_reader.search("lighthouse", 1)[0].chunk.id == "old"


def test_concurrent_rebuilds_each_publish_a_complete_native_snapshot(tmp_path, monkeypatch):
    store = SnapshotStore(tmp_path / "snapshots", "corpus")
    original = make_retriever(tmp_path, store)
    original.build([Chunk("old", "Early version", "old.md")])
    barrier = Barrier(2)
    activate = store._activate

    def concurrent_activation(*args):
        barrier.wait(timeout=10)
        activate(*args)

    monkeypatch.setattr(store, "_activate", concurrent_activation)

    def rebuild(name, phrase):
        retriever = make_retriever(tmp_path, store)
        retriever.build([Chunk(name, phrase, f"{name}.md")])
        exact = retriever.search(phrase, 1)[0]
        assert exact.chunk.id == name and exact.score > 0.99
        return retriever.snapshot.snapshot_id, name, phrase

    with ThreadPoolExecutor(max_workers=2) as executor:
        a = executor.submit(rebuild, "a", "Lighthouse using a green lamp")
        b = executor.submit(rebuild, "b", "A permit for the westbound ferry")
        snapshots = {snapshot_id: (name, phrase) for snapshot_id, name, phrase in
                     [a.result(timeout=15), b.result(timeout=15)]}
    current = make_retriever(tmp_path, store)
    assert current.restore()
    name, phrase = snapshots[current.snapshot.snapshot_id]
    record = current.search(phrase, 1)[0]
    assert record.chunk.id == name and record.chunk.text == phrase and record.score > 0.99
    assert len(list((store.directory / "versions").glob("*/manifest.json"))) == 3
