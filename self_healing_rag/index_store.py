"""Immutable FAISS snapshots in trusted operator-controlled storage."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import Callable, Mapping, Sequence
from uuid import uuid4

import faiss
import numpy as np

from .config import INDEX_SCHEMA_VERSION
from .file_safety import checked_directory, read_regular_file, validate_corpus_id
from .logger import get_logger
from .models import Chunk


logger = get_logger(__name__)
INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"
ACTIVE_FILE = "active.json"
HEX_64 = re.compile(r"[a-f0-9]{64}")
SNAPSHOT_ID = re.compile(r"[a-f0-9]{32}")


class SnapshotError(RuntimeError):
    """An incompatible, incomplete, or damaged snapshot."""


@dataclass(frozen=True)
class IndexSpec:
    embedding_model: str
    dimension: int | None = None
    chunk_size_words: int | None = None
    chunk_overlap_words: int | None = None
    chunk_id_version: int = 1
    source_binding: str = "direct"
    embedding_revision: str | None = None
    embedding_options: dict[str, int | str] | None = None

    @property
    def chunking(self) -> dict[str, int | None]:
        return {
            "size_words": self.chunk_size_words, "overlap_words": self.chunk_overlap_words,
        }


@dataclass(frozen=True)
class IndexSnapshot:
    snapshot_id: str
    corpus_id: str
    fingerprint: str
    path: Path
    index: faiss.Index
    chunks: tuple[Chunk, ...]


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint_chunks(chunks: Sequence[Chunk]) -> str:
    return _sha(_json_bytes([chunk.to_dict() for chunk in chunks]))


def _document_count(chunks: Sequence[Chunk]) -> int:
    return len({chunk.document_id or chunk.source for chunk in chunks})


def _write_file(path: Path, data: bytes) -> None:
    with path.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def _sync_directory(path: Path) -> None:
    if os.name == "posix":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class SnapshotStore:
    def __init__(
        self, root: Path, corpus_id: str, schema_version: int = INDEX_SCHEMA_VERSION,
        *, binding: str | None = None,
    ) -> None:
        if schema_version != INDEX_SCHEMA_VERSION:
            raise ValueError("Unsupported index schema version")
        if binding is not None and not HEX_64.fullmatch(binding):
            raise ValueError("Invalid snapshot source binding")
        self.root = Path(root)
        self.corpus_id = validate_corpus_id(corpus_id)
        self.schema_version = schema_version
        self.binding = binding

    @property
    def directory(self) -> Path:
        corpus = self.root / self.corpus_id
        return corpus / self.binding if self.binding is not None else corpus

    def _directories(self, *, create: bool = False) -> tuple[Path, Path]:
        root = checked_directory(self.root, create=create, parents=True)
        namespace = checked_directory(root / self.corpus_id, create=create)
        corpus = (
            checked_directory(namespace / self.binding, create=create)
            if self.binding is not None else namespace
        )
        versions = checked_directory(corpus / "versions", create=create)
        if os.name == "posix" and any(
            path.stat().st_mode & 0o022 for path in (root, namespace, corpus, versions)
        ):
            raise OSError("Snapshot directories must restrict write access")
        return corpus, versions

    def current(self, spec: IndexSpec, expected_fingerprint: str | None = None) -> IndexSnapshot | None:
        try:
            corpus, versions = self._directories()
        except FileNotFoundError:
            if (self.directory / ACTIVE_FILE).exists():
                raise SnapshotError("Active snapshot directory is incomplete") from None
            return None
        except OSError:
            raise SnapshotError("Snapshot storage is unsafe or unreadable") from None
        try:
            # Opening the pointer once pins this load to one manifest.
            pointer = json.loads(read_regular_file(corpus / ACTIVE_FILE, 4096))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, OverflowError):
            raise SnapshotError("Active snapshot reference is invalid") from None
        if (
            not isinstance(pointer, dict)
            or not isinstance(pointer.get("snapshot_id"), str)
            or not SNAPSHOT_ID.fullmatch(pointer["snapshot_id"])
            or not isinstance(pointer.get("manifest_sha256"), str)
            or not HEX_64.fullmatch(pointer["manifest_sha256"])
        ):
            raise SnapshotError("Active snapshot reference is invalid")
        snapshot_id = pointer["snapshot_id"]
        return self._load_version(
            versions / snapshot_id, snapshot_id, pointer["manifest_sha256"],
            spec, expected_fingerprint,
        )

    def _load_version(
        self, path: Path, snapshot_id: str, manifest_hash: str,
        spec: IndexSpec, expected_fingerprint: str | None,
    ) -> IndexSnapshot:
        try:
            checked_directory(path)
            manifest_data = read_regular_file(path / MANIFEST_FILE, 64 * 1024)
            if _sha(manifest_data) != manifest_hash:
                raise SnapshotError("Snapshot manifest integrity check failed")
            manifest = json.loads(manifest_data)
            dimension = manifest["embedding_dimension"]
            if (
                manifest["schema_version"] != self.schema_version
                or manifest["snapshot_id"] != snapshot_id
                or manifest["corpus_id"] != self.corpus_id
                or manifest["embedding_model"] != spec.embedding_model
                or manifest.get("embedding_revision") != spec.embedding_revision
                or manifest.get("embedding_options") != spec.embedding_options
                or manifest["chunking"] != spec.chunking
                or manifest["chunk_id_version"] != spec.chunk_id_version
                or manifest["source_binding"] != spec.source_binding
                or type(dimension) is not int or dimension < 1
                or (spec.dimension is not None and spec.dimension != dimension)
            ):
                raise SnapshotError("Snapshot does not match the corpus or index configuration")
            fingerprint = manifest["corpus_fingerprint"]
            if expected_fingerprint is not None and fingerprint != expected_fingerprint:
                raise SnapshotError("Snapshot corpus fingerprint changed")

            chunk_bytes = read_regular_file(path / CHUNKS_FILE)
            if _sha(chunk_bytes) != manifest["hashes"][CHUNKS_FILE]:
                raise SnapshotError("Chunk metadata integrity check failed")
            metadata = json.loads(chunk_bytes)
            chunks = tuple(Chunk.from_dict(row) for row in metadata["chunks"])
            if (
                metadata["version"] != self.schema_version
                or metadata["embedding_model"] != spec.embedding_model
                or metadata.get("embedding_revision") != spec.embedding_revision
                or metadata.get("embedding_options") != spec.embedding_options
                or metadata["fingerprint"] != fingerprint
                or fingerprint_chunks(chunks) != fingerprint
                or len(chunks) != manifest["chunk_count"]
                or len({chunk.id for chunk in chunks}) != len(chunks)
                or _document_count(chunks) != manifest["document_count"]
            ):
                raise SnapshotError("Snapshot chunk metadata is inconsistent")

            uploaded = manifest["uploaded_documents"]
            if not isinstance(uploaded, dict):
                raise SnapshotError("Snapshot document manifest is invalid")
            if uploaded:
                directory = checked_directory(path / "documents")
                document_ids = {
                    chunk.document_id: chunk.content_sha256 for chunk in chunks
                }
                for doc_id, digest in uploaded.items():
                    if (not HEX_64.fullmatch(doc_id) or document_ids.get(doc_id) != digest
                            or _sha(read_regular_file(directory / doc_id)) != digest):
                        raise SnapshotError("Snapshot document integrity check failed")
            binary = read_regular_file(path / INDEX_FILE)
            if _sha(binary) != manifest["hashes"][INDEX_FILE]:
                raise SnapshotError("FAISS index integrity check failed")
            index = faiss.deserialize_index(np.frombuffer(binary, dtype=np.uint8))
            if (
                not isinstance(index, faiss.IndexFlatIP) or index.d != dimension
                or index.ntotal != len(chunks)
            ):
                raise SnapshotError("Native FAISS index does not match the snapshot")
        except SnapshotError:
            raise
        except (OSError, OverflowError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
            raise SnapshotError("Snapshot files are incomplete or invalid") from None
        return IndexSnapshot(snapshot_id, self.corpus_id, fingerprint, path, index, chunks)

    def publish(
        self, index: faiss.Index, chunks: Sequence[Chunk], spec: IndexSpec,
        uploaded_documents: Mapping[str, bytes] | None = None,
        *,
        prepare: Callable[[IndexSnapshot], None] | None = None,
    ) -> IndexSnapshot:
        corpus, versions = self._directories(create=True)
        snapshot_id = uuid4().hex
        fingerprint = fingerprint_chunks(chunks)
        with TemporaryDirectory(prefix=".staging-", dir=versions) as directory:
            stage = Path(directory)
            binary = faiss.serialize_index(index).tobytes()
            embedding = {"embedding_model": spec.embedding_model,
                         "embedding_revision": spec.embedding_revision,
                         "embedding_options": spec.embedding_options}
            metadata = _json_bytes({
                "version": self.schema_version, **embedding,
                "fingerprint": fingerprint, "chunks": [chunk.to_dict() for chunk in chunks],
            })
            _write_file(stage / INDEX_FILE, binary)
            _write_file(stage / CHUNKS_FILE, metadata)
            uploaded_hashes = {}
            if uploaded_documents:
                documents = checked_directory(stage / "documents", create=True)
                for doc_id, data in uploaded_documents.items():
                    if not HEX_64.fullmatch(doc_id):
                        raise SnapshotError("Invalid staged document identity")
                    _write_file(documents / doc_id, data)
                    uploaded_hashes[doc_id] = _sha(data)
                _sync_directory(documents)

            manifest = _json_bytes({
                "schema_version": self.schema_version, "snapshot_id": snapshot_id,
                "corpus_id": self.corpus_id, "corpus_fingerprint": fingerprint,
                **embedding, "embedding_dimension": index.d,
                "chunking": spec.chunking, "chunk_id_version": spec.chunk_id_version,
                "source_binding": spec.source_binding,
                "document_count": _document_count(chunks), "chunk_count": len(chunks),
                "hashes": {INDEX_FILE: _sha(binary), CHUNKS_FILE: _sha(metadata)},
                "uploaded_documents": uploaded_hashes,
            })
            _write_file(stage / MANIFEST_FILE, manifest)
            manifest_hash = _sha(manifest)
            verified = self._load_version(stage, snapshot_id, manifest_hash, spec, fingerprint)
            if prepare is not None:
                prepare(verified)
            _sync_directory(stage)
            final_path = versions / snapshot_id
            stage.rename(final_path)
            _sync_directory(versions)

        self._activate(corpus, snapshot_id, manifest_hash)
        return IndexSnapshot(
            verified.snapshot_id, verified.corpus_id, verified.fingerprint,
            final_path, verified.index, verified.chunks,
        )

    def _activate(self, corpus: Path, snapshot_id: str, manifest_hash: str) -> None:
        pointer = _json_bytes({"snapshot_id": snapshot_id, "manifest_sha256": manifest_hash})
        with NamedTemporaryFile(prefix=".active-", dir=corpus, delete=False) as file:
            pending = Path(file.name)
            try:
                file.write(pointer)
                file.flush()
                os.fsync(file.fileno())
                file.close()
                pending.replace(corpus / ACTIVE_FILE)
            finally:
                pending.unlink(missing_ok=True)
        try:
            _sync_directory(corpus)
        except OSError:
            logger.warning("Snapshot published, but its directory could not be synced")
