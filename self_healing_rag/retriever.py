from __future__ import annotations

import hashlib
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Mapping, Protocol, Sequence

import faiss
import numpy as np

from .config import RETRIEVAL_MODES, Settings
from .index_store import (
    CHUNKS_FILE,
    INDEX_FILE,
    IndexSnapshot,
    IndexSpec,
    SnapshotError,
    SnapshotStore,
    fingerprint_chunks,
)
from .logger import get_logger
from .local_models import load_model
from .request_budget import BudgetExceeded
from .model_artifacts import EMBEDDING_REVISION, MODEL_CACHE, ModelCacheError, approved_artifact
from .models import Chunk, RetrievedChunk
from .retrieval.bm25 import BM25Index
from .retrieval.hybrid import StrategyRetriever
from .retrieval.reranker import CrossEncoderReranker


logger = get_logger(__name__)


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into a two-dimensional NumPy array."""


class Retriever(Protocol):
    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """Return up to k ranked chunks for the query."""


class HashingEmbedder:
    """Deterministic lexical embedder used by fully offline stub mode."""

    def __init__(self, dimension: int = 512) -> None:
        self.dimension = dimension

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return [
            token.lower()
            for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9_-]*", text)
            if len(token) >= 2
        ]

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = self._tokens(text)
            features = list(tokens)
            features.extend(
                f"{left}::{right}"
                for left, right in zip(tokens, tokens[1:])
            )
            for feature in features:
                digest = hashlib.blake2b(
                    feature.encode("utf-8"),
                    digest_size=16,
                ).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimension
                sign = 1.0 if digest[4] & 1 else -1.0
                vectors[row, index] += sign
        return vectors


class SentenceTransformerEmbedder:
    def __init__(
        self, model_name: str, *, revision: str = EMBEDDING_REVISION,
        cache: Path = MODEL_CACHE, device: str = "cpu", batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.cache = cache
        self.device = device
        self.batch_size = batch_size
        self.artifact = approved_artifact("embedding", model_name, revision)

    @property
    def dimension(self) -> int | None:
        # Record the expected dimension without importing or loading the model.
        if (self.artifact.path(self.cache) / "artifact.json").is_file():
            return self.artifact.dimension
        return None

    @property
    def identity_options(self) -> dict[str, int | str]:
        return {"device": self.device, "batch_size": self.batch_size, "max_length": self.artifact.max_length}

    def encode(self, texts: list[str]) -> np.ndarray:
        dimension = self.artifact.dimension
        assert dimension is not None
        if not texts:
            return np.empty((0, dimension), dtype=np.float32)
        loaded = load_model("embedding", self.artifact, self.cache, self.device)
        try:
            vectors = loaded.encode(texts, batch_size=self.batch_size)
        except (ModelCacheError, BudgetExceeded):
            raise
        except Exception:
            raise ModelCacheError("Local embedding inference failed.") from None
        vectors = np.asarray(vectors)
        if vectors.shape != (len(texts), dimension):
            raise ValueError("The neural embedding model returned an invalid shape")
        normalized = _normalize(vectors, rows=len(texts), dimension=dimension)
        if np.any(np.linalg.norm(normalized, axis=1) == 0):
            raise ValueError("The neural embedding model returned a zero vector")
        return normalized


def _normalize(vectors: np.ndarray, *, rows: int, dimension: int | None) -> np.ndarray:
    if np.iscomplexobj(vectors):
        raise ValueError("The embedder returned invalid vectors")
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if (
        vectors.ndim != 2 or vectors.shape[0] != rows or vectors.shape[1] < 1
        or (dimension is not None and vectors.shape[1] != dimension)
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("The embedder returned invalid vectors")
    with np.errstate(over="ignore"):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all():
        raise ValueError("The embedder returned invalid vector norms")
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(vectors / norms)


@dataclass(frozen=True)
class SnapshotRetriever:
    snapshot: IndexSnapshot | None
    embedder: Embedder

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        results, _ = self.search_measured(query, k)
        return results

    def search_measured(self, query: str, k: int) -> tuple[list[RetrievedChunk], float | None]:
        snapshot = self.snapshot
        if not query.strip() or snapshot is None or not snapshot.chunks:
            return [], None
        started = perf_counter()
        vector = _normalize(self.embedder.encode([query]), rows=1, dimension=snapshot.index.d)
        embedding_ms = (perf_counter() - started) * 1000
        scores, indices = snapshot.index.search(vector, max(1, int(k)))
        return [
            RetrievedChunk(chunk=snapshot.chunks[int(index)], score=float(score))
            for score, index in zip(scores[0], indices[0])
            if 0 <= index < len(snapshot.chunks)
        ], embedding_ms


@dataclass(frozen=True)
class ActiveRetrieval:
    snapshot: IndexSnapshot
    lexical: BM25Index | None
    lexical_build_ms: float | None
    vector_build_ms: float | None = None


class FAISSRetriever:
    def __init__(
        self,
        index_path: Path,
        chunks_path: Path,
        embedding_model_name: str,
        embedder: Embedder | None = None,
        *,
        store: SnapshotStore | None = None,
        spec: IndexSpec | None = None,
        search_settings: Settings | None = None,
    ) -> None:
        self.index_path = Path(index_path)
        self.chunks_path = Path(chunks_path)
        self.embedding_model_name = embedding_model_name
        self.embedder = embedder or SentenceTransformerEmbedder(
            embedding_model_name
        )
        self.spec = spec or IndexSpec(
            embedding_model_name, dimension=getattr(self.embedder, "dimension", None),
            embedding_revision=getattr(self.embedder, "revision", None),
            embedding_options=getattr(self.embedder, "identity_options", None),
        )
        self._legacy_exports = store is None
        legacy_key = f"{self.index_path.absolute()}\0{self.chunks_path.absolute()}"
        legacy_id = hashlib.sha256(legacy_key.encode()).hexdigest()[:32]
        self.store = store or SnapshotStore(
            self.index_path.parent / ".faiss-snapshots", f"direct-{legacy_id}"
        )
        self.search_settings = search_settings
        self.reranker = (
            CrossEncoderReranker.from_settings(search_settings)
            if search_settings is not None and search_settings.reranker_enabled else None
        )
        self.active: ActiveRetrieval | None = None

    @property
    def snapshot(self) -> IndexSnapshot | None:
        active = self.active
        return active.snapshot if active is not None else None

    def _lexical(self, snapshot: IndexSnapshot) -> tuple[BM25Index | None, float | None]:
        settings = self.search_settings
        if settings is None or (settings.retrieval_mode == "vector" and not (
            settings.rag_workflow != "direct" and settings.agent_adaptive_retrieval
        )):
            return None, None
        started = perf_counter()
        lexical = BM25Index(
            snapshot.chunks, fingerprint=snapshot.fingerprint,
            k1=settings.bm25_k1, b=settings.bm25_b,
        )
        return lexical, (perf_counter() - started) * 1000

    def restore(self, chunks: Sequence[Chunk] | None = None) -> bool:
        expected = None if chunks is None else fingerprint_chunks(chunks)
        try:
            snapshot = self.store.current(self.spec, expected)
        except SnapshotError as exc:
            logger.warning("Snapshot was not loaded: %s", exc)
            return False
        if snapshot is None:
            return False
        lexical, lexical_ms = self._lexical(snapshot)
        self.active = ActiveRetrieval(snapshot, lexical, lexical_ms)
        logger.info("Loaded FAISS snapshot with %s chunks", len(snapshot.chunks))
        return True

    def build(
        self, chunks: Sequence[Chunk], *, uploaded_documents: Mapping[str, bytes] | None = None
    ) -> None:
        chunk_list = list(chunks)
        if len({chunk.id for chunk in chunk_list}) != len(chunk_list):
            raise ValueError("Chunk IDs must be unique")

        started = perf_counter()
        if chunk_list:
            vectors = _normalize(
                self.embedder.encode([chunk.text for chunk in chunk_list]),
                rows=len(chunk_list), dimension=self.spec.dimension,
            )
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
        else:
            index = faiss.IndexFlatIP(self.spec.dimension or 1)

        vector_ms = (perf_counter() - started) * 1000
        lexical = lexical_ms = None

        def prepare(verified: IndexSnapshot) -> None:
            nonlocal lexical, lexical_ms
            lexical, lexical_ms = self._lexical(verified)

        snapshot = self.store.publish(
            index, chunk_list, self.spec, uploaded_documents, prepare=prepare
        )
        self.active = ActiveRetrieval(snapshot, lexical, lexical_ms, vector_ms)
        if self._legacy_exports:
            self._export_legacy_files(snapshot)
        logger.info("Published FAISS snapshot with %s chunks", len(chunk_list))

    def _export_legacy_files(self, snapshot: IndexSnapshot) -> None:
        # Older direct callers expect a pair at these paths. These files are
        # one-time exports and never used as a native loading source.
        if any(path.exists() or path.is_symlink() for path in (self.index_path, self.chunks_path)):
            return
        try:
            for name, destination in ((INDEX_FILE, self.index_path), (CHUNKS_FILE, self.chunks_path)):
                destination.parent.mkdir(parents=True, exist_ok=True)
                with (snapshot.path / name).open("rb") as source, destination.open("xb") as target:
                    shutil.copyfileobj(source, target)
        except OSError:
            logger.warning("Could not export the legacy index files")

    def build_or_load(self, chunks: Sequence[Chunk]) -> None:
        if not self.restore(chunks):
            self.build(chunks)

    def pin(
        self, mode: str | None = None, *, rerank: bool | None = None,
    ) -> SnapshotRetriever | StrategyRetriever:
        active = self.active
        vector = SnapshotRetriever(active.snapshot if active else None, self.embedder)
        if rerank is True and (self.reranker is None or active is None):
            raise ValueError("Reranking requires a configured active snapshot")
        if active is None or self.search_settings is None:
            if mode is not None and mode != "vector":
                raise ValueError("Non-vector retrieval requires a configured snapshot")
            return vector
        mode = self.search_settings.retrieval_mode if mode is None else mode
        if mode not in RETRIEVAL_MODES:
            raise ValueError("Unknown retrieval mode")
        return StrategyRetriever(
            vector, active.lexical, self.search_settings, mode,
            self.reranker if rerank is not False else None,
        )

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        return self.pin().search(query, k)
