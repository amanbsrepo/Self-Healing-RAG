"""Select a ranking strategy while keeping both branches on one snapshot."""
from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING

from ..models import RetrievedChunk, RetrievalProvenance
from ..telemetry import annotate, span
from .bm25 import BM25Index
from .fusion import fuse
from .reranker import CrossEncoderReranker, RerankError

if TYPE_CHECKING:
    from ..config import Settings
    from ..index_store import IndexSnapshot
    from ..retriever import SnapshotRetriever


@dataclass(frozen=True)
class SearchProfile:
    hits: list[RetrievedChunk]
    vector_ms: float | None = None
    bm25_ms: float | None = None
    fusion_ms: float | None = None
    vector_candidates: int = 0
    bm25_candidates: int = 0
    embedding_ms: float | None = None
    rerank_ms: float | None = None
    rerank_status: str = "disabled"
    pre_rerank: tuple[RetrievedChunk, ...] = ()


@dataclass(frozen=True)
class StrategyRetriever:
    vector: SnapshotRetriever
    lexical: BM25Index | None
    settings: Settings
    mode: str
    reranker: CrossEncoderReranker | None = None

    @property
    def snapshot(self) -> IndexSnapshot:
        assert self.vector.snapshot is not None
        return self.vector.snapshot

    def __post_init__(self) -> None:
        if self.mode in {"bm25", "hybrid"} and (
            self.lexical is None or self.lexical.fingerprint != self.snapshot.fingerprint
            or self.lexical.chunks != self.snapshot.chunks
        ):
            raise ValueError("BM25 must belong to the same pinned snapshot as FAISS")

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        return self.profile(query, k).hits

    def profile(self, query: str, k: int) -> SearchProfile:
        depth = min(k, self.settings.max_top_k)
        if depth <= 0 or not query.strip():
            return SearchProfile([], rerank_status="skipped_empty" if self.reranker else "disabled")
        candidates = min(self.settings.retrieval_candidate_k, self.settings.max_top_k)
        rerank_k = min(self.settings.rerank_candidate_k, self.settings.max_top_k)
        rank_depth = max(depth, rerank_k) if self.reranker else depth
        vector = []
        sparse = []
        vector_ms = bm25_ms = fusion_ms = embedding_ms = None
        if self.mode != "bm25":
            started = perf_counter()
            with span("vector_search"):
                vector, embedding_ms = self.vector.search_measured(
                    query, candidates if self.mode == "hybrid" else rank_depth
                )
                annotate(retrieved_count=len(vector))
            vector_ms = (perf_counter() - started) * 1000
        if self.mode != "vector":
            assert self.lexical is not None
            started = perf_counter()
            with span("bm25_search"):
                sparse = self.lexical.search(
                    query, candidates if self.mode == "hybrid" else min(candidates, rank_depth)
                )
                annotate(retrieved_count=len(sparse))
            bm25_ms = (perf_counter() - started) * 1000
        snapshot_id = self.snapshot.snapshot_id
        if self.mode == "hybrid":
            started = perf_counter()
            with span("rrf"):
                hits = fuse(
                    vector, sparse, k=rank_depth, rank_constant=self.settings.rrf_rank_constant,
                    snapshot_id=snapshot_id,
                )
                annotate(retrieved_count=len(hits))
            fusion_ms = (perf_counter() - started) * 1000
        else:
            hits = []
            for rank, item in enumerate(vector if self.mode == "vector" else sparse, 1):
                ranking = (
                    {"vector_rank": rank, "vector_score": item.score}
                    if self.mode == "vector" else {"bm25_rank": rank, "bm25_score": item.score}
                )
                hits.append(replace(item, provenance=RetrievalProvenance(snapshot_id, rank, **ranking)))
        rerank_status = "disabled"
        rerank_ms = None
        shortlist = ()
        if self.reranker:
            rerank_status = "skipped_empty"
            if hits:
                shortlist = tuple(hits[:rerank_k])
                started = perf_counter()
                with span("reranking", retrieved_count=len(shortlist)):
                    try:
                        hits = [*self.reranker.rerank(query, shortlist), *hits[rerank_k:]]
                    except RerankError as exc:
                        annotate(outcome="error", error_category=exc.code, rerank_status="failed")
                        raise
                    annotate(rerank_status="applied")
                rerank_ms = (perf_counter() - started) * 1000
                rerank_status = "applied"
        return SearchProfile(
            hits[:depth], vector_ms, bm25_ms, fusion_ms, len(vector), len(sparse),
            embedding_ms, rerank_ms, rerank_status, shortlist,
        )
