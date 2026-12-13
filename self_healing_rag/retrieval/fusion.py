"""Fuse independently ranked candidate lists using stable chunk identifiers."""
from __future__ import annotations

from typing import Sequence

from ..models import RetrievedChunk, RetrievalProvenance


def fuse(
    vector: Sequence[RetrievedChunk], sparse: Sequence[RetrievedChunk], *,
    k: int, rank_constant: int, snapshot_id: str,
) -> list[RetrievedChunk]:
    if type(rank_constant) is not int or rank_constant <= 0:
        raise ValueError("The RRF rank constant must be a positive integer")
    if k <= 0:
        return []
    vectors, keywords = {}, {}
    chunks = {}
    for results, ranks in ((vector, vectors), (sparse, keywords)):
        for rank, item in enumerate(results, 1):
            if item.provenance is not None and item.provenance.snapshot_id != snapshot_id:
                raise ValueError("Cannot fuse results from different snapshots")
            if chunks.setdefault(item.id, item.chunk) != item.chunk:
                raise ValueError("A fused chunk ID refers to different evidence")
            ranks.setdefault(item.id, (rank, item.score))

    scores = {
        chunk_id: sum(1 / (rank_constant + ranks[chunk_id][0])
                      for ranks in (vectors, keywords) if chunk_id in ranks)
        for chunk_id in chunks
    }
    best = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))[:k]
    results = []
    for final_rank, chunk_id in enumerate(best, 1):
        vector_rank, vector_score = vectors.get(chunk_id, (None, None))
        bm25_rank, bm25_score = keywords.get(chunk_id, (None, None))
        results.append(RetrievedChunk(
            chunks[chunk_id], scores[chunk_id], RetrievalProvenance(
                snapshot_id, final_rank, vector_rank, vector_score, bm25_rank, bm25_score,
                scores[chunk_id],
            ),
        ))
    return results
