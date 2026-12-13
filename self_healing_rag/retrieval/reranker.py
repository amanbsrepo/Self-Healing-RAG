"""Score query/passage pairs with a pinned local cross-encoder."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import Settings
from ..local_models import load_model
from ..model_artifacts import ModelCacheError, approved_artifact
from ..models import RetrievedChunk
from ..request_budget import BudgetExceeded


class RerankError(RuntimeError):
    def __init__(self, code: str):
        self.code = code if code in {
            "reranker_input_limit", "reranker_duplicate_candidates", "reranker_model_unavailable",
            "reranker_inference_failed", "reranker_invalid_scores", "reranker_missing_provenance",
        } else "reranker_inference_failed"
        super().__init__(self.code)


class CrossEncoderReranker:
    def __init__(
        self, model: str, revision: str, cache: Path, device: str, batch_size: int,
        max_input_chars: int,
    ) -> None:
        self.artifact = approved_artifact("reranker", model, revision)
        self.cache = cache
        self.device = device
        self.batch_size = batch_size
        self.max_input_chars = max_input_chars

    @classmethod
    def from_settings(cls, settings: Settings) -> CrossEncoderReranker:
        return cls(
            settings.reranker_model, settings.reranker_model_revision, settings.model_root,
            settings.model_device, settings.rerank_batch_size, settings.max_context_chars,
        )

    def score(self, query: str, texts: Sequence[str]) -> np.ndarray:
        loaded = load_model("reranker", self.artifact, self.cache, self.device)
        return np.asarray(loaded.score(query, list(texts), batch_size=self.batch_size))

    def rerank(self, query: str, candidates: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        if (
            len(query) > self.max_input_chars
            or any(len(hit.chunk.text) > self.max_input_chars for hit in candidates)
        ):
            raise RerankError("reranker_input_limit")
        if len({hit.id for hit in candidates}) != len(candidates):
            raise RerankError("reranker_duplicate_candidates")
        try:
            scores = self.score(query, [hit.chunk.text for hit in candidates])
        except ModelCacheError:
            raise RerankError("reranker_model_unavailable") from None
        except BudgetExceeded:
            raise
        except RerankError:
            raise
        except Exception:
            raise RerankError("reranker_inference_failed") from None
        if not isinstance(scores, np.ndarray) or scores.shape != (len(candidates),):
            raise RerankError("reranker_invalid_scores")
        if scores.dtype.kind not in "fiu" or not np.isfinite(scores).all():
            raise RerankError("reranker_invalid_scores")
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
        ranked = []
        for rank, position in enumerate(order, 1):
            item = candidates[position]
            if item.provenance is None:
                raise RerankError("reranker_missing_provenance")
            ranked.append(replace(item, provenance=replace(
                item.provenance, candidate_rank=item.provenance.final_rank, final_rank=rank,
                reranker_score=float(scores[position]), reranked_rank=rank,
            )))
        return ranked
