"""Manage the corpus owned by one Streamlit session."""
from __future__ import annotations

from dataclasses import dataclass, replace
from threading import Lock
from typing import Sequence
from uuid import uuid4

from .config import Settings
from .ingestion import IngestedDocument, IngestionResult, Upload, stage_uploads
from .logger import get_logger
from .runtime import Runtime, build_runtime


logger = get_logger(__name__)


@dataclass(frozen=True)
class UploadUpdate:
    results: tuple[IngestionResult, ...]
    published: bool = False
    error: str | None = None


class SessionCorpus:
    def __init__(self, settings: Settings) -> None:
        self.settings = replace(settings, corpus_id=f"session-{uuid4().hex}")
        self._documents: tuple[IngestedDocument, ...] = ()
        self._runtime: Runtime | None = None
        self._lock = Lock()

    def runtime(self) -> Runtime:
        with self._lock:
            if self._runtime is None:
                self._runtime = build_runtime(self.settings, documents=self._documents)
            return self._runtime

    def ingest(self, uploads: Sequence[Upload]) -> UploadUpdate:
        with self._lock:
            try:
                batch = stage_uploads(self.settings, uploads, self._documents)
            except OSError:
                logger.warning("Session upload staging failed")
                return UploadUpdate((), error="The upload could not be staged.")
            if batch.rejected:
                return UploadUpdate(
                    batch.results, error="The upload batch was rejected. Your corpus is unchanged."
                )
            if len(batch.documents) == len(self._documents):
                return UploadUpdate(batch.results)
            try:
                candidate = build_runtime(
                    self.settings, force_rebuild=True, documents=batch.documents
                )
            except Exception:
                logger.warning("Session snapshot rebuild failed")
                return UploadUpdate(
                    batch.results, error="The index could not be rebuilt. Your corpus is unchanged."
                )
            self._documents = batch.documents
            self._runtime = candidate
            return UploadUpdate(batch.results, published=True)
