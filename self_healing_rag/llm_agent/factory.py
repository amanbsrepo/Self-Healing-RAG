"""Build an agent over the existing versioned FAISS + BM25 index."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ..config import Settings
from ..ingestion import IngestedDocument, Upload, stage_uploads
from ..runtime import build_runtime
from .agent import RAGAgent
from .client import ChatClient


def index_settings(data_dir: Path, corpus_id: str, **changes) -> Settings:
    options = {
        "data_dir": data_dir, "documents_dir": data_dir / "unused", "index_path": data_dir / "unused.faiss",
        "corpus_id": corpus_id, "llm_provider": "stub", "embedding_backend": "hashing",
        "retrieval_mode": "hybrid", "top_k": 5, "max_top_k": 10,
        "chunk_size_words": 60, "chunk_overlap_words": 10, **changes,
    }
    return Settings(**options)


def documents_from_folder(folder: Path, settings: Settings) -> tuple[IngestedDocument, ...]:
    files = sorted(path for path in folder.iterdir() if path.suffix in settings.supported_file_types)
    return documents_from_uploads([(path.name, path.read_bytes()) for path in files], settings)


def documents_from_uploads(files: Sequence[tuple[str, bytes]], settings: Settings,
                           existing: tuple[IngestedDocument, ...] = ()) -> tuple[IngestedDocument, ...]:
    from io import BytesIO

    batch = stage_uploads(settings, [Upload(name, BytesIO(data)) for name, data in files], existing)
    if batch.rejected:
        problems = [f"{item.filename}: {item.message}" for item in batch.results if item.status == "rejected"]
        raise ValueError("; ".join(problems))
    return batch.documents


def build_agent(client: ChatClient, settings: Settings, documents: Sequence[IngestedDocument]) -> RAGAgent:
    runtime = build_runtime(replace(settings, llm_provider="stub"), include_builtin_documents=False,
                            documents=documents)
    return RAGAgent(client, runtime.retriever.pin("hybrid"))
