from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Sequence

from .config import Settings
from .critic import Critic
from .document_loader import CHUNK_ID_VERSION, load_builtin_documents
from .index_store import IndexSpec, SnapshotStore
from .ingestion import IngestedDocument, IngestionBatch, IngestionResult, scan_local_corpus
from .llm import LLMBackend, create_backend
from .logger import get_logger
from .pipeline import RAGPipeline
from .retriever import (
    FAISSRetriever,
    HashingEmbedder,
    SentenceTransformerEmbedder,
)


logger = get_logger(__name__)


@dataclass
class Runtime:
    settings: Settings
    retriever: FAISSRetriever
    backend: LLMBackend
    critic: Critic
    pipeline: RAGPipeline
    ingestion_results: tuple[IngestionResult, ...] = ()


def _select_embedder(settings: Settings):
    backend = settings.embedding_backend.replace("-", "_")
    adaptive = settings.rag_workflow != "direct" and settings.agent_adaptive_retrieval
    if (settings.retrieval_mode == "bm25" and not adaptive) or backend == "hashing" or (
        backend == "auto" and settings.llm_provider == "stub"
    ):
        return HashingEmbedder()
    if backend in {"sentence_transformers", "auto"}:
        return SentenceTransformerEmbedder(
            settings.embedding_model, revision=settings.embedding_model_revision,
            cache=settings.model_root, device=settings.model_device,
            batch_size=settings.embedding_batch_size,
        )
    raise RuntimeError(f"Unknown embedding backend: {backend}")


def build_runtime(
    settings: Settings | None = None,
    force_rebuild: bool = False,
    *,
    include_builtin_documents: bool = True,
    documents: Sequence[IngestedDocument] | None = None,
) -> Runtime:
    active_settings = settings or Settings.from_env()
    if documents is None and active_settings.corpus_id.startswith("session-"):
        raise ValueError("Session corpus IDs require explicit session documents")
    origin = (
        b"explicit" if documents is not None
        else b"directory:" + os.fsencode(os.path.abspath(active_settings.documents_dir))
    )
    binding = hashlib.sha256(origin + (b"+builtin" if include_builtin_documents else b"")).hexdigest()
    store = SnapshotStore(
        active_settings.snapshot_root, active_settings.corpus_id,
        active_settings.index_schema_version, binding=binding,
    )
    batch = (scan_local_corpus(active_settings) if documents is None
             else IngestionBatch(tuple(documents), ()))

    chunks = load_builtin_documents(active_settings) if include_builtin_documents else []
    chunks.extend(chunk for document in batch.documents for chunk in document.chunks)

    backend = create_backend(active_settings)
    embedder = _select_embedder(active_settings)
    embedding_model_name = (
        getattr(embedder, "model_name", None)
        or f"hashing-{getattr(embedder, 'dimension', 'unknown')}"
    )
    retriever = FAISSRetriever(
        index_path=active_settings.index_path,
        chunks_path=active_settings.chunks_path,
        embedding_model_name=embedding_model_name,
        embedder=embedder,
        store=store,
        search_settings=active_settings,
        spec=IndexSpec(
            embedding_model_name, getattr(embedder, "dimension", None),
            active_settings.chunk_size_words, active_settings.chunk_overlap_words,
            CHUNK_ID_VERSION, binding,
            embedding_revision=getattr(embedder, "revision", None),
            embedding_options=getattr(embedder, "identity_options", None),
        ),
    )
    preserved = batch.rejected and retriever.restore()
    if batch.rejected and (preserved or not all(
        result.code == "missing_directory" for result in batch.results
    )):
        rejected = sum(result.status == "rejected" for result in batch.results)
        logger.warning(
            "%s local documents could not be ingested. %s",
            rejected, "Using the previous snapshot" if preserved else "Using validated documents",
        )
    if not preserved:
        uploaded = {
            document.id: document.data for document in batch.documents if document.data is not None
        }
        if force_rebuild or not retriever.restore(chunks):
            retriever.build(chunks, uploaded_documents=uploaded)

    critic = Critic(backend=backend, backend_retries=1)
    pipeline = RAGPipeline(
        settings=active_settings,
        retriever=retriever.pin(),
        backend=backend,
        critic=critic,
    )
    return Runtime(
        settings=active_settings,
        retriever=retriever,
        backend=backend,
        critic=critic,
        pipeline=pipeline,
        ingestion_results=batch.results,
    )
