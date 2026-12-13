from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .config import Settings
from .models import Chunk
from .sample_data import BUILTIN_DOCUMENTS


CHUNK_ID_VERSION = 2


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = re.sub(r"[ \t]+", " ", text.strip())
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", normalized)
        if paragraph.strip()
    ]

    units: list[str] = []
    for paragraph in paragraphs:
        sentences = [
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+", paragraph)
            if sentence.strip()
        ]
        for sentence in sentences:
            words = sentence.split()
            if len(words) <= chunk_size:
                units.append(sentence)
                continue
            for start in range(0, len(words), chunk_size):
                units.append(" ".join(words[start : start + chunk_size]))

    chunks: list[str] = []
    current: list[str] = []
    current_size = 0

    for unit in units:
        unit_size = len(unit.split())
        if current and current_size + unit_size > chunk_size:
            chunks.append(" ".join(current))

            overlap_units: list[str] = []
            overlap_size = 0
            for previous in reversed(current):
                previous_size = len(previous.split())
                if overlap_size + previous_size > overlap:
                    break
                overlap_units.insert(0, previous)
                overlap_size += previous_size

            current = overlap_units
            current_size = overlap_size

        if current and current_size + unit_size > chunk_size:
            current = []
            current_size = 0

        current.append(unit)
        current_size += unit_size

    if current:
        chunks.append(" ".join(current))
    return chunks


def make_document_chunks(
    source: str,
    pages: list[tuple[int, str]],
    content_sha256: str,
    settings: Settings,
    *,
    namespace: str = "local",
) -> list[Chunk]:
    identity = f"{namespace}\0{source.casefold()}\0{content_sha256}"
    document_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    chunking = f"w{settings.chunk_size_words}-o{settings.chunk_overlap_words}"
    return [
        Chunk(
            id=(f"v{CHUNK_ID_VERSION}::{document_id}::{chunking}"
                f"::page-{page:03d}::chunk-{ordinal:03d}"),
            text=piece,
            source=source,
            page=page,
            document_id=document_id,
            content_sha256=content_sha256,
            ordinal=ordinal,
        )
        for page, text in pages
        for ordinal, piece in enumerate(
            _split_text(text, settings.chunk_size_words, settings.chunk_overlap_words)
        )
    ]


def load_builtin_documents(settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for source, text in BUILTIN_DOCUMENTS:
        chunks.extend(
            make_document_chunks(
                source, [(1, text)], hashlib.sha256(text.encode("utf-8")).hexdigest(),
                settings, namespace="builtin",
            )
        )
    return chunks


def load_local_documents(
    paths: list[Path],
    settings: Settings,
) -> list[Chunk]:
    """Keep the original chunk-list API for callers importing this loader."""
    from .ingestion import ingest_local_paths

    return [chunk for doc in ingest_local_paths(paths, settings).documents for chunk in doc.chunks]
