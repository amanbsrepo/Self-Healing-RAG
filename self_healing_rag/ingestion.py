"""Validate, parse, and stage corpus documents without publishing them."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from typing import BinaryIO, Callable, Iterable, Literal, Sequence

from .config import SUPPORTED_FILE_TYPES, Settings
from .document_loader import make_document_chunks
from .file_safety import checked_directory, read_regular_file, validate_corpus_id
from .models import Chunk
from .sample_data import BUILTIN_DOCUMENTS


MESSAGES = {
    "unsafe_name": "Use a plain filename without path separators or control characters.",
    "unsupported_type": "This file type is disabled or unsupported.",
    "too_large": "The file exceeds the configured size limit.",
    "unreadable": "The file cannot be read safely.",
    "missing_directory": "The configured document directory is unavailable.",
    "empty": "The file contains no extractable text.",
    "malformed": "The file could not be parsed as the selected format.",
    "encrypted_pdf": "Encrypted PDFs are unsupported.",
    "pdf_page_limit": "The PDF exceeds the configured page limit.",
    "pdf_timeout": "PDF extraction exceeded the configured time limit.",
    "text_limit": "The file exceeds the configured extracted-text limit.",
    "collision": "This filename is already used by different content.",
    "reserved_name": "This filename is reserved for a built-in document.",
    "corpus_limit": "Adding this file would exceed a corpus size or document limit.",
}


class DocumentRejected(ValueError):
    def __init__(self, code: str) -> None:
        super().__init__(MESSAGES[code])
        self.code = code


@dataclass(frozen=True)
class Upload:
    name: str
    stream: BinaryIO


@dataclass(frozen=True)
class IngestionResult:
    filename: str
    status: Literal["accepted", "duplicate", "rejected"]
    code: str
    message: str
    document_id: str | None = None


@dataclass(frozen=True)
class IngestedDocument:
    filename: str
    content_sha256: str
    size: int
    chunks: tuple[Chunk, ...]
    data: bytes | None = None

    @property
    def id(self) -> str:
        document_id = self.chunks[0].document_id
        assert document_id is not None
        return document_id


@dataclass(frozen=True)
class IngestionBatch:
    documents: tuple[IngestedDocument, ...]
    results: tuple[IngestionResult, ...]

    @property
    def rejected(self) -> bool:
        return any(item.status == "rejected" for item in self.results)


def normalize_filename(name: str) -> str:
    normalized = unicodedata.normalize("NFKC", name).strip()
    if (
        not normalized or normalized.startswith(".") or normalized.endswith(".")
        or "/" in normalized or "\\" in normalized or PureWindowsPath(normalized).drive
        or any(unicodedata.category(char).startswith("C") for char in normalized)
        or len(normalized.encode("utf-8")) > 180
        or re.fullmatch(r"(?i:con|prn|aux|nul|com[1-9]|lpt[1-9])", normalized.split(".")[0])
    ):
        raise DocumentRejected("unsafe_name")
    return normalized


def _pages(data: bytes, suffix: str, settings: Settings) -> list[tuple[int, str]]:
    if not data.strip():
        raise DocumentRejected("empty")
    if suffix == ".pdf":
        if b"%PDF-" not in data[:1024]:
            raise DocumentRejected("malformed")
        environment = {"SYSTEMROOT": os.environ["SYSTEMROOT"]} if "SYSTEMROOT" in os.environ else {}
        try:
            extracted = subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).with_name("pdf_worker.py")),
                 str(settings.max_pdf_pages), str(settings.max_extracted_chars)],
                input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                timeout=settings.pdf_timeout_seconds, env=environment,
            )
            response = json.loads(extracted.stdout)
        except subprocess.TimeoutExpired:
            raise DocumentRejected("pdf_timeout") from None
        except (OSError, subprocess.CalledProcessError, ValueError):
            raise DocumentRejected("malformed") from None
        if "error" in response:
            raise DocumentRejected(response["error"])
        return response["pages"]

    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DocumentRejected("malformed") from None
    if re.search(r"[\x00-\x08\x0b\x0e-\x1f\x7f]", text):
        raise DocumentRejected("malformed")
    if len(text) > settings.max_extracted_chars:
        raise DocumentRejected("text_limit")
    return [(1, text)]


def _collect(
    sources: Iterable[tuple[str, Callable[[], bytes]]],
    settings: Settings,
    existing: Sequence[IngestedDocument] = (),
    stage: Path | None = None,
) -> IngestionBatch:
    documents = list(existing)
    names = {document.filename.casefold(): document for document in documents}
    fingerprints = {document.content_sha256: document for document in documents}
    reserved = {name.casefold() for name, _ in BUILTIN_DOCUMENTS} if stage else set()
    total_size = sum(document.size for document in documents)
    results = []
    for raw_name, read in sources:
        name = "(invalid filename)"
        try:
            name = normalize_filename(raw_name)
            suffix = Path(name).suffix.lower()
            if suffix not in SUPPORTED_FILE_TYPES or suffix not in settings.supported_file_types:
                raise DocumentRejected("unsupported_type")
            key = name.casefold()
            if key in reserved:
                raise DocumentRejected("reserved_name")
            data = read()
            if len(data) > settings.max_upload_bytes:
                raise DocumentRejected("too_large")
            digest = hashlib.sha256(data).hexdigest()
            previous = names.get(key)
            if previous is not None and previous.content_sha256 != digest:
                raise DocumentRejected("collision")
            if digest in fingerprints:
                existing_document = fingerprints[digest]
                results.append(IngestionResult(
                    name, "duplicate", "duplicate", "This content is already in the corpus.",
                    existing_document.id,
                ))
                continue
            if (len(documents) >= settings.max_corpus_documents
                    or total_size + len(data) > settings.max_corpus_bytes):
                raise DocumentRejected("corpus_limit")
            pages = _pages(data, suffix, settings)
            chunks = tuple(make_document_chunks(name, pages, digest, settings))
            if not chunks:
                raise DocumentRejected("empty")
            if stage:
                # The filename is display metadata. Only a verified hash becomes a path.
                with (stage / digest).open("xb") as file:
                    file.write(data)
        except (DocumentRejected, OverflowError, OSError, ValueError) as exc:
            code = exc.code if isinstance(exc, DocumentRejected) else (
                "too_large" if isinstance(exc, OverflowError) else "unreadable"
            )
            results.append(IngestionResult(name, "rejected", code, MESSAGES[code]))
            continue

        document = IngestedDocument(name, digest, len(data), chunks, data if stage else None)
        documents.append(document)
        names[key] = fingerprints[digest] = document
        total_size += len(data)
        results.append(IngestionResult(name, "accepted", "accepted", "File validated.", document.id))
    return IngestionBatch(tuple(documents), tuple(results))


def ingest_local_paths(paths: Iterable[Path], settings: Settings) -> IngestionBatch:
    def sources():
        for path in paths:
            yield path.name, lambda path=path: read_regular_file(path, settings.max_upload_bytes)

    return _collect(sources(), settings)


def scan_local_corpus(settings: Settings) -> IngestionBatch:
    try:
        directory = checked_directory(settings.documents_dir)
        paths = sorted(path for path in directory.iterdir() if not path.name.startswith("."))
    except FileNotFoundError:
        return IngestionBatch((), (
            IngestionResult(
                "(document directory)", "rejected", "missing_directory", MESSAGES["missing_directory"]
            ),
        ))
    except OSError:
        return IngestionBatch((), (
            IngestionResult("(document directory)", "rejected", "unreadable", MESSAGES["unreadable"]),
        ))
    return ingest_local_paths(paths, settings)


def stage_uploads(
    settings: Settings,
    uploads: Sequence[Upload],
    current: Sequence[IngestedDocument],
) -> IngestionBatch:
    identifier = validate_corpus_id(settings.corpus_id)
    root = checked_directory(settings.corpus_root, create=True, parents=True)
    corpus = checked_directory(root / identifier, create=True)

    def read(upload: Upload) -> bytes:
        upload.stream.seek(0)
        return upload.stream.read(settings.max_upload_bytes + 1)

    with TemporaryDirectory(prefix=".uploads-", dir=corpus) as directory:
        return _collect(
            ((upload.name, lambda upload=upload: read(upload)) for upload in uploads),
            settings, current, Path(directory),
        )
