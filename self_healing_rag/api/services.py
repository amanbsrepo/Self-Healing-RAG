"""Corpus ownership, bounded synchronous work, and public result conversion."""
from __future__ import annotations

import asyncio
import binascii
import hashlib
import os
from base64 import b64decode
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date
from functools import lru_cache
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic

from ..file_safety import checked_directory
from ..guardrails import unsafe_text, valid_text
from ..ingestion import DocumentRejected, IngestedDocument, Upload, normalize_filename, scan_local_corpus, stage_uploads
from ..local_models import close_model_worker
from ..models import FALLBACK_ANSWER, PipelineResult
from ..pipeline import RAGPipeline
from ..llm_agent import AgentAnswer, ChatClient, RAGAgent
from ..runtime import Runtime, build_runtime
from .config import APISettings
from .schemas import DocumentRequest, DocumentResponse, EvidenceLocation, Performance, PublicCitation, QueryRequest
from .schemas import QueryResponse


class APIProblem(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message


def deadline_error() -> APIProblem:
    return APIProblem(504, "deadline", "The request deadline expired.")


def overloaded() -> APIProblem:
    return APIProblem(429, "overloaded", "The service is at its concurrent request limit.")


class WorkPool:
    """Reject overload without a queue and hold admission until blocking work exits."""
    def __init__(self, limit: int):
        self.limit = limit
        self.executor = ThreadPoolExecutor(max_workers=limit, thread_name_prefix="rag-api")
        self.active: set[asyncio.Future] = set()
        self.closed = False

    def _completed(self, future: asyncio.Future) -> None:
        self.active.discard(future)
        if not future.cancelled():
            future.exception()  # Consume errors after a timeout or disconnect.

    async def run(self, deadline: float, task, *args):
        if deadline <= monotonic():
            raise deadline_error()
        if self.closed or len(self.active) >= self.limit:
            raise overloaded()
        submitted = monotonic()

        def work():
            started = monotonic()
            if started >= deadline:
                raise deadline_error()
            return task(*args), (started - submitted) * 1000

        future = asyncio.get_running_loop().run_in_executor(self.executor, work)
        self.active.add(future)
        future.add_done_callback(self._completed)
        try:
            return await asyncio.wait_for(asyncio.shield(future), max(0, deadline - monotonic()))
        except TimeoutError:
            raise deadline_error() from None

    async def close(self) -> None:
        self.closed = True
        await asyncio.to_thread(self.executor.shutdown, wait=True, cancel_futures=True)


class Corpus:
    def __init__(self, config: APISettings):
        self.config = config
        identity = "api-demo"
        if not config.demo_mode:
            assert config.documents_dir is not None
            identity = "api-private-" + hashlib.sha256(os.fsencode(config.documents_dir)).hexdigest()[:32]
        self.settings = config.rag_settings(identity)
        self.runtime: Runtime | None = None
        self._documents: tuple[IngestedDocument, ...] = ()
        self._update = Lock()
        self._runtime_lock = Lock()
        self._pipeline = lru_cache(maxsize=32)(self._compile_pipeline)
        self._client = ChatClient(config.llm) if config.llm else None
        self._agent = lru_cache(maxsize=1)(self._compile_agent)
        self._agent_day, self._agent_used = date.today(), 0

    def initialize(self) -> None:
        if not self.config.demo_mode:
            directory = checked_directory(self.settings.documents_dir, create=self.config.allow_ingestion, parents=True)
            if directory == self.settings.data_dir or self.settings.data_dir.is_relative_to(directory):
                raise ValueError("Private documents and API runtime data require separate directories")
            checked = scan_local_corpus(self.settings)
            if checked.rejected:
                raise ValueError("Private corpus validation failed")
            self._documents = checked.documents
        self.runtime = build_runtime(
            self.settings, include_builtin_documents=self.config.demo_mode, documents=self._documents,
        )

    @property
    def ready(self) -> bool:
        return self.runtime is not None and self.runtime.retriever.snapshot is not None

    def _compile_pipeline(self, snapshot_id: str, mode: str, workflow: str, top_k: int) -> RAGPipeline:
        # Called with the publication lock held to pair the cache key and pinned runtime.
        runtime = self.runtime
        assert runtime is not None and runtime.retriever.snapshot is not None
        assert snapshot_id == runtime.retriever.snapshot.snapshot_id
        settings = replace(self.settings, top_k=top_k, rag_workflow=workflow, retrieval_mode=mode)
        return RAGPipeline(settings, runtime.retriever.pin(mode), runtime.backend, runtime.critic)

    def options(self, query: QueryRequest) -> tuple[str, str, int]:
        mode = query.retrieval_mode or ("hybrid" if "hybrid" in self.config.retrieval_modes
                                        else self.config.retrieval_modes[0])
        workflow = query.workflow or ("direct" if "direct" in self.config.workflows else self.config.workflows[0])
        depth = query.retrieval.top_k if query.retrieval else self.settings.top_k
        if mode not in self.config.retrieval_modes or workflow not in self.config.workflows:
            raise APIProblem(422, "mode_not_allowed", "The requested mode is disabled by the server.")
        if depth > self.config.max_top_k:
            raise APIProblem(422, "retrieval_limit", "The requested retrieval depth exceeds the server limit.")
        if not valid_text(query.question, self.config.max_question_chars):
            raise APIProblem(422, "invalid_question", "The question is empty, too long, or contains invalid characters.")
        if unsafe_text(query.question):
            raise APIProblem(422, "unsafe_input", "The question was rejected by input validation.")
        return mode, workflow, depth

    def query(self, question: str, mode: str, workflow: str, depth: int, deadline: float) -> PipelineResult:
        # Capture the runtime atomically. The existing native snapshot remains valid across publication.
        with self._runtime_lock:
            runtime = self.runtime
            if runtime is None or runtime.retriever.snapshot is None:
                raise APIProblem(503, "not_ready", "The authorized corpus is not ready.")
            pipeline = self._pipeline(runtime.retriever.snapshot.snapshot_id, mode, workflow, depth)
        if monotonic() >= deadline:
            raise deadline_error()
        return pipeline.run(question, deadline=deadline)

    def _compile_agent(self, snapshot_id: str) -> RAGAgent:
        assert self._client is not None and self.runtime is not None
        return RAGAgent(self._client, self.runtime.retriever.pin("hybrid"))

    def ask_agent(self, question: str, deadline: float) -> AgentAnswer:
        if self._client is None:
            raise APIProblem(404, "not_found", "The LLM agent is disabled on this server.")
        with self._runtime_lock:
            if not self.ready:
                raise APIProblem(503, "not_ready", "The authorized corpus is not ready.")
            if self._agent_day != date.today():
                self._agent_day, self._agent_used = date.today(), 0
            if self._agent_used >= self.config.llm_daily_limit:
                raise APIProblem(429, "daily_limit", "The daily LLM question limit has been reached.")
            self._agent_used += 1
            agent = self._agent(self.runtime.retriever.snapshot.snapshot_id)
        # Leave time to return the finished result before the HTTP deadline.
        return agent.run(question, deadline=deadline - 1)

    def ingest(self, command: DocumentRequest, request_id: str, deadline: float) -> DocumentResponse:
        if not self.config.allow_ingestion or self.config.demo_mode:
            raise APIProblem(404, "not_found", "This operation is unavailable.")
        if self.runtime is None:
            raise APIProblem(503, "not_ready", "The authorized corpus is not ready.")
        try:
            filename = normalize_filename(command.filename)
            data = b64decode(command.content_base64, validate=True)
        except (DocumentRejected, binascii.Error, ValueError):
            raise APIProblem(422, "invalid_document", "The upload filename or encoding is invalid.") from None

        if not self._update.acquire(blocking=False):
            raise APIProblem(409, "upload_in_progress", "Another corpus operation is in progress.")
        try:
            batch = stage_uploads(self.settings, [Upload(filename, BytesIO(data))], self._documents)
            result = batch.results[0]
            if result.status == "rejected":
                status = 409 if result.code in {"collision", "corpus_limit"} else (
                    413 if result.code == "too_large" else 422
                )
                raise APIProblem(status, "invalid_document", "The document did not pass corpus validation.")
            assert result.document_id is not None
            if result.status == "accepted":
                if monotonic() >= deadline:
                    raise deadline_error()
                candidate = build_runtime(self.settings, force_rebuild=True, include_builtin_documents=False,
                                          documents=batch.documents)
                self._publish_file(filename, data, deadline)
                with self._runtime_lock:
                    self._documents = batch.documents
                    self.runtime = candidate
                    self._pipeline.cache_clear()
                    self._agent.cache_clear()
            return DocumentResponse(status=result.status, document_id=result.document_id, request_id=request_id)
        finally:
            self._update.release()

    def _publish_file(self, filename: str, data: bytes, deadline: float) -> None:
        directory = checked_directory(self.settings.documents_dir)
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(dir=directory, prefix=".rag-upload-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if monotonic() >= deadline:
                raise deadline_error()
            os.link(temporary, directory / filename, follow_symlinks=False)
        except FileExistsError:
            raise APIProblem(409, "document_exists", "A document with this name already exists.") from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def close(self) -> None:
        self._pipeline.cache_clear()
        if self.config.embedding_backend != "hashing" or self.config.reranker_enabled:
            close_model_worker()


def _display_name(value: str) -> str:
    try:
        return normalize_filename(PurePosixPath(value.replace("\\", "/")).name)
    except DocumentRejected:
        return "document"


def serialize_query(result: PipelineResult, workflow: str, request_id: str, elapsed: float,
                    queue_wait: float) -> tuple[int, QueryResponse]:
    reason = result.fallback_reason
    status_code = 200
    if reason == "budget_exhausted":
        status_code = 504 if result.failure_code == "deadline" else 503
    elif reason == "retrieval_error":
        status_code = 503
    elif reason in {"generation_error", "critic_error", "invalid_output"}:
        status_code = 502
    elif reason == "unsafe_input":
        status_code = 422
    grounded = result.grounded and bool(result.citations) and status_code == 200
    spans: dict[str, set[tuple[int, int]]] = {}
    if grounded:
        for claim in result.claims:
            for evidence in claim.evidence_spans:
                spans.setdefault(evidence.chunk_id, set()).add((evidence.start, evidence.end))
    citations = [
        PublicCitation(chunk_id=item.chunk_id, source=_display_name(item.source), page=item.page,
                       evidence=[EvidenceLocation(start=start, end=end) for start, end in sorted(spans.get(item.chunk_id, ()))])
        for item in result.citations
    ] if grounded else []
    return status_code, QueryResponse(
        status="grounded" if grounded else "abstained" if status_code == 200 else "service_error",
        answer=result.answer if grounded else FALLBACK_ANSWER, grounded=grounded,
        fallback_reason=reason if reason or grounded else "unsupported_claims",
        citations=citations, retrieval_mode=result.retrieval_mode, workflow=workflow, attempts=result.attempts,
        request_id=request_id, run_id=result.run_id,
        performance=Performance(elapsed_ms=round(elapsed, 3), queue_wait_ms=round(queue_wait, 3),
                                model_calls=result.model_calls, tool_calls=result.agency.tool_calls if result.agency else 0),
        clarification=result.agency.clarification if result.agency else None,
    )
