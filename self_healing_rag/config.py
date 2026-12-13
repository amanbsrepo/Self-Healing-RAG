from __future__ import annotations

import os
import math
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from .model_artifacts import EMBEDDING_MODEL, EMBEDDING_REVISION, RERANKER_MODEL, RERANKER_REVISION

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_FILE_TYPES = (".txt", ".md", ".pdf")
INDEX_SCHEMA_VERSION = 2
RETRIEVAL_MODES = ("vector", "bm25", "hybrid")
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"


def _read_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _read_path(root: Path, name: str, default: Path) -> Path:
    value = Path(os.getenv(name, str(default)))
    return value if value.is_absolute() else root / value


def _positive_int(name: str, default: int) -> int:
    value = _read_int(name, default)
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


def _read_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, str(default)).strip().lower()
    if value in {"true", "1"}:
        return True
    if value in {"false", "0"}:
        return False
    raise ValueError(f"{name} must be true or false")


@dataclass(frozen=True)
class Settings:
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    documents_dir: Path = PROJECT_ROOT / "data" / "documents"
    index_path: Path = PROJECT_ROOT / "data" / "faiss_index.bin"
    chunks_path: Path = PROJECT_ROOT / "data" / "chunks.json"
    evaluation_results_path: Path = PROJECT_ROOT / "evaluation" / "results.md"

    embedding_model: str = EMBEDDING_MODEL
    embedding_backend: str = "auto"
    top_k: int = 5
    max_top_k: int = 10
    max_attempts: int = 3

    chunk_size_words: int = 100
    chunk_overlap_words: int = 20

    llm_provider: str = "stub"
    openai_model: str = "gpt-4o-mini"
    anthropic_model: str = DEFAULT_ANTHROPIC_MODEL
    openai_api_key: str | None = field(default=None, repr=False)
    anthropic_api_key: str | None = field(default=None, repr=False)

    corpus_id: str = "local"
    corpus_storage_dir: Path | None = None
    snapshot_storage_dir: Path | None = None
    index_schema_version: int = INDEX_SCHEMA_VERSION
    supported_file_types: tuple[str, ...] = SUPPORTED_FILE_TYPES
    max_upload_bytes: int = 10 * 1024 * 1024
    max_corpus_bytes: int = 50 * 1024 * 1024
    max_corpus_documents: int = 100
    max_pdf_pages: int = 100
    max_extracted_chars: int = 500_000
    pdf_timeout_seconds: int = 10
    max_model_calls: int = 12
    provider_timeout_seconds: float = 15.0
    request_deadline_seconds: float = 45.0
    provider_retries: int = 1
    max_query_chars: int = 2000
    max_rewrite_chars: int = 512
    max_context_chars: int = 20000
    max_response_chars: int = 16000
    max_output_tokens: int = 2048
    max_request_tokens: int = 64000
    retrieval_mode: str = "vector"
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    rrf_rank_constant: int = 60
    retrieval_candidate_k: int = 20
    embedding_model_revision: str = EMBEDDING_REVISION
    embedding_batch_size: int = 16
    reranker_enabled: bool = False
    reranker_model: str = RERANKER_MODEL
    reranker_model_revision: str = RERANKER_REVISION
    rerank_candidate_k: int = 20
    rerank_batch_size: int = 8
    model_device: str = "cpu"
    model_local_files_only: bool = True
    model_cache_dir: Path | None = None
    telemetry_enabled: bool = False
    telemetry_backend: str = "local"
    telemetry_redaction_enabled: bool = True
    telemetry_dir: Path | None = None
    telemetry_retention: int = 200
    langsmith_enabled: bool = False
    langsmith_project: str = "self-healing-rag"
    langsmith_api_key: str | None = field(default=None, repr=False)
    rag_workflow: str = "direct"
    agent_adaptive_retrieval: bool = False
    agent_max_planning_depth: int = 1
    agent_max_subquestions: int = 4
    agent_max_tool_calls: int = 8
    agent_max_retrieval_rounds: int = 2
    agent_max_graph_transitions: int = 24

    def __post_init__(self) -> None:
        bounds = {
            "top_k": (1, 1000), "max_top_k": (1, 1000), "max_attempts": (1, 20),
            "max_model_calls": (1, 100), "provider_retries": (0, 3),
            "max_query_chars": (1, 20000), "max_rewrite_chars": (1, 4096),
            "max_context_chars": (1, 500000), "max_response_chars": (1, 200000),
            "max_output_tokens": (1, 32768), "max_request_tokens": (1, 2000000),
            "rrf_rank_constant": (1, 1000000), "retrieval_candidate_k": (1, 1000),
            "embedding_batch_size": (1, 128), "rerank_candidate_k": (1, 100),
            "rerank_batch_size": (1, 64),
            "telemetry_retention": (1, 10000),
            "agent_max_planning_depth": (0, 1), "agent_max_subquestions": (1, 8),
            "agent_max_tool_calls": (1, 32), "agent_max_retrieval_rounds": (1, 4),
            "agent_max_graph_transitions": (1, 64),
        }
        for name, (minimum, maximum) in bounds.items():
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"{name.upper()} must be between {minimum} and {maximum}")
        for name in ("provider_timeout_seconds", "request_deadline_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 600:
                raise ValueError(f"{name.upper()} must be finite, positive, and at most 600")
        if self.retrieval_mode not in RETRIEVAL_MODES:
            raise ValueError("RETRIEVAL_MODE must be vector, bm25, or hybrid")
        if type(self.bm25_k1) not in (int, float) or not 0 < self.bm25_k1 <= 10:
            raise ValueError("BM25_K1 must be positive and at most 10")
        if type(self.bm25_b) not in (int, float) or not 0 <= self.bm25_b <= 1:
            raise ValueError("BM25_B must be between 0 and 1")
        if self.model_device not in ("cpu", "mps"):
            raise ValueError("MODEL_DEVICE must be cpu or mps")
        if self.model_local_files_only is not True:
            raise ValueError("Runtime model loading is local only. Use the explicit prefetch command.")
        if type(self.reranker_enabled) is not bool:
            raise ValueError("RERANKER_ENABLED must be true or false")
        if self.telemetry_backend not in {"local", "langsmith"}:
            raise ValueError("TELEMETRY_BACKEND must be local or langsmith")
        if self.rag_workflow not in {"direct", "routed", "agentic"}:
            raise ValueError("RAG_WORKFLOW must be direct, routed, or agentic")
        if self.rag_workflow != "direct" and self.llm_provider != "stub":
            raise ValueError("Routed and agentic workflows require LLM_PROVIDER=stub")
        for option in ("telemetry_enabled", "telemetry_redaction_enabled", "langsmith_enabled",
                       "agent_adaptive_retrieval"):
            if type(getattr(self, option)) is not bool:
                raise ValueError(f"{option.upper()} must be true or false")

    @property
    def corpus_root(self) -> Path:
        return self.corpus_storage_dir or self.data_dir / "corpora"

    @property
    def snapshot_root(self) -> Path:
        return self.snapshot_storage_dir or self.index_path.parent / "snapshots"

    @property
    def model_root(self) -> Path:
        return self.model_cache_dir or self.data_dir / "models"

    @classmethod
    def from_env(cls, project_root: Path | None = None) -> "Settings":
        root = (project_root or PROJECT_ROOT).resolve()
        load_dotenv(root / ".env")

        top_k = _positive_int("TOP_K", 5)
        max_top_k = _positive_int("MAX_TOP_K", 2 * top_k)
        max_attempts = _positive_int("MAX_ATTEMPTS", 3)

        chunk_size = max(20, _read_int("CHUNK_SIZE_WORDS", 100))
        overlap = max(0, _read_int("CHUNK_OVERLAP_WORDS", 20))
        if overlap >= chunk_size:
            raise ValueError(
                "CHUNK_OVERLAP_WORDS must be smaller than CHUNK_SIZE_WORDS"
            )

        provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        if provider not in {"auto", "stub", "openai", "anthropic"}:
            raise ValueError(
                "LLM_PROVIDER must be auto, stub, openai, or anthropic"
            )

        embedding_backend = (
            os.getenv("EMBEDDING_BACKEND", "auto").strip().lower().replace("-", "_")
        )
        if embedding_backend not in {
            "auto",
            "hashing",
            "sentence_transformers",
        }:
            raise ValueError(
                "EMBEDDING_BACKEND must be auto, hashing, or sentence_transformers"
            )

        openai_key = os.getenv("OPENAI_API_KEY") or None
        anthropic_key = os.getenv("ANTHROPIC_API_KEY") or None

        if provider == "auto":
            if openai_key:
                provider = "openai"
            elif anthropic_key:
                provider = "anthropic"
            else:
                provider = "stub"

        data_dir = _read_path(root, "DATA_DIR", root / "data")
        index_path = _read_path(root, "FAISS_INDEX_PATH", data_dir / "faiss_index.bin")
        configured_types = os.getenv("SUPPORTED_FILE_TYPES", ",".join(SUPPORTED_FILE_TYPES))
        supported = tuple(dict.fromkeys(
            "." + value.strip().lower().lstrip(".") for value in configured_types.split(",")
        ))
        if not set(supported) <= set(SUPPORTED_FILE_TYPES):
            raise ValueError("SUPPORTED_FILE_TYPES must contain only .txt, .md, and .pdf")
        schema = _read_int("INDEX_SCHEMA_VERSION", INDEX_SCHEMA_VERSION)
        if schema != INDEX_SCHEMA_VERSION:
            raise ValueError(f"INDEX_SCHEMA_VERSION must be {INDEX_SCHEMA_VERSION}")

        return cls(
            project_root=root,
            data_dir=data_dir,
            documents_dir=_read_path(
                root,
                "DOCUMENTS_DIR",
                data_dir / "documents",
            ),
            index_path=index_path,
            chunks_path=_read_path(
                root,
                "CHUNKS_METADATA_PATH",
                data_dir / "chunks.json",
            ),
            evaluation_results_path=root / "evaluation" / "results.md",
            embedding_model=os.getenv("EMBEDDING_MODEL", EMBEDDING_MODEL),
            embedding_backend=embedding_backend,
            top_k=top_k,
            max_top_k=max_top_k,
            max_attempts=max_attempts,
            chunk_size_words=chunk_size,
            chunk_overlap_words=overlap,
            llm_provider=provider,
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            anthropic_model=os.getenv("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL),
            openai_api_key=openai_key,
            anthropic_api_key=anthropic_key,
            corpus_id=os.getenv("CORPUS_ID", "local"),
            corpus_storage_dir=_read_path(root, "CORPUS_STORAGE_DIR", data_dir / "corpora"),
            snapshot_storage_dir=_read_path(
                root, "SNAPSHOT_STORAGE_DIR", index_path.parent / "snapshots"
            ),
            index_schema_version=schema,
            supported_file_types=supported,
            max_upload_bytes=_positive_int("MAX_UPLOAD_BYTES", 10 * 1024 * 1024),
            max_corpus_bytes=_positive_int("MAX_CORPUS_BYTES", 50 * 1024 * 1024),
            max_corpus_documents=_positive_int("MAX_CORPUS_DOCUMENTS", 100),
            max_pdf_pages=_positive_int("MAX_PDF_PAGES", 100),
            max_extracted_chars=_positive_int("MAX_EXTRACTED_CHARS", 500_000),
            pdf_timeout_seconds=_positive_int("PDF_TIMEOUT_SECONDS", 10),
            max_model_calls=_positive_int("MAX_MODEL_CALLS", 12),
            provider_timeout_seconds=float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "15")),
            request_deadline_seconds=float(os.getenv("REQUEST_DEADLINE_SECONDS", "45")),
            provider_retries=_read_int("PROVIDER_RETRIES", 1),
            max_query_chars=_positive_int("MAX_QUERY_CHARS", 2000),
            max_rewrite_chars=_positive_int("MAX_REWRITE_CHARS", 512),
            max_context_chars=_positive_int("MAX_CONTEXT_CHARS", 20000),
            max_response_chars=_positive_int("MAX_RESPONSE_CHARS", 16000),
            max_output_tokens=_positive_int("MAX_OUTPUT_TOKENS", 2048),
            max_request_tokens=_positive_int("MAX_REQUEST_TOKENS", 64000),
            retrieval_mode=os.getenv("RETRIEVAL_MODE", "vector").strip().lower(),
            bm25_k1=float(os.getenv("BM25_K1", "1.2")),
            bm25_b=float(os.getenv("BM25_B", "0.75")),
            rrf_rank_constant=_positive_int("RRF_RANK_CONSTANT", 60),
            retrieval_candidate_k=_positive_int("RETRIEVAL_CANDIDATE_K", 20),
            embedding_model_revision=os.getenv("EMBEDDING_MODEL_REVISION", EMBEDDING_REVISION),
            embedding_batch_size=_positive_int("EMBEDDING_BATCH_SIZE", 16),
            reranker_enabled=_read_bool("RERANKER_ENABLED", False),
            reranker_model=os.getenv("RERANKER_MODEL", RERANKER_MODEL),
            reranker_model_revision=os.getenv("RERANKER_MODEL_REVISION", RERANKER_REVISION),
            rerank_candidate_k=_positive_int("RERANK_CANDIDATE_K", 20),
            rerank_batch_size=_positive_int("RERANK_BATCH_SIZE", 8),
            model_device=os.getenv("MODEL_DEVICE", "cpu").strip().lower(),
            model_local_files_only=_read_bool("MODEL_LOCAL_FILES_ONLY", True),
            model_cache_dir=_read_path(root, "MODEL_CACHE_DIR", data_dir / "models"),
            telemetry_enabled=_read_bool("TELEMETRY_ENABLED", False),
            telemetry_backend=os.getenv("TELEMETRY_BACKEND", "local").strip().lower(),
            telemetry_redaction_enabled=_read_bool("TELEMETRY_REDACTION_ENABLED", True),
            telemetry_dir=_read_path(root, "TELEMETRY_DIR", data_dir / "telemetry"),
            telemetry_retention=_positive_int("TELEMETRY_RETENTION", 200),
            langsmith_enabled=_read_bool("LANGSMITH_ENABLED", False),
            langsmith_project=os.getenv("LANGSMITH_PROJECT", "self-healing-rag").strip(),
            langsmith_api_key=os.getenv("LANGSMITH_API_KEY") or None,
            rag_workflow=os.getenv("RAG_WORKFLOW", "direct").strip().lower(),
            agent_adaptive_retrieval=_read_bool("AGENT_ADAPTIVE_RETRIEVAL", False),
            agent_max_planning_depth=_read_int("AGENT_MAX_PLANNING_DEPTH", 1),
            agent_max_subquestions=_positive_int("AGENT_MAX_SUBQUESTIONS", 4),
            agent_max_tool_calls=_positive_int("AGENT_MAX_TOOL_CALLS", 8),
            agent_max_retrieval_rounds=_positive_int("AGENT_MAX_RETRIEVAL_ROUNDS", 2),
            agent_max_graph_transitions=_positive_int("AGENT_MAX_GRAPH_TRANSITIONS", 24),
        )
