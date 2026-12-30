"""HTTP-specific settings. The service never reads the project's dotenv file."""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from ..config import PROJECT_ROOT, RETRIEVAL_MODES, Settings
from ..llm_agent.client import LLMSettings


WORKFLOWS = ("direct", "routed", "agentic")
DEFAULT_HOSTS = ("localhost", "127.0.0.1", "[::1]")


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, str(default)).lower()
    if raw not in {"true", "false", "1", "0"}:
        raise ValueError(f"Invalid {name}")
    return raw in {"true", "1"}


def _list(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item.strip() for item in os.getenv(name, ",".join(default)).split(",") if item.strip()))


def _path(name: str) -> Path | None:
    value = os.getenv(name)
    return Path(value).expanduser().absolute() if value else None


def _valid_origin(origin: str) -> bool:
    try:
        value = urlsplit(origin)
        return (value.scheme in {"http", "https"} and value.hostname is not None and value.hostname != "*"
                and value.username is None and value.password is None and 0 < (value.port or 80) <= 65535
                and not (value.path or value.query or value.fragment) and not any(c.isspace() for c in origin))
    except ValueError:
        return False


@dataclass(frozen=True)
class APISettings:
    host: str = "127.0.0.1"
    port: int = 8000
    demo_mode: bool = True
    auth_mode: str = "none"
    token: str | None = field(default=None, repr=False)
    data_dir: Path = PROJECT_ROOT / "data" / "api"
    documents_dir: Path | None = None
    model_cache: Path = PROJECT_ROOT / "data" / "models"
    embedding_backend: str = "hashing"
    reranker_enabled: bool = False
    local_telemetry: bool = False
    allow_ingestion: bool = False
    max_request_bytes: int = 65536
    max_concurrent: int = 4
    request_timeout: float = 15
    max_question_chars: int = 2000
    max_top_k: int = 10
    max_model_calls: int = 12
    retrieval_modes: tuple[str, ...] = RETRIEVAL_MODES
    workflows: tuple[str, ...] = WORKFLOWS
    allowed_hosts: tuple[str, ...] = DEFAULT_HOSTS
    cors_origins: tuple[str, ...] = ()
    llm: LLMSettings | None = None
    llm_daily_limit: int = 200

    def __post_init__(self):
        if not self.host or any(character.isspace() for character in self.host):
            raise ValueError("Invalid API_HOST")
        if self.auth_mode not in {"none", "token"}:
            raise ValueError("Invalid API_AUTH_MODE")
        if self.auth_mode == "token" and (
            self.token is None or not re.fullmatch(r"[A-Za-z0-9._~+/=-]{32,256}", self.token)
        ):
            raise ValueError("Token authentication requires API_TOKEN")
        if not self.demo_mode and (self.auth_mode != "token" or self.documents_dir is None):
            raise ValueError("Private API mode requires token authentication and API_DOCUMENTS_DIR")
        if self.allow_ingestion and (self.demo_mode or self.auth_mode != "token"):
            raise ValueError("Ingestion requires the protected private API mode")
        for key, lower, upper in (
            ("port", 1, 65535), ("max_request_bytes", 1024, 2 * 1024 * 1024), ("max_concurrent", 1, 16),
            ("max_question_chars", 1, 20000), ("max_top_k", 1, 50), ("max_model_calls", 1, 100),
            ("llm_daily_limit", 1, 100_000),
        ):
            value = getattr(self, key)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"Invalid API {key}")
        if not math.isfinite(self.request_timeout) or not 0.01 <= self.request_timeout <= 60:
            raise ValueError("Invalid API_REQUEST_TIMEOUT")
        if not self.retrieval_modes or not set(self.retrieval_modes) <= set(RETRIEVAL_MODES):
            raise ValueError("Invalid API_RETRIEVAL_MODES")
        if not self.workflows or not set(self.workflows) <= set(WORKFLOWS):
            raise ValueError("Invalid API_WORKFLOWS")
        if not self.allowed_hosts or any(
            not re.fullmatch(r"(?:[a-zA-Z0-9.-]+|\[::1\])", host) for host in self.allowed_hosts
        ):
            raise ValueError("Invalid API_ALLOWED_HOSTS")
        if any(not _valid_origin(origin) for origin in self.cors_origins):
            raise ValueError("Invalid API_CORS_ORIGINS")
        if self.embedding_backend not in {"hashing", "sentence_transformers"}:
            raise ValueError("Invalid API_EMBEDDING_BACKEND")

    @classmethod
    def from_env(cls) -> APISettings:
        llm = LLMSettings.from_env() if _bool("API_LLM_ENABLED", False) else None
        if llm is None and _bool("API_LLM_ENABLED", False):
            raise ValueError("API_LLM_ENABLED requires OPENROUTER_API_KEY")
        return cls(
            llm=llm, llm_daily_limit=int(os.getenv("API_LLM_DAILY_LIMIT", "200")),
            host=os.getenv("API_HOST", "127.0.0.1"),
            port=int(os.getenv("API_PORT", "8000")),
            demo_mode=_bool("API_DEMO_MODE", True),
            auth_mode=os.getenv("API_AUTH_MODE", "none"),
            token=os.getenv("API_TOKEN"),
            data_dir=_path("API_DATA_DIR") or PROJECT_ROOT / "data" / "api",
            documents_dir=_path("API_DOCUMENTS_DIR"),
            model_cache=_path("API_MODEL_CACHE_DIR") or PROJECT_ROOT / "data" / "models",
            embedding_backend=os.getenv("API_EMBEDDING_BACKEND", "hashing").replace("-", "_"),
            reranker_enabled=_bool("API_RERANKER_ENABLED", False),
            local_telemetry=_bool("API_LOCAL_TELEMETRY", False),
            allow_ingestion=_bool("API_ALLOW_INGESTION", False),
            max_request_bytes=int(os.getenv("API_MAX_REQUEST_BYTES", "65536")),
            max_concurrent=int(os.getenv("API_MAX_CONCURRENT_REQUESTS", "4")),
            request_timeout=float(os.getenv("API_REQUEST_TIMEOUT", "60" if llm else "15")),
            max_question_chars=int(os.getenv("API_MAX_QUESTION_CHARS", "2000")),
            max_top_k=int(os.getenv("API_MAX_TOP_K", "10")),
            max_model_calls=int(os.getenv("API_MAX_MODEL_CALLS", "12")),
            retrieval_modes=_list("API_RETRIEVAL_MODES", RETRIEVAL_MODES),
            workflows=_list("API_WORKFLOWS", WORKFLOWS),
            allowed_hosts=_list("API_ALLOWED_HOSTS", DEFAULT_HOSTS),
            cors_origins=_list("API_CORS_ORIGINS", ()),
        )

    def rag_settings(self, corpus_id: str) -> Settings:
        return Settings(
            llm_provider="stub", embedding_backend=self.embedding_backend, retrieval_mode="hybrid",
            documents_dir=self.documents_dir if not self.demo_mode and self.documents_dir else self.data_dir / "unused",
            data_dir=self.data_dir, index_path=self.data_dir / "unused.faiss",
            corpus_id=corpus_id, top_k=min(5, self.max_top_k), max_top_k=self.max_top_k,
            request_deadline_seconds=self.request_timeout, max_query_chars=self.max_question_chars,
            max_model_calls=self.max_model_calls, model_cache_dir=self.model_cache,
            reranker_enabled=self.reranker_enabled,
            telemetry_enabled=self.local_telemetry, telemetry_backend="local",
        )
