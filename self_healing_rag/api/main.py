"""FastAPI application factory and local Uvicorn entry point."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from typing import Annotated

from fastapi import Depends, FastAPI, Request, Response, Security
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.security import HTTPBearer
from starlette.exceptions import HTTPException
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.staticfiles import StaticFiles

from ..logger import get_logger
from .config import APISettings
from .http import AGENT, QUERY, UPLOAD, SafeIngress, error_response
from .schemas import AgentRequest, AgentResponse
from .schemas import Capabilities, DocumentRequest, DocumentResponse, ErrorResponse, Health, QueryRequest, QueryResponse, Readiness
from .services import APIProblem, Corpus, WorkPool, serialize_query


logger = get_logger(__name__)
_VARIANTS = {422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}}
_ERRORS = {code: {"model": ErrorResponse} for code in (401, 413, 415, 429)} | _VARIANTS


def _corpus(request: Request) -> Corpus:
    return request.app.state.corpus


def _work_pool(request: Request) -> WorkPool:
    return request.app.state.pool


CorpusDep = Annotated[Corpus, Depends(_corpus)]
PoolDep = Annotated[WorkPool, Depends(_work_pool)]


def create_app(settings: APISettings | None = None) -> FastAPI:
    config = settings or APISettings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.corpus = Corpus(config)
        app.state.pool = WorkPool(config.max_concurrent)
        try:
            try:
                await asyncio.to_thread(app.state.corpus.initialize)
            except Exception:
                logger.warning("API corpus initialization failed")
            yield
        finally:
            await app.state.pool.close()
            await asyncio.to_thread(app.state.corpus.close)

    app = FastAPI(title="Self-Healing RAG API", version="1.0.0", lifespan=lifespan,
                  docs_url=None, redoc_url=None, redirect_slashes=False)
    if config.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=config.cors_origins, allow_credentials=False,
                           allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"],
                           expose_headers=["X-Request-ID"])
    app.add_middleware(SafeIngress, config=config)

    @app.exception_handler(APIProblem)
    async def problem_handler(request: Request, problem: APIProblem):
        return error_response(problem, request.state.request_id)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, problem: RequestValidationError):
        return error_response(APIProblem(422, "invalid_request", "The JSON request failed validation."),
                              request.state.request_id)

    @app.exception_handler(HTTPException)
    async def http_handler(request: Request, problem: HTTPException):
        return error_response(APIProblem(problem.status_code, "http_error", "The requested operation failed."),
                              request.state.request_id)

    assets = Path(__file__).with_name("static")
    app.mount("/docs-assets", StaticFiles(directory=assets, check_dir=False), name="docs-assets")

    @app.get("/docs", include_in_schema=False)
    async def docs():
        page = get_swagger_ui_html(
            openapi_url="/openapi.json", title="Self-Healing RAG API",
            swagger_js_url="/docs-assets/swagger-ui-bundle.js", swagger_css_url="/docs-assets/swagger-ui.css",
            swagger_favicon_url="data:,", swagger_ui_parameters={"validatorUrl": None, "persistAuthorization": False},
        )
        page.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'"
        )
        return page

    @app.get("/health")
    async def health() -> Health:
        return Health()

    @app.get("/ready", responses={503: {"model": Readiness}})
    async def ready(response: Response, corpus: CorpusDep) -> Readiness:
        if corpus.ready:
            return Readiness(status="ready")
        response.status_code = 503
        return Readiness(status="not_ready")

    @app.get("/api/v1/capabilities")
    async def capabilities() -> Capabilities:
        return Capabilities(
            demo_mode=config.demo_mode, retrieval_modes=config.retrieval_modes, workflows=config.workflows,
            max_top_k=config.max_top_k, max_question_chars=config.max_question_chars,
            max_request_bytes=config.max_request_bytes, max_concurrent_requests=config.max_concurrent,
            request_timeout_seconds=config.request_timeout, protected_queries=config.auth_mode == "token",
            protected_ingestion=config.allow_ingestion,
            embedding_backend=config.embedding_backend, reranking_enabled=config.reranker_enabled,
            llm_agent_enabled=config.llm is not None,
        )

    # SafeIngress enforces bearer authentication before reading the body.
    bearer = [Security(HTTPBearer(auto_error=False))] if config.auth_mode == "token" else []
    query_errors = {**_ERRORS, 502: {"model": QueryResponse},
                    503: {"model": QueryResponse | ErrorResponse}, 504: {"model": QueryResponse | ErrorResponse}}

    @app.post(QUERY, response_model=QueryResponse, responses=query_errors, dependencies=bearer)
    async def query(command: QueryRequest, request: Request, corpus: CorpusDep, pool: PoolDep):
        mode, workflow, depth = corpus.options(command)
        result, wait = await pool.run(
            request.state.deadline, corpus.query, command.question, mode, workflow, depth, request.state.deadline,
        )
        status, output = serialize_query(
            result, workflow, request.state.request_id, (monotonic() - request.state.started) * 1000, wait,
        )
        return JSONResponse(output.model_dump(mode="json"), status_code=status)

    if config.llm is not None:
        @app.post(AGENT, response_model=AgentResponse, dependencies=bearer,
                  responses={**_ERRORS, 502: {"model": AgentResponse}})
        async def ask_agent(command: AgentRequest, request: Request, corpus: CorpusDep, pool: PoolDep):
            """Plan, search with tool calls, answer with quotes, and verify using a hosted LLM."""
            result, _ = await pool.run(
                request.state.deadline, corpus.ask_agent, command.question, request.state.deadline,
            )
            output = AgentResponse(
                **{name: getattr(result, name) for name in AgentResponse.model_fields
                   if name not in {"claims", "request_id"}},
                claims=[{"text": claim.text, "evidence": [
                    {"source": item.source, "quote": item.quote} for item in claim.evidence
                ]} for claim in result.claims],
                request_id=request.state.request_id,
            )
            status = {"error": 502, "rejected": 422}.get(result.status, 200)
            return JSONResponse(output.model_dump(mode="json"), status_code=status)

    if config.allow_ingestion:
        @app.post(UPLOAD, response_model=DocumentResponse, status_code=201,
                  responses={**_ERRORS, 200: {"model": DocumentResponse}, 409: {"model": ErrorResponse}},
                  dependencies=bearer)
        async def ingest(command: DocumentRequest, request: Request, corpus: CorpusDep, pool: PoolDep):
            output, _ = await pool.run(
                request.state.deadline, corpus.ingest, command, request.state.request_id, request.state.deadline,
            )
            return JSONResponse(output.model_dump(), status_code=201 if output.status == "accepted" else 200)

    return app


def serve() -> None:
    import uvicorn

    config = APISettings.from_env()
    uvicorn.run(
        create_app(config), host=config.host, port=config.port, workers=1, ws="none", http="h11",
        access_log=False, proxy_headers=False, server_header=False, limit_concurrency=max(32, config.max_concurrent * 4),
        timeout_keep_alive=5, h11_max_incomplete_event_size=16384, timeout_graceful_shutdown=65,
    )


if __name__ == "__main__":
    serve()
