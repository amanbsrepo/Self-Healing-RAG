"""ASGI ingress guards and a fixed, redacted error contract."""
from __future__ import annotations

import asyncio
import hmac
from time import monotonic
from urllib.parse import urlsplit
from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

from .config import APISettings
from .schemas import ErrorResponse
from .services import APIProblem, deadline_error, overloaded


QUERY = "/api/v1/query"
UPLOAD = "/api/v1/documents"
AGENT = "/api/v1/agent"


def error_response(problem: APIProblem, request_id: str) -> JSONResponse:
    headers = {}
    if problem.status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if problem.status == 429:
        headers["Retry-After"] = "1"
    return JSONResponse(
        ErrorResponse(code=problem.code, message=problem.message, request_id=request_id).model_dump(),
        status_code=problem.status, headers=headers,
    )


def _matches_token(headers: Headers, expected: str | None) -> bool:
    values = headers.getlist("authorization")
    if len(values) != 1 or expected is None:
        return False
    scheme, _, raw = values[0].partition(" ")
    return (scheme.casefold() == "bearer" and 32 <= len(raw) <= 256 and raw.isascii()
            and hmac.compare_digest(raw, expected))


class SafeIngress:
    def __init__(self, app, config: APISettings):
        self.app = app
        self.config = config
        self.readers = 0
        self.hosts = {host.casefold().strip("[]") for host in config.allowed_hosts}

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        state = scope.setdefault("state", {})
        state["request_id"] = uuid4().hex
        state["started"] = monotonic()
        state["deadline"] = state["started"] + self.config.request_timeout
        headers = Headers(scope=scope)
        responded = False

        async def correlated(message):
            nonlocal responded
            if message["type"] == "http.response.start":
                responded = True
                outgoing = MutableHeaders(scope=message)
                outgoing["X-Request-ID"] = state["request_id"]
                outgoing["Cache-Control"] = "no-store"
                outgoing["X-Content-Type-Options"] = "nosniff"
            await send(message)

        try:
            if not self._valid_host(headers.get("host", "")):
                raise APIProblem(400, "invalid_host", "The Host header is not allowed.")
            protected_path = scope["path"] in {QUERY, UPLOAD, AGENT}
            if protected_path and scope["method"] == "POST":
                if scope["path"] == UPLOAD and not self.config.allow_ingestion:
                    raise APIProblem(404, "not_found", "This operation is unavailable.")
                if self.config.auth_mode == "token" and not _matches_token(headers, self.config.token):
                    raise APIProblem(401, "unauthorized", "Valid bearer authentication is required.")
                if scope.get("query_string"):
                    raise APIProblem(422, "invalid_parameters", "Pass query options in the JSON body.")
                receive = await self._read_body(headers, receive, state["deadline"])
                if receive is None:
                    return
            await self.app(scope, receive, correlated)
        except APIProblem as exc:
            if responded:
                raise
            await error_response(exc, state["request_id"])(scope, receive, correlated)
        except Exception:
            if responded:
                raise
            problem = APIProblem(500, "internal_error", "The service could not complete the request.")
            await error_response(problem, state["request_id"])(scope, receive, correlated)

    def _valid_host(self, host: str) -> bool:
        if not host or any(character.isspace() for character in host):
            return False
        try:
            value = urlsplit(f"//{host}")
            value.port
        except ValueError:
            return False
        return bool(value.hostname in self.hosts and value.username is None and value.password is None
                    and not (value.path or value.query or value.fragment))

    async def _read_body(self, headers: Headers, receive, deadline: float):
        lengths = headers.getlist("content-length")
        if len(lengths) > 1 or lengths and (not lengths[0].isdecimal() or len(lengths[0]) > 12):
            raise APIProblem(400, "invalid_body", "The request length is invalid.")
        too_large = APIProblem(413, "request_too_large", "The request body exceeds the server limit.")
        if lengths and int(lengths[0]) > self.config.max_request_bytes:
            raise too_large
        mime = headers.get("content-type", "").partition(";")[0].strip().lower()
        if mime != "application/json" or headers.get("content-encoding", "identity").lower() != "identity":
            raise APIProblem(415, "unsupported_media_type", "Submit uncompressed application/json.")
        if self.readers >= self.config.max_concurrent:
            raise overloaded()
        self.readers += 1
        body = bytearray()
        try:
            while True:
                try:
                    message = await asyncio.wait_for(receive(), max(0, deadline - monotonic()))
                except TimeoutError:
                    raise deadline_error() from None
                if message["type"] == "http.disconnect":
                    return None
                chunk = message.get("body", b"")
                if len(body) + len(chunk) > self.config.max_request_bytes:
                    raise too_large
                body.extend(chunk)
                if not message.get("more_body", False):
                    break
        finally:
            self.readers -= 1
        if lengths and len(body) != int(lengths[0]):
            raise APIProblem(400, "invalid_body", "The declared request length does not match the body.")
        request_body = bytes(body)
        body_read = False

        async def replay():
            nonlocal body_read
            if body_read:
                return await receive()
            body_read = True
            return {"type": "http.request", "body": request_body, "more_body": False}

        return replay
