"""Per-request deadlines and bounded provider transport retries."""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import Callable, TypeVar

from .config import Settings
from .telemetry import annotate, span, tracing_active


_WORKERS = ThreadPoolExecutor(max_workers=8, thread_name_prefix="rag-stage")
_SLOTS = BoundedSemaphore(8)
T = TypeVar("T")
_deadline: ContextVar[float | None] = ContextVar("rag_work_deadline", default=None)


class BudgetExceeded(RuntimeError):
    pass


@contextmanager
def deadline_lock(lock):
    deadline = _deadline.get()
    if deadline is None:
        lock.acquire()
    else:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not lock.acquire(timeout=remaining):
            raise BudgetExceeded("deadline")
    try:
        if deadline is not None and time.monotonic() >= deadline:
            raise BudgetExceeded("deadline")
        yield
    finally:
        lock.release()


class ProviderError(RuntimeError):
    def __init__(self, code: str, *, transient: bool = False, retry_after: float | None = None):
        if code not in {
            "provider_auth", "provider_timeout", "provider_rate_limit", "provider_unavailable",
            "provider_configuration", "provider_failure", "provider_invalid_response",
        }:
            code, transient = "provider_failure", False
        super().__init__(code)
        self.code = code
        self.transient = transient
        self.retry_after = retry_after


@dataclass(frozen=True)
class ProviderResponse:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    invalid: bool = False


class RequestBudget:
    def __init__(self, settings: Settings, *, deadline: float | None = None):
        self.settings = settings
        self.deadline = time.monotonic() + settings.request_deadline_seconds
        if deadline is not None:
            self.deadline = min(self.deadline, deadline)
        self.model_calls = 0
        self.tool_calls = 0
        self.retrieval_rounds = 0
        self.graph_transitions = 0
        self.planning_depth = 0
        self.usage: dict[str, int] | None = None
        self._reported_usage_counts: dict[str, int] = {}
        self._charged_tokens = 0

    def remaining(self) -> float:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise BudgetExceeded("deadline")
        return remaining

    def telemetry_fields(self) -> dict:
        fields = {
            "remaining_ms": max(0, (self.deadline - time.monotonic()) * 1000),
            "budget_ms": self.settings.request_deadline_seconds * 1000,
            "model_calls": self.model_calls, "max_model_calls": self.settings.max_model_calls,
            "max_request_tokens": self.settings.max_request_tokens, "charged_tokens": self._charged_tokens,
            **(self.usage or {}),
        }
        if self.settings.rag_workflow != "direct":
            fields.update(tool_calls=self.tool_calls, retrieval_rounds=self.retrieval_rounds,
                          graph_transitions=self.graph_transitions, planning_depth=self.planning_depth)
        for direction in ("input", "output"):
            if count := self._reported_usage_counts.get(direction):
                fields[f"responses_with_reported_{direction}"] = count
            else:
                fields.pop(f"reported_{direction}_tokens", None)
        return fields

    def _run(
        self, operation: Callable[[], T], cap: float | None = None, *, model: bool = False,
    ) -> T:
        remaining = self.remaining()
        if not _SLOTS.acquire(blocking=False):
            raise BudgetExceeded("worker_capacity")
        def run():
            self.remaining()
            token = _deadline.set(self.deadline)
            try:
                return operation()
            finally:
                _deadline.reset(token)

        try:
            future = _WORKERS.submit(copy_context().run, run) if tracing_active() else _WORKERS.submit(run)
        except BaseException:
            _SLOTS.release()
            raise
        future.add_done_callback(lambda _: _SLOTS.release())
        if model:
            self.model_calls += 1
        try:
            result = future.result(timeout=min(remaining, cap) if cap else remaining)
        except FutureTimeout:
            if future.done():
                self.remaining()
                return future.result()
            future.cancel()
            if cap is not None and cap < remaining:
                raise ProviderError("provider_timeout") from None
            raise BudgetExceeded("deadline") from None
        self.remaining()
        return result

    def retrieve(self, operation: Callable[[], T]) -> T:
        return self._run(operation)

    def reserve(self, counter: str) -> None:
        self.remaining()
        limit = {
            "tool_calls": self.settings.agent_max_tool_calls,
            "retrieval_rounds": self.settings.agent_max_retrieval_rounds,
            "graph_transitions": self.settings.agent_max_graph_transitions,
            "planning_depth": self.settings.agent_max_planning_depth,
        }[counter]
        value = getattr(self, counter)
        if value >= limit:
            raise BudgetExceeded(counter)
        setattr(self, counter, value + 1)

    def _reserve_call(self) -> None:
        self.remaining()
        if self.model_calls >= self.settings.max_model_calls:
            raise BudgetExceeded("model_calls")

    def model(self, backend, method: str, *args):
        requested = getattr(backend, "request", None)
        if requested is not None:
            return requested(method, self, *args)
        self._reserve_call()
        return self._run(lambda: getattr(backend, method)(*args), model=True)

    def provider(self, operation, estimated_input: int) -> str:
        for retry in range(self.settings.provider_retries + 1):
            output_cap = min(
                self.settings.max_output_tokens,
                self.settings.max_request_tokens - self._charged_tokens - estimated_input,
            )
            if output_cap <= 0:
                raise BudgetExceeded("tokens")
            self._reserve_call()
            if self.usage is None:
                self.usage = {
                    "reported_input_tokens": 0, "reported_output_tokens": 0,
                    "responses_with_reported_usage": 0, "estimated_input_tokens": 0,
                    "estimated_output_tokens": 0,
                }
            timeout = min(self.remaining(), self.settings.provider_timeout_seconds)
            try:
                response = self._run(lambda: operation(timeout, output_cap), timeout, model=True)
            except ProviderError as exc:
                # Failed transports may still have consumed provider resources.
                self._charge(ProviderResponse(""), estimated_input, output_cap)
                if not exc.transient or retry >= self.settings.provider_retries:
                    raise
                delay = max(0.05 * (2**retry), exc.retry_after or 0.0)
                if (exc.retry_after is not None and not math.isfinite(exc.retry_after)) or delay > 1:
                    raise
                if delay >= self.remaining():
                    raise BudgetExceeded("deadline") from None
                with span("provider_retry", retry_count=retry + 1, error_category=exc.code):
                    annotate(retry_backoff_ms=delay * 1000)
                    time.sleep(delay)
                continue
            except BudgetExceeded:
                self._charge(ProviderResponse(""), estimated_input, output_cap)
                raise
            self._charge(response, estimated_input, output_cap)
            if response.invalid:
                raise ProviderError("provider_invalid_response")
            return response.text
        raise AssertionError("Provider retry loop must terminate")

    def _charge(self, response: ProviderResponse, estimate: int, output_cap: int) -> None:
        usage = self.usage
        assert usage is not None
        usage["responses_with_reported_usage"] += int(
            response.input_tokens is not None or response.output_tokens is not None
        )
        for direction, count, approximate in (
            ("input", response.input_tokens, estimate),
            ("output", response.output_tokens, output_cap),
        ):
            if count is None:
                usage[f"estimated_{direction}_tokens"] += approximate
                self._charged_tokens += approximate
            else:
                usage[f"reported_{direction}_tokens"] += count
                self._reported_usage_counts[direction] = self._reported_usage_counts.get(direction, 0) + 1
                self._charged_tokens += count
        if self._charged_tokens > self.settings.max_request_tokens:
            raise BudgetExceeded("tokens")
