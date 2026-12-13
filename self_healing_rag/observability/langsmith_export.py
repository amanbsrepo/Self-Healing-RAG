"""Optional asynchronous LangSmith adapter for completed, sanitized request traces."""
from __future__ import annotations

import atexit
import re
from datetime import datetime
from functools import lru_cache
from queue import Full, Queue
from threading import Event as ThreadEvent, Thread
from uuid import UUID

from ..logger import get_logger
from ..telemetry import Event, sanitize


logger = get_logger(__name__)
_ENDPOINT = "https://api.smith.langchain.com"
_PROJECT = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.-]{0,79}\Z")


class LangSmithExporter:
    def __init__(self, client, project: str):
        self.client = client
        self.project = project

    def export(self, events: tuple[Event, ...]) -> None:
        finishes = {event.span_id: event for event in events if event.phase == "finish"}
        order = {}
        for event in events:
            if event.phase != "start":
                continue
            start = datetime.fromisoformat(event.timestamp)
            end = finishes.get(event.span_id)
            parent = order.get(event.parent_span_id)
            suffix = f"{start.strftime('%Y%m%dT%H%M%S%fZ')}{UUID(event.span_id)}"
            dotted = f"{parent}.{suffix}" if parent else suffix
            order[event.span_id] = dotted
            details = sanitize(event.fields | (end.fields if end else {"outcome": "error", "error_category": "deadline"}))
            self.client.create_run(
                id=UUID(event.span_id), trace_id=UUID(event.trace_id),
                parent_run_id=UUID(event.parent_span_id) if event.parent_span_id else None,
                dotted_order=dotted, name=event.stage, run_type="chain", project_name=self.project,
                start_time=start, end_time=datetime.fromisoformat(end.timestamp if end else events[-1].timestamp),
                error=details.get("error_category"), inputs={}, outputs={},
                extra={"metadata": {"run_id": event.run_id, **details}},
            )


class _QueuedExporter:
    def __init__(self, exporter: LangSmithExporter):
        self.exporter = exporter
        self.queue: Queue = Queue(maxsize=32)
        self._closed = ThreadEvent()
        self.thread = Thread(target=self._work, name="rag-telemetry", daemon=True)
        self.thread.start()
        atexit.register(self.close)

    def _work(self) -> None:
        from queue import Empty

        while not self._closed.is_set() or not self.queue.empty():
            try:
                payload = self.queue.get(timeout=0.2)
            except Empty:
                continue
            try:
                self.exporter.export(payload)
            except Exception:
                logger.warning("A telemetry exporter failed")
            finally:
                self.queue.task_done()

    def close(self) -> None:
        self._closed.set()
        self.thread.join(timeout=3)

    def export(self, events: tuple[Event, ...]) -> None:
        if self._closed.is_set():
            return
        try:
            self.queue.put_nowait(events)
        except Full:
            logger.warning("Telemetry queue is full")


@lru_cache(maxsize=4)
def _configured(project: str, api_key: str) -> _QueuedExporter:
    from langsmith import Client
    from requests import Session
    from urllib3.util import Retry

    class HostedSession(Session):
        def send(self, request, **kwargs):
            if not request.url.startswith(_ENDPOINT + "/"):
                raise ValueError("Unexpected telemetry destination")
            return super().send(request, **kwargs)

    session = HostedSession()
    session.trust_env = False
    client = Client(
        api_urls={_ENDPOINT: api_key}, session=session, tracing_mode="langsmith",
        auto_batch_tracing=False, tracing_sampling_rate=1.0, timeout_ms=1500,
        retry_config=Retry(total=0), omit_traced_runtime_info=True,
        hide_inputs=True, hide_outputs=True, disable_prompt_cache=True,
    )
    return _QueuedExporter(LangSmithExporter(client, project))


def configured_exporter(project: str, api_key: str | None) -> _QueuedExporter | None:
    if not api_key or not _PROJECT.fullmatch(project):
        logger.warning("LangSmith telemetry requires an API key and valid project name")
        return None
    try:
        return _configured(project, api_key)
    except Exception:
        logger.warning("LangSmith telemetry could not be initialized")
        return None
