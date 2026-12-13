"""Share one offline model process without mixing native OpenMP runtimes."""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from time import perf_counter

from .model_artifacts import ModelArtifact, ModelCacheError, cached_path
from .request_budget import BudgetExceeded, deadline_lock
from .telemetry import annotate, span, tracing_active


class ModelInferenceError(RuntimeError):
    pass


class _Worker:
    def __init__(self) -> None:
        self._lock = Lock()
        self._process: subprocess.Popen | None = None
        self._responses: Queue | None = None
        self.peak_rss_bytes: int | None = None

    @staticmethod
    def _read(stream, responses: Queue) -> None:
        try:
            for line in stream:
                responses.put(line)
        except (OSError, ValueError):
            pass
        finally:
            responses.put(None)

    def _start(self) -> None:
        env = {
            "OMP_NUM_THREADS": os.getenv("OMP_NUM_THREADS", "1"),
            "MKL_NUM_THREADS": "1",
            "PYTHONNOUSERSITE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        }
        if "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-B", "-m", "self_healing_rag.model_worker"],
                cwd=Path(__file__).resolve().parents[1], env=env,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8",
            )
        except OSError:
            raise ModelCacheError("The local model worker could not start.") from None
        self._responses = Queue()
        Thread(target=self._read, args=(self._process.stdout, self._responses), daemon=True).start()

    def _close(self) -> None:
        process = self._process
        self._process = None
        self._responses = None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.stdin is not None:
            process.stdin.close()
        if process.stdout is not None:
            process.stdout.close()

    def close(self) -> None:
        self._close()

    def call(self, request: dict):
        if not tracing_active():
            return self._exchange(request)
        with span("model_worker", model_role=request["role"], operation=request["operation"]):
            try:
                return self._exchange(dict(request, measure=True), started=perf_counter())
            except ModelInferenceError:
                annotate(outcome="error", error_category="local_inference_error")
                raise
            except ModelCacheError:
                annotate(outcome="error", error_category="local_model_unavailable")
                raise
            except BudgetExceeded:
                annotate(outcome="error", error_category="deadline")
                raise

    def _exchange(self, request: dict, *, started: float | None = None):
        with deadline_lock(self._lock):
            launch = self._process is None or self._process.poll() is not None
            if started is not None:
                annotate(queue_wait_ms=(perf_counter() - started) * 1000, worker_started=launch)
            if launch:
                self._close()
                self._start()
            process, responses = self._process, self._responses
            assert process is not None and process.stdin is not None and responses is not None
            try:
                process.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
                process.stdin.flush()
                line = responses.get(timeout=120)
                if line is None:
                    raise ValueError("Model worker ended")
                reply = json.loads(line)
            except (OSError, Empty, ValueError):
                self._close()
                raise ModelCacheError("The local model worker stopped or timed out.") from None

            if "error" in reply:
                if reply.get("kind") == "inference":
                    raise ModelInferenceError(reply["error"])
                raise ModelCacheError(reply["error"])
            timing = reply.get("timing")
            if isinstance(timing, dict):
                annotate(**timing)
            peak = reply.get("peak_rss_bytes")
            if peak is not None:
                self.peak_rss_bytes = max(self.peak_rss_bytes or 0, peak)
            return reply["data"]


_WORKER = _Worker()
atexit.register(_WORKER.close)
_LOAD_LOCK = Lock()


@dataclass(frozen=True)
class LoadedModel:
    role: str
    artifact: ModelArtifact
    cache: Path
    device: str
    load_ms: float

    def request(self, operation: str, **payload):
        return _WORKER.call({
            "operation": operation, "role": self.role, "model": self.artifact.model_id,
            "revision": self.artifact.revision, "cache": str(self.cache), "device": self.device,
            **payload,
        })

    def encode(self, texts: list[str], *, batch_size: int):
        return self.request("encode", texts=texts, batch_size=batch_size)

    def score(self, query: str, texts: list[str], *, batch_size: int):
        return self.request("score", query=query, texts=texts, batch_size=batch_size)


@lru_cache(maxsize=4)
def _load(role: str, artifact: ModelArtifact, cache: Path, device: str) -> LoadedModel:
    started = perf_counter()
    cached_path(artifact, cache, verify=False)
    descriptor = LoadedModel(role, artifact, cache, device, 0)
    descriptor.request("load")
    return LoadedModel(role, artifact, cache, device, (perf_counter() - started) * 1000)


def load_model(role: str, artifact: ModelArtifact, cache: Path, device: str) -> LoadedModel:
    with deadline_lock(_LOAD_LOCK):
        return _load(role, artifact, cache.resolve(), device)


def model_worker_peak_rss() -> int | None:
    return _WORKER.peak_rss_bytes


def close_model_worker() -> None:
    """Close the process-local worker after an owning service stops admitting work."""
    _WORKER.close()
    _load.cache_clear()
