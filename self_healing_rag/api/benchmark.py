"""Loopback-only Uvicorn load benchmark for the offline FastAPI service."""
from __future__ import annotations

import argparse
import json
import platform
import secrets
import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, perf_counter, sleep
from uuid import uuid4

import httpx
import uvicorn

from ..agentic_benchmark import latency
from ..experiments import write_report
from ..local_models import model_worker_peak_rss
from .config import APISettings
from .main import create_app


SCENARIOS = ("direct", "agentic", "neural-agentic")
QUESTIONS = (
    "When does the Marlin depot close?",
    "When does the Marlin depot close and what handle does the Onyx valve use?",
)


def host_peak_rss() -> int | None:
    if sys.platform not in {"darwin", "linux"}:
        return None
    from resource import RUSAGE_SELF, getrusage

    peak = getrusage(RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def only_loopback(event: str, args: tuple) -> None:
    if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.sendto", "socket.bind"}:
        address = args[0] if event == "socket.getaddrinfo" else args[1]
        host = address[0] if isinstance(address, tuple) else address
        if host not in {"127.0.0.1", None}:
            # AF_UNIX pairs used by the event loop have no outbound address.
            raise RuntimeError("Network outside loopback is disabled in the load benchmark")


@contextmanager
def serve_locally(config: APISettings):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        host, port = listener.getsockname()
        options = uvicorn.Config(create_app(config), host=host, port=port, access_log=False, lifespan="on",
                                 proxy_headers=False, ws="none", http="h11", log_level="warning")
        server = uvicorn.Server(options)
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            yield f"http://{host}:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=70)
            if thread.is_alive():
                raise RuntimeError("Benchmark server did not shut down")


def wait_for_ready(client: httpx.Client) -> float:
    began = monotonic()
    while monotonic() - began < 25:
        try:
            response = client.get("/ready")
            if response.status_code == 200:
                return (monotonic() - began) * 1000
            if response.status_code == 503:
                raise RuntimeError("The synthetic corpus did not initialize")
        except httpx.ConnectError:
            sleep(0.02)
    raise RuntimeError("Loopback server did not start")


def measure_level(client: httpx.Client, workflow: str, concurrency: int, count: int) -> dict:
    def request(index: int) -> dict:
        started = perf_counter()
        try:
            response = client.post("/api/v1/query", json={
                "question": QUESTIONS[index % len(QUESTIONS)], "workflow": workflow, "retrieval_mode": "hybrid",
            })
            body = response.json()
            return {
                "status": response.status_code, "elapsed": (perf_counter() - started) * 1000,
                "grounded": body.get("grounded", False), "kind": body.get("status"),
                "wait": body.get("performance", {}).get("queue_wait_ms"),
            }
        except (httpx.HTTPError, json.JSONDecodeError):
            return {"status": 0, "elapsed": (perf_counter() - started) * 1000, "wait": None,
                    "grounded": False, "kind": None}

    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as callers:
        answers = list(callers.map(request, range(count)))
    wall = perf_counter() - started
    admitted = [row for row in answers if row["status"] == 200]
    histogram = {str(code): sum(row["status"] == code for row in answers)
                 for code in sorted({row["status"] for row in answers})}
    return {
        "clients": concurrency, "requests": count, "seconds": round(wall, 6),
        "requests_per_second": round(count / wall, 3),
        "successful_requests_per_second": round(len(admitted) / wall, 3),
        "status_counts": histogram, "success_rate": round(len(admitted) / count, 4),
        "grounded": sum(row["grounded"] for row in admitted),
        "abstained": sum(row["kind"] == "abstained" for row in admitted),
        "deadline_failures": histogram.get("504", 0), "admission_rejections": histogram.get("429", 0),
        "response_ms": latency([row["elapsed"] for row in answers]),
        "successful_response_ms": latency([row["elapsed"] for row in admitted]),
        "api_worker_wait_ms": latency([row["wait"] for row in answers]),
    }


def run_benchmark(scenario: str, requests: int, max_concurrent: int, timeout: float) -> dict:
    workflow = "direct" if scenario == "direct" else "agentic"
    embedding = "sentence_transformers" if scenario == "neural-agentic" else "hashing"
    with TemporaryDirectory(prefix="rag-http-load-") as temporary:
        root = Path(temporary)
        documents = root / "documents"
        documents.mkdir()
        for filename, text in {
            "marlin.md": "The Marlin depot closes at dusk.",
            "onyx.md": "The Onyx valve uses a ceramic handle.",
            "jade.md": "The Jade workshop opens at noon.",
        }.items():
            (documents / filename).write_text(text, encoding="utf-8")
        token = secrets.token_hex(24)
        settings = APISettings(
            demo_mode=False, auth_mode="token", token=token, data_dir=root / "runtime", documents_dir=documents,
            embedding_backend=embedding, max_concurrent=max_concurrent, request_timeout=timeout,
        )
        with serve_locally(settings) as url, httpx.Client(
            base_url=url, trust_env=False, timeout=30, headers={"Authorization": f"Bearer {token}"},
        ) as client:
            ready_ms = wait_for_ready(client)
            # Warm both question shapes and verify the expected offline behavior.
            for question in QUESTIONS:
                response = client.post("/api/v1/query", json={"question": question, "workflow": workflow})
                response.raise_for_status()
                if not response.json()["grounded"]:
                    raise RuntimeError("Synthetic benchmark warm-up failed grounding")
            levels = [measure_level(client, workflow, concurrency, requests) for concurrency in (1, 2, 4, 8)]
            memory = {"host_peak_rss_bytes": host_peak_rss(), "model_worker_peak_rss_bytes": model_worker_peak_rss()}
    return {
        "schema_version": 1, "scenario": scenario, "generation": "stub", "embedding": embedding,
        "retrieval": "hybrid", "workflow": workflow, "admission_limit": max_concurrent,
        "request_timeout_seconds": timeout, "startup_readiness_ms": round(ready_ms, 3),
        "machine": platform.machine(), "python": platform.python_version(), "system": platform.system(),
        "workload": "two synthetic questions, warmed, fixed requests per level, real loopback HTTP",
        "memory": memory, "levels": levels,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, required=True)
    parser.add_argument("--requests", type=int, default=48)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 8 <= args.requests <= 160:
        parser.error("requests must be between 8 and 160 per concurrency level")
    sys.addaudithook(only_loopback)
    result = run_benchmark(args.scenario, args.requests, args.max_concurrent, args.timeout)
    print(write_report(args.output_dir, f"load-{args.scenario}-{uuid4().hex}.json", result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
