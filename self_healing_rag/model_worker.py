"""Offline model worker kept separate from the FAISS OpenMP runtime."""
from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Any

from .model_artifacts import ModelArtifact, ModelCacheError, approved_artifact, cached_path


@dataclass(frozen=True)
class LoadedModel:
    model: Any
    tokenizer: Any


@lru_cache(maxsize=4)
def _load(role: str, artifact: ModelArtifact, cache: Path, device: str) -> LoadedModel:
    path = cached_path(artifact, cache)
    try:
        import torch
    except ModuleNotFoundError:
        raise ModelCacheError("Install the project's optional ML dependencies for cached inference.") from None
    if device == "mps" and not torch.backends.mps.is_available():
        raise ModelCacheError("MPS is unavailable in this environment. Select MODEL_DEVICE=cpu.")
    try:
        if role == "embedding":
            from sentence_transformers import SentenceTransformer

            modules = json.loads((path / "modules.json").read_bytes())
            approved = {
                "sentence_transformers.models.Transformer",
                "sentence_transformers.models.Pooling",
                "sentence_transformers.models.Normalize",
            }
            if any(item["type"] not in approved for item in modules):
                raise ModelCacheError("The cached embedding model declares an unapproved module.")
            model = SentenceTransformer(
                str(path), device=device, trust_remote_code=False, local_files_only=True,
                model_kwargs={"use_safetensors": True},
            )
            model.max_seq_length = artifact.max_length
            tokenizer = None
        else:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                str(path), local_files_only=True, trust_remote_code=False,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                str(path), local_files_only=True, trust_remote_code=False, use_safetensors=True,
            ).to(device).eval()
    except ModelCacheError:
        raise
    except Exception:
        raise ModelCacheError("The verified model could not be loaded with the optional ML stack.") from None
    return LoadedModel(model, tokenizer)


def _offline(event: str, _args: tuple) -> None:
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.connect_ex"}:
        raise PermissionError("Network access is disabled in the model worker")


def _peak_rss() -> int | None:
    if not (sys.platform == "darwin" or sys.platform.startswith("linux")):
        return None
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value if sys.platform == "darwin" else value * 1024


def _execute(request: dict, timing: dict | None):
    role = request["role"]
    artifact = approved_artifact(role, request["model"], request["revision"])
    device = request["device"]
    if timing is not None:
        before = _load.cache_info().hits
        started = perf_counter()
    loaded = _load(role, artifact, Path(request["cache"]).resolve(), device)
    if timing is not None:
        cache_hit = _load.cache_info().hits > before
        timing["model_cache_hit"] = cache_hit
        if not cache_hit:
            timing["worker_load_ms"] = (perf_counter() - started) * 1000
    operation = request["operation"]
    if operation == "load":
        return None
    if timing is not None:
        started = perf_counter()
    data = _infer(request, role, artifact, device, loaded)
    if timing is not None:
        timing["worker_inference_ms"] = (perf_counter() - started) * 1000
    return data


def _infer(request, role, artifact, device, loaded):
    operation = request["operation"]
    texts, batch_size = request["texts"], request["batch_size"]
    if operation == "encode" and role == "embedding":
        return loaded.model.encode(
            texts, batch_size=batch_size, convert_to_numpy=True,
            normalize_embeddings=True, show_progress_bar=False,
        ).tolist()
    if operation != "score" or role != "reranker":
        raise ValueError("Invalid local model operation")

    import torch

    scores = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = loaded.tokenizer(
                [request["query"]] * len(batch), batch, padding=True, truncation="longest_first",
                max_length=artifact.max_length, return_tensors="pt",
            )
            logits = loaded.model(**inputs.to(device)).logits
            if tuple(logits.shape) != (len(batch), 1):
                raise ValueError("Invalid model output")
            scores.extend(logits[:, 0].cpu().tolist())
    return scores


def main() -> None:
    sys.addaudithook(_offline)
    output = sys.stdout
    for line in sys.stdin:
        try:
            with redirect_stdout(sys.stderr):
                request = json.loads(line)
                timing = {} if request.get("measure") is True else None
                data = _execute(request, timing)
            response = {"data": data, "peak_rss_bytes": _peak_rss()}
            if timing is not None:
                response["timing"] = timing
            payload = json.dumps(response, allow_nan=False)
        except ModelCacheError as exc:
            payload = json.dumps({"error": str(exc)})
        except Exception:
            payload = json.dumps({
                "kind": "inference", "error": "Local model inference failed or returned invalid values.",
            })
        output.write(payload + "\n")
        output.flush()


if __name__ == "__main__":
    main()
