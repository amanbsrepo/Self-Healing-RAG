"""Pinned, allowlisted model artifacts. Runtime lookup is filesystem-only."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANKER_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
MODEL_CACHE = Path(__file__).resolve().parents[1] / "data" / "models"

_COMMON = (
    "config.json", "model.safetensors", "tokenizer.json",
    "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
)


class ModelCacheError(RuntimeError):
    pass


@dataclass(frozen=True)
class ModelArtifact:
    model_id: str
    revision: str
    files: tuple[str, ...]
    weights_sha256: str
    max_length: int
    dimension: int | None = None

    def path(self, cache: Path) -> Path:
        return cache / self.model_id.replace("/", "--") / self.revision


ARTIFACTS = {
    "embedding": ModelArtifact(
        EMBEDDING_MODEL, EMBEDDING_REVISION,
        (*_COMMON, "modules.json", "1_Pooling/config.json", "sentence_bert_config.json",
         "config_sentence_transformers.json"),
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db", 256, 384,
    ),
    "reranker": ModelArtifact(
        RERANKER_MODEL, RERANKER_REVISION, _COMMON,
        "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae", 512,
    ),
}


def approved_artifact(role: str, model: str, revision: str) -> ModelArtifact:
    artifact = ARTIFACTS[role]
    if (model, revision) != (artifact.model_id, artifact.revision):
        raise ValueError(f"Unapproved {role} model or revision")
    return artifact


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hashes(path: Path, artifact: ModelArtifact) -> dict[str, str]:
    result = {}
    for filename in artifact.files:
        file = path / filename
        if file.is_symlink() or not file.is_file():
            raise ModelCacheError("The model cache is incomplete or contains a symbolic link.")
        result[filename] = _sha256(file)
    if result["model.safetensors"] != artifact.weights_sha256:
        raise ModelCacheError("The model weights do not match the approved SHA-256.")
    return result


def cached_path(artifact: ModelArtifact, cache: Path, *, verify: bool = True) -> Path:
    path = artifact.path(cache)
    manifest = path / "artifact.json"
    if not manifest.is_file() or manifest.is_symlink() or path.is_symlink():
        raise ModelCacheError("Model is missing. Run python -m self_healing_rag.model_artifacts prefetch.")
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if record["model_id"] != artifact.model_id or record["revision"] != artifact.revision:
            raise ModelCacheError("The cached model identity does not match the approved artifact.")
        if verify and record["files"] != _hashes(path, artifact):
            raise ModelCacheError("The cached model configuration failed its integrity check.")
    except (OSError, KeyError, TypeError, ValueError):
        raise ModelCacheError("The model cache manifest is invalid.") from None
    return path


def prefetch(role: str, cache: Path) -> Path:
    artifact = ARTIFACTS[role]
    destination = artifact.path(cache)
    if destination.exists():
        return cached_path(artifact, cache)
    from huggingface_hub import hf_hub_download

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prefetch-", dir=destination.parent) as directory:
        stage = Path(directory)
        for filename in artifact.files:
            hf_hub_download(
                repo_id=artifact.model_id, revision=artifact.revision, filename=filename,
                local_dir=stage, token=False, endpoint="https://huggingface.co",
            )
        record = {"model_id": artifact.model_id, "revision": artifact.revision,
                  "files": _hashes(stage, artifact)}
        (stage / "artifact.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        # The verified artifact directory becomes visible only after every file is ready.
        stage.rename(destination)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prefetch", "verify"))
    parser.add_argument("--model", choices=("all", *ARTIFACTS), default="all")
    parser.add_argument("--cache-dir", type=Path, default=MODEL_CACHE)
    args = parser.parse_args(argv)
    for role in ARTIFACTS if args.model == "all" else (args.model,):
        artifact = ARTIFACTS[role]
        path = (
            prefetch(role, args.cache_dir) if args.action == "prefetch"
            else cached_path(artifact, args.cache_dir)
        )
        size = sum((path / name).stat().st_size for name in artifact.files)
        print(f"{role} {artifact.model_id}@{artifact.revision} · {size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
