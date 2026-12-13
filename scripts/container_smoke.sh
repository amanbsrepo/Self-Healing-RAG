#!/bin/sh
set -eu

image=${1:?usage: container_smoke.sh IMAGE}
cli=${DOCKER_CLI:-docker}
suffix=$(python3 -c 'import secrets; print(secrets.token_hex(4))')
first="rag-smoke-$suffix-first"
second="rag-smoke-$suffix-second"
volume="rag-smoke-$suffix"

cleanup() {
    "$cli" rm -f "$first" "$second" >/dev/null 2>&1 || true
    "$cli" volume rm "$volume" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'exit 1' INT TERM

"$cli" volume create "$volume" >/dev/null
run() {
    "$cli" run --detach --name "$1" --network none --init --read-only \
      --cap-drop ALL --security-opt no-new-privileges \
      --tmpfs /tmp:rw,noexec,nosuid,size=64m \
      --mount "type=volume,source=$volume,target=/var/lib/rag" "$image" >/dev/null
}

probe() {
    "$cli" exec -i "$1" python - <<'PY'
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
base = "http://127.0.0.1:8000"

def request(path, payload=None):
    raw = None if payload is None else json.dumps(payload).encode()
    return opener.open(urllib.request.Request(base + path, raw, {"Content-Type": "application/json"}), timeout=5)

for _ in range(100):
    try:
        with request("/ready") as response:
            assert json.load(response)["status"] == "ready"
            break
    except (urllib.error.URLError, TimeoutError):
        time.sleep(0.15)
else:
    raise SystemExit("Container did not become ready")
with request("/health") as response:
    assert json.load(response) == {"status": "ok"}
with request("/openapi.json") as response:
    assert "/api/v1/query" in json.load(response)["paths"]
with request("/docs") as response:
    assert b"/docs-assets/swagger-ui-bundle.js" in response.read()
with request("/docs-assets/swagger-ui.css") as response:
    assert response.status == 200
with request("/api/v1/query", {"question": "What does FAISS do in the project?", "workflow": "direct"}) as response:
    result = json.load(response)
    assert result["status"] == "grounded" and result["citations"]
assert os.getuid() == 10001
files = [path for path in Path("/app").rglob("*") if path.is_file()]
assert not any(
    any(part.startswith(".env") or part in {".venv", ".git", "documents", "telemetry", "models"} for part in path.parts)
    or path.suffix in {".safetensors", ".pem", ".key"} for path in files
)
pointers = list(Path("/var/lib/rag/snapshots").rglob("active.json"))
assert len(pointers) == 1
print(json.loads(pointers[0].read_text())["snapshot_id"])
PY
}

stop() {
    "$cli" stop --time 15 "$1" >/dev/null
    "$cli" logs "$1" 2>&1 | grep -q 'Application shutdown complete'
}

run "$first"
one=$(probe "$first")
stop "$first"
run "$second"
two=$(probe "$second")
stop "$second"
test "$one" = "$two"
printf '%s\n' 'Health, readiness, offline Swagger, grounded query, non-root image, graceful shutdown, and snapshot reuse passed.'
