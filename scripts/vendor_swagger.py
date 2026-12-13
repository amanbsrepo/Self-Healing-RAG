"""Fetch the pinned Swagger UI browser assets without running npm install hooks."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import ssl
import tarfile
from pathlib import Path
from urllib.request import HTTPSHandler, ProxyHandler, build_opener


VERSION = "5.36.0"
REGISTRY = "https://registry.npmjs.org/swagger-ui-dist"
DESTINATION = Path(__file__).resolve().parents[1] / "self_healing_rag/api/static"
FILES = ("swagger-ui-bundle.js", "swagger-ui.css", "LICENSE", "NOTICE")


def main() -> None:
    try:
        from truststore import SSLContext
    except ImportError:
        from ssl import SSLContext

    context = SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_default_certs()
    opener = build_opener(ProxyHandler({}), HTTPSHandler(context=context))
    with opener.open(f"{REGISTRY}/{VERSION}", timeout=20) as source:
        distribution = json.load(source)["dist"]
    url = f"{REGISTRY}/-/swagger-ui-dist-{VERSION}.tgz"
    if distribution["tarball"] != url:
        raise ValueError("Unexpected Swagger UI distribution URL")
    with opener.open(url, timeout=30) as source:
        raw = source.read(12_000_000)
    digest = base64.b64encode(hashlib.sha512(raw).digest()).decode()
    if distribution["integrity"] != f"sha512-{digest}":
        raise ValueError("Swagger UI distribution checksum mismatch")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for name in FILES:
            try:
                member = archive.getmember(f"package/{name}")
            except KeyError:
                if name == "NOTICE":
                    continue
                raise
            if not member.isfile() or member.size > 5_000_000:
                raise ValueError("Invalid Swagger UI artifact")
            contents = archive.extractfile(member)
            assert contents is not None
            files[name] = contents.read()
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, contents in files.items():
        (DESTINATION / name).write_bytes(contents)
    metadata = {
        "version": VERSION, "source": url, "integrity": distribution["integrity"],
        "sha256": {name: hashlib.sha256(contents).hexdigest() for name, contents in files.items()},
    }
    (DESTINATION / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Swagger UI {VERSION} browser assets verified")


if __name__ == "__main__":
    main()
