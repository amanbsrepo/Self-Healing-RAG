"""Local atomic JSON export with bounded per-trace size and file retention."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from ..telemetry import Event, sanitize


_LOCK = Lock()
_TRACE_FILE = re.compile(r"trace-[0-9a-f]{32}\.json\Z")


class LocalExporter:
    def __init__(self, directory: Path, retention: int):
        self.directory = directory
        self.retention = retention

    def export(self, events: tuple[Event, ...]) -> None:
        if not events:
            return
        name = f"trace-{events[0].trace_id}.json"
        if not _TRACE_FILE.fullmatch(name):
            raise ValueError("Invalid trace ID")
        payload = {
            "schema_version": 1,
            "events": [dict(vars(event), fields=sanitize(event.fields)) for event in events],
        }
        with _LOCK:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self.directory.is_symlink():
                raise OSError("Invalid telemetry directory")
            temporary = None
            try:
                with NamedTemporaryFile(dir=self.directory, prefix=".trace-", delete=False) as file:
                    temporary = Path(file.name)
                    file.write(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8"))
                os.replace(temporary, self.directory / name)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            existing = []
            for entry in self.directory.iterdir():
                if _TRACE_FILE.fullmatch(entry.name) and not entry.is_symlink():
                    try:
                        existing.append((entry.stat().st_mtime_ns, entry))
                    except FileNotFoundError:
                        continue
            for _, entry in sorted(existing, reverse=True)[self.retention:]:
                entry.unlink(missing_ok=True)
