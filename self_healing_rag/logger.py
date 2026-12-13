from __future__ import annotations

import logging
import os
import sys


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def configure_logging() -> None:
    """Configure diagnostics independently of the CLI's response stream."""
    root = logging.getLogger("self_healing_rag")
    if root.handlers:
        return
    level_name = os.getenv("LOG_LEVEL", "INFO").strip().upper()
    root.setLevel(getattr(logging, level_name, logging.INFO))
    root.propagate = False
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    root.addHandler(handler)
