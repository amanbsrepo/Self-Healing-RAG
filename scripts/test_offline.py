"""Run pytest with a Python socket guard for offline integration verification."""
from __future__ import annotations

import sys

import pytest


def no_network(event: str, args: tuple) -> None:
    if event in {"socket.connect", "socket.connect_ex", "socket.getaddrinfo", "socket.sendto"}:
        raise RuntimeError("Unexpected outbound socket in offline test suite")


if __name__ == "__main__":
    sys.addaudithook(no_network)
    raise SystemExit(pytest.main(sys.argv[1:]))
