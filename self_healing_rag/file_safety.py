"""Filesystem checks within operator-controlled roots."""
from __future__ import annotations

import os
import re
import stat
from pathlib import Path


def validate_corpus_id(corpus_id: str) -> str:
    if not re.fullmatch(r"[a-z0-9](?:[a-z0-9_-]{0,62}[a-z0-9])?", corpus_id):
        raise ValueError("Invalid corpus identifier")
    return corpus_id


def checked_directory(path: Path, *, create: bool = False, parents: bool = False) -> Path:
    if create:
        path.mkdir(mode=0o700, exist_ok=True, parents=parents)
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise OSError("Expected a directory without symbolic links")
    return path


def read_regular_file(path: Path, limit: int | None = None) -> bytes:
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise OSError("Expected a regular file without symbolic links")
    no_follow = getattr(os, "O_NOFOLLOW", 0)
    flags = os.O_RDONLY | no_follow | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as file:
        opened = os.fstat(file.fileno())
        if not stat.S_ISREG(opened.st_mode) or (not no_follow and not os.path.samestat(before, opened)):
            raise OSError("File changed while opening")
        if limit is None:
            return file.read()
        if opened.st_size > limit:
            raise OverflowError("File exceeds the configured byte limit")
        data = file.read(limit + 1)
    if len(data) > limit:
        raise OverflowError("File exceeds the configured byte limit")
    return data
