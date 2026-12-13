"""Okapi BM25 with positive IDF and binary query term frequency."""
from __future__ import annotations

import math
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from heapq import nsmallest
from typing import Sequence

from ..models import Chunk, RetrievedChunk


_DASHES = str.maketrans({mark: "-" for mark in "‐‑‒–—−"})
_WORD = re.compile(r"[^\W_]+(?:[-_.][^\W_]+)*")
_SEPARATOR = re.compile(r"[-_.]")


def tokenize(text: str) -> list[str]:
    """Keep compounds and emit their components as additional tokens."""
    terms = []
    for match in _WORD.finditer(unicodedata.normalize("NFKC", text).casefold().translate(_DASHES)):
        term = match[0]
        terms.append(term)
        parts = _SEPARATOR.split(term)
        if len(parts) > 1:
            terms.extend(parts)
    return terms


class BM25Index:
    def __init__(
        self, chunks: Sequence[Chunk], *, fingerprint: str, k1: float, b: float,
    ) -> None:
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires positive k1 and b between 0 and 1")
        self.chunks = tuple(chunks)
        self.fingerprint = fingerprint
        self.k1 = k1
        if len({chunk.id for chunk in self.chunks}) != len(self.chunks):
            raise ValueError("BM25 chunk IDs must be unique")

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for position, chunk in enumerate(self.chunks):
            counts = Counter(tokenize(chunk.text))
            lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                postings[term].append((position, frequency))

        count = len(lengths)
        average = sum(lengths) / count if count else 0
        self._normalizers = tuple(
            k1 * (1 - b + b * length / average) if average else k1 for length in lengths
        )
        self._postings = {
            term: (math.log1p((count - len(rows) + 0.5) / (len(rows) + 0.5)), tuple(rows))
            for term, rows in postings.items()
        }

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        if k <= 0:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in sorted(set(tokenize(query))):
            if term not in self._postings:
                continue
            idf, rows = self._postings[term]
            for position, tf in rows:
                scores[position] += idf * tf * (self.k1 + 1) / (tf + self._normalizers[position])
        best = nsmallest(k, scores, key=lambda position: (-scores[position], self.chunks[position].id))
        return [RetrievedChunk(self.chunks[position], scores[position]) for position in best]

    def estimated_bytes(self) -> int:
        """Estimate Python storage owned by the lexical index, excluding shared chunks."""
        seen: set[int] = set()

        def size(value) -> int:
            identity = id(value)
            if identity in seen:
                return 0
            seen.add(identity)
            total = sys.getsizeof(value)
            if isinstance(value, dict):
                total += sum(size(key) + size(item) for key, item in value.items())
            elif isinstance(value, tuple):
                total += sum(size(item) for item in value)
            return total

        return size(self._postings) + size(self._normalizers)
