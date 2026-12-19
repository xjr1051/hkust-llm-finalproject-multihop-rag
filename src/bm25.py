"""Minimal, dependency-free Okapi BM25.

Used to select *semantically similar* distractor paragraphs.  The formula is the
standard Okapi BM25 with the conventional constants k1 = 1.5 and b = 0.75, so
the retrieval is fully reproducible without any external ranking library.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus: list[list[str]] = []
        self.doc_len: list[int] = []
        self.avgdl: float = 0.0
        self.doc_freqs: list[Counter] = []
        self.idf: dict[str, float] = {}
        self.N = 0

    def fit(self, documents: list[str]) -> "BM25":
        self.corpus = [tokenize(d) for d in documents]
        self.doc_len = [len(d) for d in self.corpus]
        self.N = len(self.corpus)
        self.avgdl = sum(self.doc_len) / self.N if self.N else 0.0
        df: Counter = Counter()
        self.doc_freqs = []
        for doc in self.corpus:
            freqs = Counter(doc)
            self.doc_freqs.append(freqs)
            for term in freqs:
                df[term] += 1
        self.idf = {
            term: math.log((self.N - n + 0.5) / (n + 0.5) + 1.0)
            for term, n in df.items()
        }
        return self

    def scores(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        if not query_terms:
            return [0.0] * self.N
        result: list[float] = []
        for i in range(self.N):
            dl = self.doc_len[i]
            freqs = self.doc_freqs[i]
            s = 0.0
            for term in query_terms:
                idf = self.idf.get(term, 0.0)
                if idf == 0.0:
                    continue
                f = freqs.get(term, 0)
                s += idf * (f * (self.k1 + 1.0)) / (
                    f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                )
            result.append(s)
        return result

    def top_indices(self, query: str, n: int, exclude: set[int] | None = None) -> list[int]:
        exclude = exclude or set()
        scored = sorted(
            ((i, s) for i, s in enumerate(self.scores(query)) if i not in exclude),
            key=lambda t: (-t[1], t[0]),
        )
        return [i for i, _ in scored[:n]]
