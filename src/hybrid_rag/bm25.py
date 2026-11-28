"""Sparse retrieval: a from-scratch Okapi BM25 implementation.

The tokenizer keeps hyphenated identifiers such as error codes ("E-104") or model
numbers ("RC-N2") as single tokens, which is exactly where keyword search beats
embeddings.

    score(q, d) = sum over terms t in q:
        IDF(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
"""
from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
STOPWORDS = set("""a an and are as at be by can do does for from has have how i if in is it its my
of on or should so that the their then there these this to was what when where which who why will
with you your me we our""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in corpus]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avgdl = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if tf:
                    s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avgdl))
            out.append(s)
        return out

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scored = sorted(enumerate(self.scores(query)), key=lambda x: -x[1])
        return [(i, s) for i, s in scored[:k] if s > 0]
