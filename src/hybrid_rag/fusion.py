"""Reciprocal Rank Fusion (Cormack et al., 2009).

Combines several ranked lists without having to calibrate their very different
score scales (BM25 scores are unbounded, cosine similarities are in [-1, 1]):

    RRF(d) = sum over rankers r: 1 / (k + rank_r(d)),   with rank starting at 1 and k = 60
"""
from __future__ import annotations


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60, weights: list[float] | None = None) -> list[tuple[int, float]]:
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])
