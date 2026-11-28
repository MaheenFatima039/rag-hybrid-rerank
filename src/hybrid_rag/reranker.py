"""Second-stage reranking with a cross-encoder.

Bi-encoders (used for retrieval) embed the question and the passage separately.
A cross-encoder reads the question and the passage *together* and outputs a
relevance score. That is much more accurate, but too slow to run over the whole
corpus, so it is only applied to the ~20 fused candidates.
"""
from __future__ import annotations

DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class CrossEncoderReranker:
    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL):
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages], show_progress_bar=False)]
