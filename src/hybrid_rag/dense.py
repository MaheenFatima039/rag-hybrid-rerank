"""Dense retrieval: Sentence-Transformers embeddings + cosine similarity search."""
from __future__ import annotations

import numpy as np

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False), dtype="float32")


class DenseIndex:
    """Exact cosine search over normalised vectors (fast enough for tens of thousands of chunks)."""

    def __init__(self, vectors: np.ndarray):
        self.vectors = np.asarray(vectors, dtype="float32")

    def search(self, query_vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        sims = self.vectors @ np.asarray(query_vector, dtype="float32")
        top = np.argsort(-sims)[:k]
        return [(int(i), float(sims[i])) for i in top]
