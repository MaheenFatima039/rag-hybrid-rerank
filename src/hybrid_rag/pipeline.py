"""Hybrid retrieval pipeline.

    question ──► BM25 (top 20) ──┐
             └─► Dense (top 20) ─┴─► Reciprocal Rank Fusion ─► top 20 candidates
                                     ─► cross-encoder rerank ─► top k ─► LLM with citations

Retrieval modes (useful for comparing approaches in evaluate.py):
    bm25, dense, hybrid (RRF only), hybrid_rerank (default)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .bm25 import BM25
from .chunker import Chunk, chunk_documents
from .dense import DenseIndex
from .fusion import reciprocal_rank_fusion
from .loader import load_documents

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    stages: dict = field(default_factory=dict)  # rank/score from each stage, for transparency


@dataclass
class Answer:
    question: str
    answer: str
    hits: list[Hit]
    mode: str


def ingest(data_dir, index_dir, embedder, max_chars: int = 600, overlap_lines: int = 1) -> list[Chunk]:
    docs = load_documents(data_dir)
    chunks = chunk_documents(docs, max_chars, overlap_lines)
    vectors = embedder.embed([c.text for c in chunks])
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    np.save(index_dir / "vectors.npy", vectors)
    (index_dir / "chunks.json").write_text(json.dumps({
        "embed_model": getattr(embedder, "model_name", "unknown"),
        "chunks": [{"id": c.id, "text": c.text, "metadata": c.metadata} for c in chunks]}, indent=2), encoding="utf-8")
    print(f"Loaded {len(docs)} documents -> {len(chunks)} section-aware chunks -> {vectors.shape[1]}-dim vectors + BM25 index")
    return chunks


def load_index(index_dir) -> tuple[list[Chunk], np.ndarray, str]:
    index_dir = Path(index_dir)
    if not (index_dir / "chunks.json").exists():
        raise FileNotFoundError(f"No index in {index_dir}. Run `python ingest.py` first.")
    meta = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
    return [Chunk(**c) for c in meta["chunks"]], np.load(index_dir / "vectors.npy"), meta["embed_model"]


class HybridRAG:
    def __init__(self, chunks, vectors, embedder, reranker=None, generator=None,
                 candidates: int = 20, top_k: int = 4, rrf_k: int = 60):
        self.chunks = chunks
        self.bm25 = BM25([c.text for c in chunks])  # rebuilt at load time: fast and keeps the index format simple
        self.dense = DenseIndex(vectors)
        self.embedder, self.reranker, self.generator = embedder, reranker, generator
        self.candidates, self.top_k, self.rrf_k = candidates, top_k, rrf_k

    def retrieve(self, question: str, mode: str = "hybrid_rerank", top_k: int | None = None) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        top_k = top_k or self.top_k
        sparse = self.bm25.search(question, self.candidates) if mode != "dense" else []
        dense = self.dense.search(self.embedder.embed([question])[0], self.candidates) if mode != "bm25" else []

        stages: dict[int, dict] = {}
        for name, results in (("bm25", sparse), ("dense", dense)):
            for rank, (i, s) in enumerate(results, start=1):
                stages.setdefault(i, {})[name] = {"rank": rank, "score": round(s, 4)}

        if mode == "bm25":
            ranked = sparse
        elif mode == "dense":
            ranked = dense
        else:
            ranked = reciprocal_rank_fusion([[i for i, _ in sparse], [i for i, _ in dense]], k=self.rrf_k)[: self.candidates]
            for rank, (i, s) in enumerate(ranked, start=1):
                stages[i]["rrf"] = {"rank": rank, "score": round(s, 5)}
            if mode == "hybrid_rerank":
                if self.reranker is None:
                    raise ValueError("hybrid_rerank mode needs a reranker")
                ce = self.reranker.score(question, [self.chunks[i].text for i, _ in ranked])
                ranked = sorted(zip([i for i, _ in ranked], ce), key=lambda x: -x[1])
                for rank, (i, s) in enumerate(ranked, start=1):
                    stages[i]["rerank"] = {"rank": rank, "score": round(s, 4)}
        return [Hit(self.chunks[i], float(s), stages.get(i, {})) for i, s in ranked[:top_k]]

    def ask(self, question: str, mode: str = "hybrid_rerank") -> Answer:
        hits = self.retrieve(question, mode)
        answer = self.generator.generate(question, [h.chunk for h in hits]) if self.generator else ""
        return Answer(question, answer, hits, mode)
