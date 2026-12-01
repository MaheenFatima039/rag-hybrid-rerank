"""Run a set of example questions in one go (models are loaded only once),
showing how BM25, dense search, fusion and the reranker ranked each source.

Usage:
    python demo.py                 # default example questions
    python demo.py --llm none      # retrieval only (fastest)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from hybrid_rag.dense import Embedder  # noqa: E402
from hybrid_rag.generator import Generator  # noqa: E402
from hybrid_rag.pipeline import HybridRAG, load_index  # noqa: E402
from hybrid_rag.reranker import CrossEncoderReranker  # noqa: E402

QUESTIONS = [
    "What does error E-104 mean?",
    "My drone shows E-306, what should I do?",
    "Can I take the batteries on a plane?",
    "Is obstacle avoidance active when flying at top speed?",
    "How many replacements does AeroCare Refresh include?",
]


def rank(stage):
    return f"#{stage['rank']:<2}" if stage else " - "


def main() -> None:
    p = argparse.ArgumentParser(description="Run example questions through the hybrid RAG pipeline")
    p.add_argument("--index-dir", default="index")
    p.add_argument("--llm", choices=["hf", "groq", "openai", "none"], default="hf")
    a = p.parse_args()

    t0 = time.time()
    chunks, vectors, embed_model = load_index(a.index_dir)
    rag = HybridRAG(chunks, vectors, Embedder(embed_model), CrossEncoderReranker(), Generator(a.llm))
    print(f"Models loaded in {time.time() - t0:.0f}s\n", flush=True)

    for q in QUESTIONS:
        t = time.time()
        r = rag.ask(q)
        print(f"Q: {r.question}\nA: {r.answer}")
        print("        BM25  Dense  RRF  Rerank  Source")
        for n, h in enumerate(r.hits, start=1):
            s = h.stages
            where = f"{h.chunk.metadata['source']} > {h.chunk.metadata.get('section') or '-'}"
            print(f"   [{n}]  {rank(s.get('bm25'))}  {rank(s.get('dense'))}   {rank(s.get('rrf'))}  {rank(s.get('rerank'))}    {where}")
        print(f"   ({time.time() - t:.1f}s)\n", flush=True)


if __name__ == "__main__":
    main()
