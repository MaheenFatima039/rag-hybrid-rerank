"""Ask questions with hybrid retrieval + reranking.

Usage:
    python query.py "What does error E-104 mean?"
    python query.py "..." --mode dense          # compare with plain vector search
    python query.py "..." --explain             # show how each stage ranked the passages
    python query.py                             # interactive mode
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from hybrid_rag.dense import Embedder  # noqa: E402
from hybrid_rag.generator import Generator  # noqa: E402
from hybrid_rag.pipeline import MODES, HybridRAG, load_index  # noqa: E402
from hybrid_rag.reranker import DEFAULT_RERANK_MODEL, CrossEncoderReranker  # noqa: E402


def fmt(stage: dict | None) -> str:
    return f"#{stage['rank']:<2}" if stage else " - "


def show(result, explain: bool, show_context: bool) -> None:
    print(f"\nQ: {result.question}\nA: {result.answer}\n")
    print(f"Sources (mode = {result.mode}):")
    if explain:
        print("      BM25  Dense  RRF  Rerank  Source")
    for n, h in enumerate(result.hits, start=1):
        where = f"{h.chunk.metadata['source']} > {h.chunk.metadata.get('section') or '-'}"
        if explain:
            s = h.stages
            print(f"  [{n}]  {fmt(s.get('bm25'))}  {fmt(s.get('dense'))}   {fmt(s.get('rrf'))}  {fmt(s.get('rerank'))}    {where}")
        else:
            print(f"  [{n}] {where}  (score {h.score:.3f})")
        if show_context:
            print("      " + h.chunk.text.replace("\n", "\n      ")[:700] + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Query the hybrid RAG pipeline")
    p.add_argument("question", nargs="?")
    p.add_argument("--index-dir", default="index")
    p.add_argument("--mode", choices=MODES, default="hybrid_rerank")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--candidates", type=int, default=20, help="candidates passed from fusion to the reranker")
    p.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    p.add_argument("--llm", choices=["hf", "groq", "openai", "none"], default="hf")
    p.add_argument("--llm-model", default=None)
    p.add_argument("--explain", action="store_true", help="show per-stage ranks")
    p.add_argument("--show-context", action="store_true")
    a = p.parse_args()

    chunks, vectors, embed_model = load_index(a.index_dir)
    reranker = CrossEncoderReranker(a.rerank_model) if a.mode == "hybrid_rerank" else None
    rag = HybridRAG(chunks, vectors, Embedder(embed_model), reranker, Generator(a.llm, a.llm_model),
                    candidates=a.candidates, top_k=a.top_k)

    if a.question:
        show(rag.ask(a.question, a.mode), a.explain, a.show_context)
        return
    print("Interactive mode - type a question, or 'exit' to quit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"", "exit", "quit"}:
            break
        show(rag.ask(q, a.mode), a.explain, a.show_context)


if __name__ == "__main__":
    main()
