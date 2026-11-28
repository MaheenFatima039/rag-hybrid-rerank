"""Compare retrieval strategies on a labelled question set.

For every question in eval/questions.json we know which document(s) contain the
answer. For each retrieval mode we measure:
  Hit@1  - share of questions whose top passage comes from a correct document
  Hit@3  - share with a correct document in the top 3
  MRR@5  - mean reciprocal rank of the first correct passage (0 if not in the top 5)

Usage:
    python evaluate.py                    # all four modes, results also saved to eval/results.md
    python evaluate.py --modes bm25 dense
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from hybrid_rag.pipeline import MODES, HybridRAG, load_index  # noqa: E402


def evaluate(rag: HybridRAG, questions: list[dict], modes, k: int = 5) -> dict:
    results = {}
    for mode in modes:
        hit1 = hit3 = rr = 0.0
        misses = []
        for q in questions:
            sources = [h.chunk.metadata["source"] for h in rag.retrieve(q["question"], mode, top_k=k)]
            first = next((r for r, s in enumerate(sources, start=1) if s in q["sources"]), None)
            hit1 += first == 1
            hit3 += first is not None and first <= 3
            rr += 1 / first if first else 0
            if first != 1:
                misses.append(q["question"])
        n = len(questions)
        results[mode] = {"hit@1": hit1 / n, "hit@3": hit3 / n, "mrr@5": rr / n, "misses": misses}
    return results


def to_markdown(results: dict, n: int) -> str:
    lines = [f"Evaluated on {n} labelled questions.\n", "| Mode | Hit@1 | Hit@3 | MRR@5 |", "|---|---|---|---|"]
    for mode, r in results.items():
        lines.append(f"| {mode} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r['mrr@5']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate retrieval modes")
    p.add_argument("--index-dir", default="index")
    p.add_argument("--questions", default="eval/questions.json")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--out", default="eval/results.md")
    a = p.parse_args()

    from hybrid_rag.dense import Embedder
    from hybrid_rag.reranker import CrossEncoderReranker

    chunks, vectors, embed_model = load_index(a.index_dir)
    reranker = CrossEncoderReranker() if "hybrid_rerank" in a.modes else None
    rag = HybridRAG(chunks, vectors, Embedder(embed_model), reranker)
    questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))

    results = evaluate(rag, questions, a.modes)
    table = to_markdown(results, len(questions))
    print(table)
    for mode, r in results.items():
        if r["misses"]:
            print(f"\n{mode}: top-1 misses -> " + "; ".join(r["misses"]))
    Path(a.out).write_text(table + "\n", encoding="utf-8")
    print(f"\nSaved to {a.out}")


if __name__ == "__main__":
    main()
