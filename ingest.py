"""Build the hybrid index: load -> section-aware chunking -> embeddings (dense) + BM25 statistics (sparse).

Usage:
    python ingest.py
    python ingest.py --data-dir my_docs --max-chars 800
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from hybrid_rag.dense import DEFAULT_EMBED_MODEL, Embedder  # noqa: E402
from hybrid_rag.pipeline import ingest  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Index documents for hybrid RAG")
    p.add_argument("--data-dir", default="data/manuals")
    p.add_argument("--index-dir", default="index")
    p.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    p.add_argument("--max-chars", type=int, default=600, help="maximum characters per chunk")
    p.add_argument("--overlap-lines", type=int, default=1, help="lines shared between consecutive chunks of a section")
    a = p.parse_args()
    ingest(a.data_dir, a.index_dir, Embedder(a.embed_model), a.max_chars, a.overlap_lines)
    print(f"Index saved to '{a.index_dir}/'. Next: python query.py \"your question\"")


if __name__ == "__main__":
    main()
