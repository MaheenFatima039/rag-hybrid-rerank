"""Offline tests with stand-in models (no downloads), so they run in about a second."""
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evaluate import evaluate  # noqa: E402
from hybrid_rag.bm25 import BM25, tokenize  # noqa: E402
from hybrid_rag.chunker import chunk_documents  # noqa: E402
from hybrid_rag.fusion import reciprocal_rank_fusion  # noqa: E402
from hybrid_rag.generator import build_prompt  # noqa: E402
from hybrid_rag.loader import load_documents  # noqa: E402
from hybrid_rag.pipeline import MODES, HybridRAG, ingest, load_index  # noqa: E402

DATA = ROOT / "data" / "manuals"


class HashEmbedder:
    model_name = "hash-test"

    def embed(self, texts):
        out = np.zeros((len(texts), 512), dtype="float32")
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, zlib.crc32(w.encode()) % 512] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class OverlapReranker:
    def score(self, query, passages):
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) / (1 + len(tokenize(p)) ** 0.5) for p in passages]


def build(tmp_path):
    ingest(DATA, tmp_path, HashEmbedder())
    chunks, vectors, _ = load_index(tmp_path)
    return HybridRAG(chunks, vectors, HashEmbedder(), OverlapReranker())


def test_tokenizer_keeps_error_codes():
    assert "e-104" in tokenize("Error E-104 appeared")
    assert "rc-n2" in tokenize("the RC-N2 controller")
    assert "the" not in tokenize("the drone")


def test_bm25_prefers_rare_exact_terms():
    bm = BM25(["error e-104 imu error", "error e-203 weak gps", "battery charging time"])
    assert bm.search("what is e-104", 3)[0][0] == 0


def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]], k=60))
    assert fused[1] == fused[2] > fused[3] > 0
    assert abs(fused[1] - (1 / 61 + 1 / 62)) < 1e-12


def test_chunker_is_section_aware_and_repeats_table_header():
    chunks = chunk_documents(load_documents(DATA), max_chars=400)
    table_chunks = [c for c in chunks if "| E-" in c.text]
    assert len(table_chunks) > 1
    assert all("| Code | Message |" in c.text for c in table_chunks)
    assert all(c.metadata["section"] for c in chunks if c.metadata["source"] == "03_battery.md")


def test_all_modes_and_stage_tracking(tmp_path):
    rag = build(tmp_path)
    for mode in MODES:
        hits = rag.retrieve("What does error E-104 mean?", mode)
        assert hits and hits[0].chunk.metadata["source"] == "04_troubleshooting_error_codes.md", mode
    hit = rag.retrieve("What does error E-104 mean?", "hybrid_rerank")[0]
    assert {"rrf", "rerank"} <= set(hit.stages)


def test_evaluate_returns_valid_metrics(tmp_path):
    rag = build(tmp_path)
    qs = [{"question": "What does error E-104 mean?", "sources": ["04_troubleshooting_error_codes.md"]},
          {"question": "How many replacements does AeroCare Refresh include?", "sources": ["06_warranty_regulations.md"]}]
    res = evaluate(rag, qs, ["bm25", "hybrid_rerank"])
    for r in res.values():
        assert 0 <= r["hit@1"] <= r["hit@3"] <= 1 and 0 <= r["mrr@5"] <= 1
    assert res["bm25"]["hit@1"] == 1.0


def test_prompt_numbers_passages():
    chunks = chunk_documents(load_documents(DATA))[:2]
    prompt = build_prompt("q?", chunks)
    assert "[1]" in prompt and "[2]" in prompt and "Cite" in prompt


def test_add_citation_points_to_matching_passage():
    from hybrid_rag.generator import add_citation
    chunks = chunk_documents(load_documents(DATA))
    battery = [c for c in chunks if "Air travel" in c.text][0]
    other = [c for c in chunks if "Gimbal" in c.text][0]
    assert add_citation("Yes, in carry-on luggage, not checked luggage", [other, battery]).endswith("[2]")
    assert add_citation("I don't know based on the manual.", [other]) == "I don't know based on the manual."
