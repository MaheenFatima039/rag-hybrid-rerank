"""Streamlit web app for the Hybrid RAG (BM25 + dense -> RRF -> cross-encoder rerank).

Run (any of these opens the app in your browser):
    python app.py
    streamlit run app.py
    double-click run_app.bat (Windows)

Put your Groq API key in a .env file (see .env.example) or paste it in the sidebar (free at https://console.groq.com/keys) for
cited answers from Llama, or use the local flan-t5 model with no key.
"""
import json
import os
import sys
import time
from pathlib import Path


# ---------- run as an app: `python app.py` starts the Streamlit server and opens the browser ----------
def _inside_streamlit() -> bool:
    try:
        from streamlit import runtime
        return runtime.exists()
    except Exception:
        return False


if __name__ == "__main__" and not _inside_streamlit():
    import subprocess

    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]))


def _load_env_file(path: Path) -> None:
    """Read KEY=VALUE lines from .env (e.g. GROQ_API_KEY) so the key doesn't have to be pasted every time."""
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                if value.strip():
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


ROOT = Path(__file__).parent
_load_env_file(ROOT / ".env")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from hybrid_rag.dense import DEFAULT_EMBED_MODEL, Embedder  # noqa: E402
from hybrid_rag.generator import GROQ_BASE_URL, GROQ_DEFAULT_MODEL, Generator  # noqa: E402
from hybrid_rag.pipeline import MODES, HybridRAG, ingest, load_index  # noqa: E402
from hybrid_rag.reranker import CrossEncoderReranker  # noqa: E402

DATA_DIR, INDEX_DIR = ROOT / "data" / "manuals", ROOT / "index"
MODE_LABELS = {"hybrid_rerank": "Hybrid + rerank (best)", "hybrid": "Hybrid (RRF only)", "dense": "Dense only", "bm25": "BM25 only"}
EXAMPLES = [
    "What does error E-104 mean?",
    "My drone shows E-306, what should I do?",
    "Can I take the batteries on a plane?",
    "Is obstacle avoidance active when flying at top speed?",
    "How many replacements does AeroCare Refresh include?",
]

st.set_page_config(page_title="Hybrid RAG · Drone Manual", page_icon="🛸", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model, reranker and index…")
def load_rag():
    embedder = Embedder(DEFAULT_EMBED_MODEL)
    if not (INDEX_DIR / "chunks.json").exists():
        ingest(DATA_DIR, INDEX_DIR, embedder)
    chunks, vectors, _ = load_index(INDEX_DIR)
    return HybridRAG(chunks, vectors, embedder, CrossEncoderReranker())


@st.cache_resource(show_spinner="Loading the answer model…")
def load_generator(backend: str, model: str | None, api_key: str | None):
    return Generator(backend, model, api_key=api_key)


@st.cache_data(ttl=3600, show_spinner=False)
def groq_models(api_key: str) -> list[str]:
    from openai import OpenAI

    ids = [m.id for m in OpenAI(base_url=GROQ_BASE_URL, api_key=api_key).models.list().data]
    chat = [i for i in ids if not any(x in i for x in ("whisper", "tts", "guard", "embed"))]
    return sorted(chat, key=lambda i: (i != GROQ_DEFAULT_MODEL, i))


def rank(stage: dict | None) -> str:
    return f"#{stage['rank']}" if stage else "–"


def stage_table(hits) -> pd.DataFrame:
    return pd.DataFrame([{
        "#": n,
        "source": h.chunk.metadata["source"],
        "section": h.chunk.metadata.get("section") or "–",
        "BM25": rank(h.stages.get("bm25")),
        "Dense": rank(h.stages.get("dense")),
        "RRF": rank(h.stages.get("rrf")),
        "Rerank": rank(h.stages.get("rerank")),
    } for n, h in enumerate(hits, start=1)])


# ---------- sidebar ----------
with st.sidebar:
    st.header("⚙️ Settings")
    choice = st.radio("Answer model", ["Groq (cloud, best quality)", "flan-t5 (local, no key)", "Retrieval only"])
    backend = {"Groq (cloud, best quality)": "groq", "flan-t5 (local, no key)": "hf", "Retrieval only": "none"}[choice]
    api_key, model = None, None
    if backend == "groq":
        api_key = st.text_input("Groq API key", value=os.getenv("GROQ_API_KEY", ""), type="password",
                                help="Free key from console.groq.com/keys. It stays in this browser session only.")
        if api_key and api_key == os.getenv("GROQ_API_KEY"):
            st.caption("✅ Key loaded from .env")
        if api_key:
            try:
                model = st.selectbox("Groq model", groq_models(api_key))
            except Exception as e:
                st.error(f"Could not reach Groq: {e}")
                api_key = None
        else:
            st.info("Paste your Groq key to enable answers.")
    mode = st.selectbox("Retrieval mode", MODES[::-1], format_func=MODE_LABELS.get)
    top_k = st.slider("Passages given to the LLM (top-k)", 1, 8, 4)
    st.divider()
    st.caption("**Pipeline:** BM25 (top 20) + dense (top 20) → Reciprocal Rank Fusion → cross-encoder rerank → top-k → LLM with [n] citations")
    if st.button("🗑️ Clear chat"):
        st.session_state.history = []

# ---------- main ----------
st.title("🛸 Hybrid RAG")
st.write("Ask about the **AeroLens X200** drone manual (a fictional product). Keyword search (BM25) and vector search "
         "run side by side, their rankings are fused, and a cross-encoder reranks the best candidates.")

rag = load_rag()
ready = backend != "groq" or bool(api_key)
generator = load_generator(backend, model, api_key) if ready else None

tab_chat, tab_compare, tab_eval = st.tabs(["💬 Ask", "🔬 Compare retrieval modes", "📊 Evaluation"])

with tab_chat:
    st.session_state.setdefault("history", [])
    cols = st.columns(len(EXAMPLES))
    clicked = None
    for col, q in zip(cols, EXAMPLES):
        if col.button(q, use_container_width=True):
            clicked = q
    question = st.chat_input("Ask a question about the drone manual…") or clicked
    if question and ready:
        rag.generator, rag.top_k = generator, top_k
        t = time.time()
        with st.spinner("Searching, reranking and answering…"):
            result = rag.ask(question, mode)
        st.session_state.history.append({"q": question, "a": result.answer, "hits": result.hits, "mode": mode,
                                         "secs": time.time() - t, "model": generator.model_name})
    elif question:
        st.warning("Add your Groq API key in the sidebar first (or switch to the local model).")

    for turn in reversed(st.session_state.history):
        with st.chat_message("user"):
            st.write(turn["q"])
        with st.chat_message("assistant"):
            st.write(turn["a"])
            st.caption(f"{turn['model']} · {MODE_LABELS[turn['mode']]} · {turn['secs']:.1f}s")
            st.markdown("**How each stage ranked the passages**")
            st.dataframe(stage_table(turn["hits"]), hide_index=True, use_container_width=True)
            with st.expander("📄 Show passage text"):
                for n, h in enumerate(turn["hits"], start=1):
                    st.markdown(f"**[{n}] {h.chunk.metadata['source']}** › {h.chunk.metadata.get('section') or '–'}")
                    st.code(h.chunk.text, language=None, wrap_lines=True)

with tab_compare:
    st.write("Run one question through all four retrieval modes and see which passages each one puts on top. "
             "No LLM is used here, so it's fast.")
    q = st.text_input("Question", value="What does error E-104 mean?")
    if q:
        cols = st.columns(4)
        for col, m in zip(cols, MODES):
            hits = rag.retrieve(q, m, top_k=3)
            with col:
                st.subheader(MODE_LABELS[m])
                for n, h in enumerate(hits, start=1):
                    st.markdown(f"**{n}.** `{h.chunk.metadata['source']}`  \n{h.chunk.metadata.get('section') or '–'}")

with tab_eval:
    st.write("Retrieval quality on the 21 labelled questions in `eval/questions.json` "
             "(Hit@1 = correct document ranked first; MRR = mean reciprocal rank).")
    results_file = ROOT / "eval" / "results.md"
    if st.button("▶️ Run evaluation now (about 30 s)"):
        from evaluate import evaluate

        questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
        with st.spinner("Evaluating 21 questions × 4 modes…"):
            res = evaluate(rag, questions, list(MODES))
        df = pd.DataFrame([{"mode": MODE_LABELS[m], "Hit@1": r["hit@1"], "Hit@3": r["hit@3"], "MRR@5": r["mrr@5"]}
                           for m, r in res.items()])
        st.dataframe(df.style.format({"Hit@1": "{:.2f}", "Hit@3": "{:.2f}", "MRR@5": "{:.3f}"}), hide_index=True)
        st.bar_chart(df.set_index("mode")[["Hit@1", "MRR@5"]])
        for m, r in res.items():
            if r["misses"]:
                st.caption(f"**{MODE_LABELS[m]}** top-1 misses: " + "; ".join(r["misses"]))
    elif results_file.exists():
        st.markdown(results_file.read_text(encoding="utf-8"))
