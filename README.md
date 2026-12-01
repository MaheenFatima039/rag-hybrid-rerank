# Hybrid RAG: BM25 + Dense Retrieval + Cross-Encoder Reranking

An **advanced Retrieval-Augmented Generation** system that answers questions about a drone user manual. It combines **keyword search (BM25)** with **semantic vector search**, merges the two rankings with **Reciprocal Rank Fusion**, re-scores the best candidates with a **cross-encoder reranker**, and produces answers with **numbered citations**.

This repository is implementation **2 of 2** for the RAG assignment. Implementation 1, *Basic Vector RAG* ([rag-basic-vector](https://github.com/MaheenFatima039/rag-basic-vector)), is a separate repository that uses dense retrieval only.

---

## ▶️ Run it as an app

![Hybrid RAG app demo](docs/app_demo.gif)

*Screen recording of the app answering with a Groq-hosted LLM. Every answer shows how BM25, dense search, Reciprocal Rank Fusion and the cross-encoder reranker each ranked the passages.*

| Answer + per-stage ranking | Reranker lifts the right passage to #1 (E-306) |
|---|---|
| ![AeroCare answer](docs/app_aerocare.png) | ![Stage ranks for E-306](docs/app_stage_ranks.png) |

The app has three tabs:
- **Ask:** chat with the manual.
- **Compare retrieval modes:** one question through BM25, dense, hybrid and hybrid + rerank side by side.
- **Evaluation:** run the 21-question benchmark from the browser.

### Start the app

**1. Install** (once):
```bash
pip install -r requirements.txt
```

**2. Add your Groq key** (once). Copy `.env.example` to a new file named `.env` and paste your free key from [console.groq.com/keys](https://console.groq.com/keys):
```
GROQ_API_KEY=gsk_your_key_here
```
`.env` is git-ignored, so the key never goes to GitHub. You can also paste the key in the app's sidebar instead.

**3. Open the app**, using any of these:
- **Windows:** double-click **`run_app.bat`**
- **Any OS:** `python app.py`
- or `streamlit run app.py`

The app opens in your browser at http://localhost:8501. In the sidebar, choose a Groq model; `llama-3.3-70b-versatile` gives the best answers. To run without a key, choose the local flan-t5 model or Retrieval only.


---

## Why hybrid retrieval?

Each kind of search has different blind spots:

| Query | Dense (embeddings) | Sparse (BM25 keywords) |
|---|---|---|
| "What does error **E-104** mean?" | ✗ Embeddings treat codes like E-104, E-117 and E-203 as near-identical | ✓ Exact token match on `e-104` |
| "Can I bring the batteries **on a plane**?" | ✓ Understands that *plane* ≈ *air travel* | ✗ The manual never says "plane" |

Hybrid retrieval runs both searches and fuses the results, so it handles both kinds of question. A cross-encoder then reads each question–passage pair together and picks the passages that actually answer the question.

## Architecture

```mermaid
flowchart TB
    subgraph Indexing["Indexing (ingest.py)"]
        D[Documents .md/.txt/.pdf] --> C[Section-aware chunker<br/>splits at headings,<br/>repeats table headers]
        C --> E[Embeddings<br/>all-MiniLM-L6-v2]
        C --> B[BM25 statistics<br/>term & document frequencies]
    end
    subgraph Query["Query (query.py)"]
        Q[Question] --> S1[BM25 search<br/>top 20]
        Q --> S2[Dense cosine search<br/>top 20]
        S1 --> F[Reciprocal Rank Fusion<br/>score = Σ 1/(60 + rank)]
        S2 --> F
        F --> R[Cross-encoder reranker<br/>ms-marco-MiniLM-L-6-v2]
        R --> K[Top 4 passages<br/>numbered 1..4]
        K --> G[LLM with citation prompt]
        G --> A["Answer with [1] [2] citations + sources"]
    end
    E -.-> S2
    B -.-> S1
```

### Pipeline stages

| Stage | Technique | File |
|---|---|---|
| **1. Load** | Reads `.md`, `.txt` and `.pdf` files with their metadata. | `src/hybrid_rag/loader.py` |
| **2. Chunk** | *Structure-aware* chunking: it splits at Markdown headings, so a chunk never mixes two sections, and each chunk is prefixed with `Document > Section`. Long sections are packed line by line up to about 600 characters, with one line of overlap. **Table headers are repeated** in every chunk, so each error-code row keeps its column names. | `src/hybrid_rag/chunker.py` |
| **3a. Sparse index** | **Okapi BM25** written from scratch (k1 = 1.5, b = 0.75). The tokenizer keeps identifiers such as `e-104` and `rc-n2` as single tokens. | `src/hybrid_rag/bm25.py` |
| **3b. Dense index** | Sentence-Transformers embeddings (normalised), searched by cosine similarity. | `src/hybrid_rag/dense.py` |
| **4. Fusion** | **Reciprocal Rank Fusion**: `RRF(d) = Σ 1/(k + rank)` with k = 60. It merges the rankings without calibrating their very different score scales. | `src/hybrid_rag/fusion.py` |
| **5. Rerank** | **Cross-encoder** `cross-encoder/ms-marco-MiniLM-L-6-v2` scores each (question, passage) pair jointly for the top 20 fused candidates, and keeps the top 4. | `src/hybrid_rag/reranker.py` |
| **6. Generate** | With an API model (`--llm openai`), the passages are numbered `[1]…[4]` in the prompt, and the LLM must answer only from them and cite the numbers. The small local flan-t5 model can't follow a citation instruction, so it gets a plain grounded prompt. A citation pointing to the passage that best matches its answer is then added. | `src/hybrid_rag/generator.py` |

`src/hybrid_rag/pipeline.py` wires the stages together. It records the rank each passage got at every stage, which `query.py --explain` prints.

## Document collection

`data/manuals/` holds a six-chapter user manual for the **AeroLens X200**, a **fictional** camera drone written as sample data for this project. It deliberately mixes:
- exact identifiers (error codes `E-101`…`E-620`, model numbers `RC-N2` and `AL-X200`), where keyword search matters
- descriptive prose (flight modes, battery care, warranty terms), where semantic search matters
- tables and numeric specifications

| File | Contents |
|---|---|
| `01_specifications.md` | Aircraft, camera, transmission, controller specs |
| `02_flight_modes.md` | Cine/Normal/Sport, Return-to-Home, intelligent features |
| `03_battery.md` | Charging, storage, cold weather, air travel |
| `04_troubleshooting_error_codes.md` | Error-code table and common problems |
| `05_maintenance_firmware.md` | Pre-flight checks, propellers, firmware updates |
| `06_warranty_regulations.md` | Warranty, AeroCare Refresh, flight regulations |

To use your own documents, run `python ingest.py --data-dir your_folder`.

## Project structure

```
rag-hybrid-rerank/
├── data/manuals/           # document collection
├── eval/questions.json     # 21 labelled questions for evaluation
├── src/hybrid_rag/
│   ├── loader.py           # load documents
│   ├── chunker.py          # section-aware chunking
│   ├── bm25.py             # sparse retrieval (from scratch)
│   ├── dense.py            # embeddings + cosine search
│   ├── fusion.py           # reciprocal rank fusion
│   ├── reranker.py         # cross-encoder reranking
│   ├── generator.py        # citation prompt + LLM back-ends
│   └── pipeline.py         # ingest(), HybridRAG.retrieve()/ask()
├── tests/test_hybrid.py    # offline tests (no downloads)
├── ingest.py               # CLI: build index
├── app.py                  # Streamlit web app (Groq / local LLM)
├── run_app.bat / run_app.sh # double-click launchers for the app
├── .env.example            # template for your GROQ_API_KEY
├── docs/                   # screenshots and demo GIF
├── query.py                # CLI: ask questions
├── demo.py                 # run example questions in one go
├── evaluate.py             # CLI: compare retrieval modes
└── requirements.txt
```

## Setup

You need **Python 3.10–3.12**. The first run downloads the embedding model, the reranker and flan-t5-base, about 1 GB in total, and after that everything works offline on CPU.

```bash
git clone https://github.com/MaheenFatima039/rag-hybrid-rerank.git
cd rag-hybrid-rerank

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---|---|
| `sentence-transformers` | Bi-encoder embeddings **and** the cross-encoder reranker |
| `transformers`, `torch`, `sentencepiece` | Local generator model (google/flan-t5-base) |
| `numpy` | Vector search and maths |
| `pypdf` | PDF loading |
| `openai` | Groq and other OpenAI-compatible LLM APIs, including local Ollama |
| `streamlit` | The web app (`app.py`) |
| `pytest` *(optional)* | Tests |

BM25 and Reciprocal Rank Fusion are implemented in this repository, so they need no extra packages.

## Running it

**1. Build the index**

```bash
python ingest.py
```
```
Loaded 6 documents -> N section-aware chunks -> 384-dim vectors + BM25 index
```

**2. Ask questions**

```bash
python query.py "What does error E-104 mean?"
python query.py "Can I take the batteries on a plane?" --explain
python query.py            # interactive mode
python demo.py             # runs 5 example questions in one go, with per-stage ranks
```

With `--explain`, the output shows where each passage ranked at every stage:

```
Q: Can I take the batteries on a plane?
A: <generated answer citing [1]>

Sources (mode = hybrid_rerank):
      BM25  Dense  RRF  Rerank  Source
  [1]  #..   #..    #..  #1      03_battery.md > Air travel
  ...
```

**3. Compare retrieval strategies**

```bash
python evaluate.py
```

This runs the 21 labelled questions in `eval/questions.json` through all four modes and reports:
- **Hit@1:** the share of questions where the top passage comes from the correct document
- **Hit@3:** the share where a correct passage is in the top 3
- **MRR@5:** the mean reciprocal rank of the first correct passage

The table is printed and saved to `eval/results.md`.

### Results

Measured on a Windows laptop (CPU only), with the default models:

| Mode | Hit@1 | Hit@3 | MRR@5 |
|---|---|---|---|
| bm25 | 0.86 | 0.90 | 0.893 |
| dense | 0.95 | 0.95 | 0.964 |
| hybrid (RRF) | 0.90 | **1.00** | 0.944 |
| **hybrid_rerank** | **0.95** | **1.00** | **0.976** |

What the numbers show:
- **BM25 alone** misses paraphrased questions, such as "What happens if the remote controller loses connection?" when the manual says "signal is lost". It also misses "Do I need to register this drone?".
- **Dense alone** has a good top-1 hit rate. But it puts error codes low in the ranking: for "What does error E-104 mean?", the correct row was only 5th in dense search, while BM25 ranked it 1st.
- **Fusion (RRF)** gets a correct passage into the top 3 for every question (Hit@3 = 1.00). Its top-1 rate is lower than dense alone, because rank fusion averages the two lists.
- **The reranker** reorders the fused candidates and gives the best overall results: it ties dense on Hit@1 and has the highest MRR. For "My drone shows E-306…", it moved the correct passage to #1, after BM25 had ranked it #2 and dense #3.

Example `demo.py` retrieval traces (rank of the top passage at each stage):

| Question | BM25 | Dense | RRF | Rerank | Top source |
|---|---|---|---|---|---|
| What does error E-104 mean? | #1 | #5 | #3 | **#1** | 04_troubleshooting > error-code table |
| My drone shows E-306, what should I do? | #2 | #3 | #2 | **#1** | 04_troubleshooting > error-code table |
| Can I take the batteries on a plane? | #2 | #1 | #1 | **#1** | 03_battery > Air travel |
| Is obstacle avoidance active when flying at top speed? | #1 | #1 | #1 | **#1** | 02_flight_modes > Flight modes |

Generated answers from the same run (local `flan-t5-base`, about 1–3 seconds per question on CPU):

| Question | Answer |
|---|---|
| What does error E-104 mean? | Inertial measurement unit data is abnormal, often after a hard landing or a big temperature change [1] |
| Is obstacle avoidance active when flying at top speed? | Obstacle sensing is disabled in Sport mode. [1] |
| How many replacements does AeroCare Refresh include? | up to 2 replacements in 12 months for a service fee per replacement [1] |
| Can I take the batteries on a plane? | Yes |
| My drone shows E-306, what should I do? | I don't know based on the manual. ⚠️ |

⚠️ For E-306, retrieval worked: the reranker put the correct error-code row first. The small generator still failed to read the answer out of the Markdown table row. This is a generation limitation, not a retrieval one. A larger model (`--llm openai`), or turning table rows into sentences during chunking, would fix it.

### Options

| Script | Flag | Default | Meaning |
|---|---|---|---|
| `query.py` | `--mode` | `hybrid_rerank` | `bm25`, `dense`, `hybrid` (RRF only) or `hybrid_rerank` |
| | `--top-k` | 4 | Passages given to the LLM |
| | `--candidates` | 20 | Candidates from each retriever, and passed to the reranker |
| | `--llm` | `hf` | `hf` (local flan-t5), `openai` (any compatible API) or `none` (retrieval only) |
| | `--explain` / `--show-context` | off | Show per-stage ranks / the passage text |
| `ingest.py` | `--max-chars`, `--overlap-lines` | 600, 1 | Chunking parameters |

### Choosing the language model

| Option | How |
|---|---|
| Local, free *(default)* | `python query.py "..."` uses `google/flan-t5-base`. Try `--llm-model google/flan-t5-large` for better answers |
| OpenAI | `set LLM_API_KEY=sk-...`, then `--llm openai` (default model `gpt-4o-mini`) |
| Groq (free key) | `set GROQ_API_KEY=gsk_...`, then `--llm groq` (default `llama-3.3-70b-versatile`) |
| Ollama (local) | `set LLM_BASE_URL=http://localhost:11434/v1` and `set LLM_MODEL=llama3.2`, then `--llm openai` |
| Retrieval only | `--llm none` |

On macOS/Linux, use `export` instead of `set`.

## Web app details

The app is described [at the top of this README](#️-run-it-as-an-app). A few more details:
- It reads `GROQ_API_KEY` from `.env` or the environment. You can also paste the key in the sidebar; it stays in your browser session and is never saved.
- After you enter a key, the model list loads live from Groq, so new Groq models show up automatically.
- `python query.py "your question" --llm groq` uses Groq from the command line too.

## Tests

```bash
pytest -q
```

The tests use stand-in models, so they need no downloads. They check:
- the tokenizer keeps error codes as single tokens
- BM25 ranks exact matches first
- the RRF formula is correct
- table headers are repeated across chunks
- all four retrieval modes work and record their per-stage ranks
- the evaluation metrics are valid

## Comparison with implementation 1 (Basic Vector RAG)

| | Basic Vector RAG | Hybrid RAG (this repo) |
|---|---|---|
| Chunking | Fixed-size recursive, character overlap | Section-aware, table headers repeated |
| Retrieval | Dense only (FAISS) | BM25 + dense, fused with RRF |
| Second stage | None | Cross-encoder reranking |
| Answers | Plain answer + sources | Numbered citations [1] [2] + sources |
| Evaluation | Example questions | Labelled set with Hit@k / MRR across 4 modes |
| Best at | Paraphrased, conceptual questions | Mixed queries with codes, names and numbers |
| Cost | Faster, fewer models | Extra reranker pass (~20 pairs per query) |

## License

MIT
