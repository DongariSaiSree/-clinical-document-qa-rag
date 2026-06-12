# Clinical Document Q&A — RAG Application

A production-ready Retrieval-Augmented Generation (RAG) pipeline for clinical document question-answering.
Upload discharge summaries, progress notes, operative reports, or any clinical text, then ask questions
grounded in the documents.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         STREAMLIT UI (app/)                             │
│  File Upload → Ingest → Chunk → Index          Query → Answer + Badge  │
└───────────────────────────────┬─────────────────────────┬───────────────┘
                                │                         │
             ┌──────────────────▼──────────────┐  ┌──────▼──────────────┐
             │        INGESTION & CHUNKING      │  │   GENERATION        │
             │  ingestion.py  ─►  chunking.py   │  │  generation.py      │
             │  PDF/TXT loader  500-token chunks │  │  GPT-4o-mini        │
             │  with metadata   50-token overlap │  │  grounded prompts   │
             └──────────────────┬──────────────┘  └──────▲──────────────┘
                                │                        │
             ┌──────────────────▼──────────────┐  ┌──────┴──────────────┐
             │        HYBRID RETRIEVAL          │  │  GROUNDING CHECK    │
             │        retrieval.py              │  │  evaluation.py      │
             │                                  │  │                     │
             │  ┌──────────────┐  ┌──────────┐ │  │  lexical overlap    │
             │  │ FAISS (dense)│  │ BM25     │ │  │  NLI cross-encoder  │
             │  │ text-embed-  │  │ keyword  │ │  │  LLM self-check     │
             │  │ 3-small /    │  │ search   │ │  └─────────────────────┘
             │  │ MiniLM-L6-v2 │  │ rank_bm25│ │
             │  └──────┬───────┘  └────┬─────┘ │
             │         │    RRF Fusion  │       │
             │         └───────┬────────┘       │
             │            ┌────▼──────┐         │
             │            │ Cross-enc │         │
             │            │ reranker  │         │
             │            └────┬──────┘         │
             └─────────────────▼────────────────┘
                         top-k chunks
```

### Key design decisions

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Chunking | Token-based sliding window (500/50) | Predictable sizes for OpenAI context window; overlap prevents answer fragmentation across chunk boundaries |
| Dense embeddings | OpenAI `text-embedding-3-small` (default) / `all-MiniLM-L6-v2` (free fallback) | OpenAI offers best clinical-domain quality; MiniLM runs locally at no cost |
| Sparse retrieval | BM25 (rank_bm25) | Catches exact medication names, lab values, MRN numbers that semantic search may miss |
| Fusion | Reciprocal Rank Fusion (RRF, k=60) | Robust, parameter-free score normalization across heterogeneous retrievers |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Precision pass over fused candidates at low latency |
| Generation | GPT-4o-mini, temperature=0 | Cost-effective, deterministic, sufficient for clinical Q&A |
| Grounding check | Lexical (fast) / NLI / LLM self-check | Tiered — choose based on latency vs. accuracy needs |

---

## Project Structure

```
clinical-rag/
├── src/
│   ├── __init__.py
│   ├── ingestion.py      # PDF/TXT document loading
│   ├── chunking.py       # Overlapping token-based chunking
│   ├── retrieval.py      # FAISS + BM25 hybrid retrieval + reranking
│   ├── generation.py     # GPT-4o-mini answer generation
│   └── evaluation.py     # Grounding / hallucination check
├── app/
│   └── streamlit_app.py  # Streamlit web interface
├── tests/
│   ├── test_chunking.py  # Unit tests for chunking
│   └── test_retrieval.py # Unit tests for retrieval
├── data/
│   └── sample_notes/     # Synthetic clinical notes for demo
│       ├── note_001.txt  # Heart failure discharge summary
│       ├── note_002.txt  # Epilepsy progress note
│       └── note_003.txt  # Appendectomy operative report
├── requirements.txt
└── README.md
```

---

## Setup

### Prerequisites

- Python 3.10+
- An OpenAI API key (optional — app works without it using free local embeddings; generation requires it)

### 1. Clone / download

```bash
git clone <your-repo-url>
cd clinical-rag
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **GPU acceleration (optional):** Replace `faiss-cpu` with `faiss-gpu` in requirements.txt if you have a CUDA-capable GPU.

### 4. Set your OpenAI API key (optional)

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
```

Or export it in your shell:

```bash
export OPENAI_API_KEY=sk-...
```

Without an API key the app will use `sentence-transformers/all-MiniLM-L6-v2` for embeddings (downloads ~90 MB on first run) and will disable answer generation.

### 5. Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

The app opens at `http://localhost:8501`.

---

## Usage

1. **Upload documents** — Use the sidebar to upload `.pdf` or `.txt` clinical notes, or click **Load sample clinical notes** to use the bundled synthetic notes.
2. **Ask a question** — Type a clinical question or click a suggestion chip.
3. **Review the answer** — The answer is generated from the retrieved chunks only. Sources are shown below the answer.
4. **Check grounding** — A color-coded badge indicates whether the answer is supported by the retrieved context:
   - ✅ **Grounded** — all claims traceable to context
   - ⚠️ **Partially Grounded** — most claims supported; some uncertain
   - 🚨 **Potentially Ungrounded** — answer may contain hallucinated content
5. **Switch grounding method** in the sidebar: `lexical` (instant), `nli` (local model), or `llm` (most accurate, uses GPT-4o-mini tokens).

---

## Running Tests

```bash
# Fast tests only (no model downloads)
SKIP_SLOW=1 pytest tests/ -v

# Full test suite (downloads HuggingFace models ~300 MB first run)
pytest tests/ -v

# With coverage
pytest tests/ -v --cov=src --cov-report=term-missing
```

Test breakdown:

| File | Tests | What's covered |
|------|-------|----------------|
| `test_chunking.py` | 17 | token_count, separator splitting, chunk sizes, overlap, metadata, edge cases |
| `test_retrieval.py` | 18 | BM25 build/search/save/load, RRF fusion + deduplication, VectorIndex, HybridRetriever |

---

## Configuration Reference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `chunk_size` | 500 | Tokens per chunk |
| `overlap` | 50 | Overlap tokens between adjacent chunks |
| `top_k` | 5 | Final chunks returned to LLM |
| `fetch_k` | 20 | Candidates fetched per index before fusion |
| `model` | `gpt-4o-mini` | OpenAI generation model |
| `temperature` | 0.0 | LLM temperature (0 = deterministic) |
| `grounding_method` | `lexical` | `lexical` \| `nli` \| `llm` |
| `embedding_model` | auto | `text-embedding-3-small` (OpenAI) or `all-MiniLM-L6-v2` (HuggingFace) |

---

## Limitations & Clinical Disclaimer

- This application is a **research/educational prototype**. It is **not validated for clinical decision-making**.
- Answers may be incomplete or incorrect. Always verify against the source documents.
- The grounding check reduces but does not eliminate hallucination risk.
- Do not upload real patient data containing PHI/PII unless you have appropriate data-handling controls in place. The bundled sample notes are entirely synthetic.

---

## Extending the Application

- **Add more document types:** Extend `ingestion.py` to support DICOM SR, HL7 FHIR JSON, or Word documents.
- **Persistent index:** Call `retriever.save("index_dir/")` after building and `HybridRetriever.load("index_dir/")` on startup to avoid re-indexing on every run.
- **Better chunking:** Try semantic chunking (`langchain_experimental.text_splitter.SemanticChunker`) for clinical sections (SOAP notes, discharge instructions).
- **Evaluation:** Add RAGAS or TruLens metrics for automated RAG quality benchmarking.
- **Auth & multi-user:** Wrap in a FastAPI backend with per-user index namespaces.
