"""
streamlit_app.py — Clinical Document Q&A Streamlit Interface

Features:
  - Upload one or more PDF/TXT clinical documents
  - Automatic chunking, embedding, and indexing on upload
  - Hybrid retrieval (FAISS + BM25) with reranking
  - GPT-4o-mini answer generation
  - Grounding check with color-coded verdict badge
  - Source accordion showing retrieved chunks
  - Persistent index across session (st.session_state)
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

import streamlit as st

# ---------------------------------------------------------------------------
# Path setup: allow importing from ../src
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.ingestion import load_uploaded_files
from src.chunking import chunk_documents
from src.retrieval import HybridRetriever
from src.generation import generate_answer, stream_answer, GenerationResult
from src.evaluation import check_grounding, Verdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Clinical Document Q&A",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .verdict-grounded   { color: #2d8a4e; font-weight: bold; }
    .verdict-partial    { color: #c87d0e; font-weight: bold; }
    .verdict-ungrounded { color: #c0392b; font-weight: bold; }
    .verdict-gray       { color: #7f8c8d; font-weight: bold; }
    .source-card { background: #f7f9fc; border-left: 4px solid #4a90d9;
                   padding: 0.75rem 1rem; margin-bottom: 0.5rem; border-radius: 4px; }
    .metric-box  { background: #eaf4fb; padding: 0.5rem 1rem;
                   border-radius: 6px; text-align: center; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
def _init_state():
    defaults = {
        "retriever": None,
        "chunks": [],
        "filenames": [],
        "history": [],       # List of {"query": ..., "result": ..., "grounding": ...}
        "api_key_set": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/medical-history.png", width=72)
    st.title("Clinical RAG")
    st.caption("Retrieval-Augmented Generation for clinical documents")
    st.divider()

    # API key
    st.subheader("🔑 OpenAI API Key")
    api_key_input = st.text_input(
        "Enter your OpenAI API key",
        type="password",
        placeholder="sk-...",
        help="Required for GPT-4o-mini generation and text-embedding-3-small. "
             "Leave blank to use free HuggingFace embeddings (no generation).",
    )
    if api_key_input:
        os.environ["OPENAI_API_KEY"] = api_key_input
        st.session_state["api_key_set"] = True
        st.success("API key set ✓")
    elif os.getenv("OPENAI_API_KEY"):
        st.session_state["api_key_set"] = True
        st.info("API key loaded from environment ✓")
    else:
        st.warning("No API key — embeddings will use free local model; generation disabled.")

    st.divider()

    # Settings
    st.subheader("⚙️ Settings")
    chunk_size = st.slider("Chunk size (tokens)", 200, 1000, 500, 50)
    overlap = st.slider("Overlap (tokens)", 0, 200, 50, 10)
    top_k = st.slider("Top-K chunks to retrieve", 1, 10, 5)
    grounding_method = st.selectbox(
        "Grounding check method",
        ["lexical", "nli", "llm"],
        help="lexical = fast rule-based | nli = local NLI model | llm = GPT-4o-mini (most accurate)",
    )
    use_streaming = st.checkbox("Stream answer", value=True)

    st.divider()

    # File uploader
    st.subheader("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload clinical notes (PDF or TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Supports discharge summaries, progress notes, operative reports, etc.",
    )

    if uploaded_files:
        new_names = [f.name for f in uploaded_files]
        if new_names != st.session_state["filenames"]:
            with st.spinner("Ingesting and indexing documents…"):
                try:
                    docs = load_uploaded_files(uploaded_files)
                    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)

                    api_key_available = bool(os.getenv("OPENAI_API_KEY"))
                    retriever = HybridRetriever(
                        embedding_model=None,  # auto-selects OpenAI or HuggingFace
                        use_reranker=True,
                    )
                    retriever.build(chunks)

                    st.session_state["retriever"] = retriever
                    st.session_state["chunks"] = chunks
                    st.session_state["filenames"] = new_names
                    st.success(
                        f"Indexed {len(chunks)} chunks from {len(docs)} document(s)."
                    )
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")
                    logger.exception("Indexing error")

    # Index stats
    if st.session_state["chunks"]:
        st.divider()
        st.caption(f"**Indexed:** {len(st.session_state['chunks'])} chunks from "
                   f"{len(st.session_state['filenames'])} file(s)")
        for fn in st.session_state["filenames"]:
            st.caption(f"  • {fn}")

    # Load sample data button
    st.divider()
    if st.button("📋 Load sample clinical notes", use_container_width=True):
        sample_dir = ROOT / "data" / "sample_notes"
        if sample_dir.exists():
            from src.ingestion import load_documents
            with st.spinner("Loading sample notes…"):
                try:
                    docs = load_documents([sample_dir])
                    chunks = chunk_documents(docs, chunk_size=chunk_size, overlap=overlap)
                    retriever = HybridRetriever(use_reranker=True)
                    retriever.build(chunks)
                    st.session_state["retriever"] = retriever
                    st.session_state["chunks"] = chunks
                    st.session_state["filenames"] = [
                        p.name for p in sorted(sample_dir.glob("*.txt"))
                    ]
                    st.success(f"Loaded {len(chunks)} chunks from sample notes.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to load samples: {exc}")
        else:
            st.warning("Sample data directory not found at data/sample_notes/")

# ---------------------------------------------------------------------------
# Main content
# ---------------------------------------------------------------------------
st.title("🏥 Clinical Document Q&A")
st.caption(
    "Ask questions about uploaded clinical notes. "
    "Answers are grounded in the retrieved document context."
)

if not st.session_state["retriever"]:
    st.info(
        "👈 Upload documents in the sidebar or click **Load sample clinical notes** to get started.",
        icon="📋",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Query input
# ---------------------------------------------------------------------------
col_q, col_btn = st.columns([5, 1])
with col_q:
    query = st.text_input(
        "Ask a clinical question",
        placeholder="e.g. What medications was the patient discharged on? What was the BNP value?",
        label_visibility="collapsed",
    )
with col_btn:
    submit = st.button("Ask", type="primary", use_container_width=True)

# Suggested questions
st.caption("Suggested questions:")
cols = st.columns(3)
suggestions = [
    "What was the patient's primary diagnosis?",
    "What lab values were abnormal?",
    "What medications were prescribed at discharge?",
]
for i, (col, suggestion) in enumerate(zip(cols, suggestions)):
    with col:
        if st.button(suggestion, key=f"sugg_{i}", use_container_width=True):
            query = suggestion
            submit = True

# ---------------------------------------------------------------------------
# Answer pipeline
# ---------------------------------------------------------------------------
if submit and query:
    retriever: HybridRetriever = st.session_state["retriever"]

    with st.spinner("Retrieving relevant context…"):
        retrieved = retriever.retrieve(query, k=top_k, fetch_k=top_k * 4)

    if not retrieved:
        st.warning("No relevant chunks found. Try rephrasing your question.")
        st.stop()

    # --- Generation ---
    answer_placeholder = st.empty()
    result: Optional[GenerationResult] = None

    if not st.session_state["api_key_set"]:
        st.warning(
            "OpenAI API key not set. Enter your key in the sidebar to enable answer generation. "
            "Retrieved context is shown below."
        )
    else:
        if use_streaming:
            collected = []
            with answer_placeholder.container():
                st.subheader("💬 Answer")
                answer_box = st.empty()
                for token in stream_answer(query, retrieved):
                    collected.append(token)
                    answer_box.markdown("".join(collected))
            full_answer = "".join(collected)
        else:
            with st.spinner("Generating answer…"):
                result = generate_answer(query, retrieved)
            full_answer = result.answer
            with answer_placeholder.container():
                st.subheader("💬 Answer")
                st.markdown(full_answer)

        if result:
            m1, m2, m3 = st.columns(3)
            m1.metric("Prompt tokens", result.prompt_tokens)
            m2.metric("Completion tokens", result.completion_tokens)
            m3.metric("Model", result.model)

        # --- Grounding check ---
        with st.spinner("Running grounding check…"):
            grounding = check_grounding(full_answer, retrieved, method=grounding_method)

        verdict_labels = {
            Verdict.GROUNDED: ("✅ Grounded", "grounded"),
            Verdict.PARTIALLY_GROUNDED: ("⚠️ Partially Grounded", "partial"),
            Verdict.UNGROUNDED: ("🚨 Potentially Ungrounded", "ungrounded"),
            Verdict.INSUFFICIENT_CONTEXT: ("ℹ️ Insufficient Context", "gray"),
        }
        label_text, css_class = verdict_labels[grounding.verdict]

        st.subheader("🔍 Grounding Check")
        col_v, col_c = st.columns([2, 1])
        with col_v:
            st.markdown(
                f'<span class="verdict-{css_class}">{label_text}</span> '
                f'(confidence: {grounding.confidence:.0%})',
                unsafe_allow_html=True,
            )
            st.caption(f"Method: {grounding.method} | {grounding.explanation}")
        with col_c:
            if grounding.flagged_phrases:
                with st.expander(f"⚠️ {len(grounding.flagged_phrases)} flagged phrase(s)"):
                    for phrase in grounding.flagged_phrases:
                        st.markdown(f"- `{phrase}`")

        # Save to history
        st.session_state["history"].append({
            "query": query,
            "answer": full_answer,
            "grounding": grounding,
            "sources": retrieved,
        })

    # --- Retrieved context ---
    st.subheader(f"📄 Retrieved Context ({len(retrieved)} chunks)")
    for rank, (doc, score) in enumerate(retrieved, start=1):
        meta = doc.metadata
        with st.expander(
            f"Chunk {rank} | {meta.get('filename', 'unknown')} "
            f"| chunk #{meta.get('chunk_index', '?')} "
            f"| score {score:.4f}"
        ):
            st.markdown(
                f"**Source:** `{meta.get('source', 'unknown')}`  \n"
                f"**Tokens:** {meta.get('chunk_token_count', '?')}  \n"
                f"**Relevance score:** {score:.4f}"
            )
            st.text(doc.page_content)

# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
if st.session_state["history"]:
    st.divider()
    with st.expander(f"📜 Question history ({len(st.session_state['history'])} entries)"):
        for i, entry in enumerate(reversed(st.session_state["history"]), start=1):
            st.markdown(f"**Q{i}:** {entry['query']}")
            if "answer" in entry:
                st.caption(entry["answer"][:300] + ("…" if len(entry["answer"]) > 300 else ""))
            st.caption(
                f"Grounding: {entry['grounding'].verdict.value} "
                f"({entry['grounding'].confidence:.0%})"
            )
            st.divider()
