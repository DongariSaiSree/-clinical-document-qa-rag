"""
retrieval.py — Hybrid retrieval: FAISS (semantic) + BM25 (keyword) with cross-encoder reranking.

Architecture:
  1. VectorIndex  — wraps FAISS + OpenAI / HuggingFace embeddings
  2. BM25Index    — wraps rank_bm25 for sparse keyword retrieval
  3. HybridRetriever — merges both result sets (RRF fusion), then optionally
                       reranks with a cross-encoder (sentence-transformers)

Embedding backends (auto-selected):
  - OpenAI text-embedding-3-small  (when OPENAI_API_KEY is set)
  - sentence-transformers/all-MiniLM-L6-v2  (free, local fallback)
"""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------

def _get_embedding_model(model_name: Optional[str] = None):
    """Return a LangChain Embeddings object. Prefers OpenAI if key present."""
    if os.getenv("OPENAI_API_KEY") and model_name != "huggingface":
        from langchain_openai import OpenAIEmbeddings
        m = model_name or "text-embedding-3-small"
        logger.info("Using OpenAI embeddings: %s", m)
        return OpenAIEmbeddings(model=m)
    else:
        from langchain_huggingface import HuggingFaceEmbeddings
        m = model_name or "sentence-transformers/all-MiniLM-L6-v2"
        logger.info("Using HuggingFace embeddings: %s", m)
        return HuggingFaceEmbeddings(model_name=m)


# ---------------------------------------------------------------------------
# FAISS vector index
# ---------------------------------------------------------------------------

class VectorIndex:
    """Wraps a FAISS index with embedding model and chunk metadata."""

    def __init__(self, embedding_model=None):
        self.embeddings = embedding_model or _get_embedding_model()
        self._vectorstore = None
        self.documents: List[Document] = []

    def build(self, chunks: List[Document]) -> "VectorIndex":
        from langchain_community.vectorstores import FAISS
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")
        logger.info("Building FAISS index from %d chunks...", len(chunks))
        self._vectorstore = FAISS.from_documents(chunks, self.embeddings)
        self.documents = chunks
        logger.info("FAISS index built.")
        return self

    def search(self, query: str, k: int = 10) -> List[Tuple[Document, float]]:
        if self._vectorstore is None:
            raise RuntimeError("Index not built. Call build() first.")
        return self._vectorstore.similarity_search_with_relevance_scores(query, k=k)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._vectorstore.save_local(str(directory / "faiss_index"))
        with open(directory / "faiss_docs.pkl", "wb") as f:
            pickle.dump(self.documents, f)
        logger.info("FAISS index saved to %s", directory)

    @classmethod
    def load(cls, directory: str | Path, embedding_model=None) -> "VectorIndex":
        from langchain_community.vectorstores import FAISS
        directory = Path(directory)
        embeddings = embedding_model or _get_embedding_model()
        instance = cls(embedding_model=embeddings)
        instance._vectorstore = FAISS.load_local(
            str(directory / "faiss_index"),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        with open(directory / "faiss_docs.pkl", "rb") as f:
            instance.documents = pickle.load(f)
        logger.info("FAISS index loaded from %s", directory)
        return instance


# ---------------------------------------------------------------------------
# BM25 keyword index
# ---------------------------------------------------------------------------

class BM25Index:
    """Sparse BM25 retrieval using rank_bm25."""

    def __init__(self):
        self.bm25 = None
        self.documents: List[Document] = []
        self._tokenized: List[List[str]] = []

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        import re
        return re.findall(r"\b\w+\b", text.lower())

    def build(self, chunks: List[Document]) -> "BM25Index":
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            raise RuntimeError("rank_bm25 not installed. Run: pip install rank-bm25")

        self.documents = chunks
        if not chunks:
            # BM25Okapi raises ZeroDivisionError on empty corpus; skip instantiation
            self._tokenized = []
            self.bm25 = None
            logger.info("BM25 index built from empty corpus (no-op).")
            return self

        self._tokenized = [self._tokenize(d.page_content) for d in chunks]
        self.bm25 = BM25Okapi(self._tokenized)
        logger.info("BM25 index built from %d chunks.", len(chunks))
        return self

    def search(self, query: str, k: int = 10) -> List[Tuple[Document, float]]:
        if self.bm25 is None:
            # Not built or empty corpus
            return []
        if not self.documents:
            return []

        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:k]

        max_score = float(scores[top_indices[0]]) if len(top_indices) > 0 else 1.0
        results = []
        for idx in top_indices:
            doc = self.documents[idx]
            norm_score = float(scores[idx]) / (max_score + 1e-9)
            results.append((doc, norm_score))
        return results

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "docs": self.documents,
                         "tokenized": self._tokenized}, f)

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        instance = cls()
        with open(path, "rb") as f:
            data = pickle.load(f)
        instance.bm25 = data["bm25"]
        instance.documents = data["docs"]
        instance._tokenized = data["tokenized"]
        return instance


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    result_lists: List[List[Tuple[Document, float]]],
    k: int = 60,
) -> List[Tuple[Document, float]]:
    """Merge ranked result lists using RRF. Returns de-duplicated list sorted by score."""
    rrf_scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}

    for results in result_lists:
        for rank, (doc, _) in enumerate(results, start=1):
            key = str(hash(doc.page_content))
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k + rank)
            doc_map[key] = doc

    merged = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [(doc_map[key], score) for key, score in merged]


# ---------------------------------------------------------------------------
# Cross-encoder reranker
# ---------------------------------------------------------------------------

class CrossEncoderReranker:
    """Reranks candidates using a cross-encoder model."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)
            self.available = True
            logger.info("Cross-encoder loaded: %s", model_name)
        except ImportError:
            logger.warning("sentence-transformers not installed; reranking disabled.")
            self.model = None
            self.available = False

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: int = 5,
    ) -> List[Tuple[Document, float]]:
        if not self.available or not candidates:
            return candidates[:top_k]
        pairs = [(query, doc.page_content) for doc, _ in candidates]
        scores = self.model.predict(pairs)
        scored = sorted(
            zip([doc for doc, _ in candidates], scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return scored[:top_k]


# ---------------------------------------------------------------------------
# Hybrid Retriever
# ---------------------------------------------------------------------------

class HybridRetriever:
    """
    Combines FAISS (dense) + BM25 (sparse) retrieval with RRF fusion
    and optional cross-encoder reranking.
    """

    def __init__(
        self,
        embedding_model=None,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        use_reranker: bool = True,
    ):
        self.vector_index = VectorIndex(embedding_model=embedding_model)
        self.bm25_index = BM25Index()
        self.reranker = CrossEncoderReranker(reranker_model) if use_reranker else None
        self._built = False

    def build(self, chunks: List[Document]) -> "HybridRetriever":
        self.vector_index.build(chunks)
        self.bm25_index.build(chunks)
        self._built = True
        return self

    def retrieve(
        self,
        query: str,
        k: int = 5,
        fetch_k: int = 20,
        semantic_weight: float = 0.6,
        keyword_weight: float = 0.4,
    ) -> List[Tuple[Document, float]]:
        if not self._built:
            raise RuntimeError("Retriever not built. Call build() first.")

        semantic_results = self.vector_index.search(query, k=fetch_k)
        keyword_results = self.bm25_index.search(query, k=fetch_k)

        fused = reciprocal_rank_fusion([semantic_results, keyword_results])

        if self.reranker and self.reranker.available:
            return self.reranker.rerank(query, fused, top_k=k)
        return fused[:k]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.vector_index.save(directory)
        self.bm25_index.save(directory / "bm25_index.pkl")
        logger.info("HybridRetriever saved to %s", directory)

    @classmethod
    def load(
        cls,
        directory: str | Path,
        embedding_model=None,
        use_reranker: bool = True,
    ) -> "HybridRetriever":
        directory = Path(directory)
        instance = cls(embedding_model=embedding_model, use_reranker=use_reranker)
        instance.vector_index = VectorIndex.load(directory, embedding_model)
        instance.bm25_index = BM25Index.load(directory / "bm25_index.pkl")
        instance._built = True
        logger.info("HybridRetriever loaded from %s", directory)
        return instance
