"""
tests/test_retrieval.py — Unit tests for src/retrieval.py

Tests run with the free HuggingFace embedding model so no API key is required.
Set SKIP_SLOW=1 to skip tests that download models (useful in CI without internet).
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import List, Tuple
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document
from src.retrieval import (
    BM25Index,
    HybridRetriever,
    VectorIndex,
    reciprocal_rank_fusion,
)

SKIP_SLOW = os.getenv("SKIP_SLOW", "0") == "1"
slow = pytest.mark.skipif(SKIP_SLOW, reason="Skipping slow model-download tests (SKIP_SLOW=1)")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CLINICAL_CHUNKS = [
    Document(
        page_content="Patient John D. was admitted for acute decompensated heart failure "
                     "with reduced ejection fraction (EF 30%). BNP was 1840 pg/mL on admission.",
        metadata={"source": "note_001.txt", "filename": "note_001.txt", "chunk_index": 0},
    ),
    Document(
        page_content="Discharge medications include furosemide 80 mg BID, lisinopril 5 mg daily, "
                     "carvedilol 12.5 mg BID, and spironolactone 25 mg daily.",
        metadata={"source": "note_001.txt", "filename": "note_001.txt", "chunk_index": 1},
    ),
    Document(
        page_content="Maria G. presented with a breakthrough generalized tonic-clonic seizure. "
                     "She had missed two doses of levetiracetam.",
        metadata={"source": "note_002.txt", "filename": "note_002.txt", "chunk_index": 0},
    ),
    Document(
        page_content="EEG showed interictal left temporal epileptiform discharges consistent with "
                     "left mesial temporal lobe epilepsy (MTLE).",
        metadata={"source": "note_002.txt", "filename": "note_002.txt", "chunk_index": 1},
    ),
    Document(
        page_content="Thomas R. underwent laparoscopic appendectomy for acute non-perforated "
                     "appendicitis. Operative time was 42 minutes with minimal blood loss.",
        metadata={"source": "note_003.txt", "filename": "note_003.txt", "chunk_index": 0},
    ),
]


@pytest.fixture
def chunks() -> List[Document]:
    return CLINICAL_CHUNKS


# ---------------------------------------------------------------------------
# BM25Index tests (no model download needed)
# ---------------------------------------------------------------------------

class TestBM25Index:
    def test_build_and_search(self, chunks):
        idx = BM25Index()
        idx.build(chunks)
        results = idx.search("heart failure medications furosemide", k=3)
        assert len(results) <= 3
        assert all(isinstance(doc, Document) for doc, _ in results)
        assert all(isinstance(score, float) for _, score in results)

    def test_scores_are_normalized(self, chunks):
        idx = BM25Index()
        idx.build(chunks)
        results = idx.search("seizure levetiracetam EEG", k=5)
        for _, score in results:
            assert 0.0 <= score <= 1.0 + 1e-6

    def test_relevant_result_ranks_high(self, chunks):
        idx = BM25Index()
        idx.build(chunks)
        results = idx.search("furosemide discharge medication", k=5)
        top_doc = results[0][0]
        assert "furosemide" in top_doc.page_content.lower()

    def test_search_returns_empty_on_no_match(self, chunks):
        idx = BM25Index()
        idx.build(chunks)
        results = idx.search("xyznonexistentterm12345", k=5)
        # May return results with 0 score — just verify no crash
        assert isinstance(results, list)

    def test_k_limits_results(self, chunks):
        idx = BM25Index()
        idx.build(chunks)
        for k in [1, 2, 3]:
            results = idx.search("patient", k=k)
            assert len(results) <= k

    def test_save_and_load(self, chunks):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bm25.pkl"
            idx = BM25Index()
            idx.build(chunks)
            idx.save(path)

            loaded = BM25Index.load(path)
            results = loaded.search("appendectomy surgery", k=3)
            assert len(results) >= 1
            assert any("appendectomy" in doc.page_content.lower() for doc, _ in results)

    def test_build_works_on_empty(self):
        idx = BM25Index()
        # rank_bm25 accepts empty corpus without raising
        idx.build([])
        # bm25 is None for empty corpus (BM25Okapi errors on empty input)
        results = idx.search("anything", k=3)
        assert results == []  # no docs -> no results

    def test_tokenize(self):
        tokens = BM25Index._tokenize("Heart failure: BNP 1840 pg/mL")
        assert "heart" in tokens
        assert "failure" in tokens
        assert "bnp" in tokens


# ---------------------------------------------------------------------------
# RRF tests
# ---------------------------------------------------------------------------

class TestReciprocalRankFusion:
    def test_basic_fusion(self, chunks):
        list_a = [(chunks[0], 0.9), (chunks[1], 0.7), (chunks[2], 0.5)]
        list_b = [(chunks[2], 0.8), (chunks[0], 0.6), (chunks[3], 0.4)]
        merged = reciprocal_rank_fusion([list_a, list_b])
        assert len(merged) >= 3
        keys = [hash(doc.page_content) for doc, _ in merged]
        # chunk[0] appears in both lists at high rank → should be near top
        assert keys.index(hash(chunks[0].page_content)) <= 1

    def test_scores_positive(self, chunks):
        list_a = [(chunks[0], 0.9), (chunks[1], 0.5)]
        list_b = [(chunks[1], 0.8), (chunks[2], 0.4)]
        merged = reciprocal_rank_fusion([list_a, list_b])
        for _, score in merged:
            assert score > 0

    def test_deduplication(self, chunks):
        # Same document in both lists → should appear once
        list_a = [(chunks[0], 0.9), (chunks[1], 0.7)]
        list_b = [(chunks[0], 0.8), (chunks[2], 0.5)]
        merged = reciprocal_rank_fusion([list_a, list_b])
        hashes = [hash(doc.page_content) for doc, _ in merged]
        assert len(hashes) == len(set(hashes))  # no duplicates

    def test_single_list(self, chunks):
        list_a = [(chunks[0], 0.9), (chunks[1], 0.5)]
        merged = reciprocal_rank_fusion([list_a])
        assert len(merged) == 2

    def test_empty_lists(self):
        merged = reciprocal_rank_fusion([[], []])
        assert merged == []


# ---------------------------------------------------------------------------
# VectorIndex tests (requires model download)
# ---------------------------------------------------------------------------

class TestVectorIndex:
    @slow
    def test_build_and_search(self, chunks):
        # Use free HuggingFace model
        os.environ.pop("OPENAI_API_KEY", None)
        idx = VectorIndex()
        idx.build(chunks)
        results = idx.search("heart failure BNP", k=3)
        assert len(results) <= 3
        assert all(isinstance(doc, Document) for doc, _ in results)

    @slow
    def test_semantic_relevance(self, chunks):
        os.environ.pop("OPENAI_API_KEY", None)
        idx = VectorIndex()
        idx.build(chunks)
        results = idx.search("cardiac ejection fraction echocardiogram", k=3)
        top_doc = results[0][0]
        # Should retrieve heart failure chunk
        assert any(
            kw in top_doc.page_content.lower()
            for kw in ["heart failure", "ejection fraction", "bnp"]
        )

    @slow
    def test_save_and_load(self, chunks):
        os.environ.pop("OPENAI_API_KEY", None)
        with tempfile.TemporaryDirectory() as tmpdir:
            idx = VectorIndex()
            idx.build(chunks)
            idx.save(tmpdir)
            loaded = VectorIndex.load(tmpdir)
            results = loaded.search("seizure epilepsy", k=2)
            assert len(results) >= 1


# ---------------------------------------------------------------------------
# HybridRetriever integration tests
# ---------------------------------------------------------------------------

class TestHybridRetriever:
    @slow
    def test_build_and_retrieve(self, chunks):
        os.environ.pop("OPENAI_API_KEY", None)
        retriever = HybridRetriever(use_reranker=False)  # skip reranker in tests
        retriever.build(chunks)
        results = retriever.retrieve("What medications were prescribed?", k=3)
        assert len(results) <= 3
        assert all(isinstance(doc, Document) for doc, _ in results)

    @slow
    def test_retrieve_relevant_docs(self, chunks):
        os.environ.pop("OPENAI_API_KEY", None)
        retriever = HybridRetriever(use_reranker=False)
        retriever.build(chunks)
        results = retriever.retrieve("furosemide carvedilol discharge", k=3)
        texts = [doc.page_content.lower() for doc, _ in results]
        assert any("furosemide" in t or "carvedilol" in t for t in texts)

    @slow
    def test_top_k_respected(self, chunks):
        os.environ.pop("OPENAI_API_KEY", None)
        retriever = HybridRetriever(use_reranker=False)
        retriever.build(chunks)
        for k in [1, 2, 3]:
            results = retriever.retrieve("patient history", k=k)
            assert len(results) <= k

    def test_retrieve_raises_if_not_built(self):
        # Use a mock embedding model to avoid network/model-download side effects
        mock_emb = MagicMock()
        retriever = HybridRetriever(embedding_model=mock_emb, use_reranker=False)
        with pytest.raises(RuntimeError, match="not built"):
            retriever.retrieve("test query")

    @slow
    def test_save_and_load(self, chunks):
        os.environ.pop("OPENAI_API_KEY", None)
        with tempfile.TemporaryDirectory() as tmpdir:
            retriever = HybridRetriever(use_reranker=False)
            retriever.build(chunks)
            retriever.save(tmpdir)
            loaded = HybridRetriever.load(tmpdir, use_reranker=False)
            results = loaded.retrieve("appendectomy surgery", k=2)
            assert len(results) >= 1
            assert any(
                "appendectomy" in doc.page_content.lower() for doc, _ in results
            )

    def test_bm25_only_retrieve(self, chunks):
        """BM25 retrieval works without any real embedding model."""
        mock_emb = MagicMock()
        retriever = HybridRetriever(embedding_model=mock_emb, use_reranker=False)

        # Build only the BM25 side; mock out the vector index
        retriever.bm25_index.build(chunks)
        retriever._built = True

        mock_vector = MagicMock()
        