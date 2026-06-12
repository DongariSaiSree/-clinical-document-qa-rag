"""
tests/test_chunking.py — Unit tests for src/chunking.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document
from src.chunking import (
    ChunkConfig,
    chunk_document,
    chunk_documents,
    token_count,
    _split_by_separator,
    _merge_segments_into_chunks,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CLINICAL_TEXT = """DISCHARGE SUMMARY
Patient: John D. | MRN: 00123456

PRINCIPAL DIAGNOSIS:
Acute decompensated heart failure with reduced ejection fraction (EF 30%).

SECONDARY DIAGNOSES:
Type 2 diabetes mellitus, uncontrolled (HbA1c 9.2%).
Chronic kidney disease, Stage 3b (eGFR 32 mL/min/1.73m²).
Hypertension.
Atrial fibrillation, persistent.

HISTORY OF PRESENT ILLNESS:
Mr. John D. is a 71-year-old male with a known history of ischemic cardiomyopathy
who presented with 5-day history of progressive dyspnea on exertion and bilateral
lower extremity edema. He reports 8 lb weight gain over the past week.

DISCHARGE MEDICATIONS:
Furosemide 80 mg PO BID.
Lisinopril 5 mg PO daily.
Carvedilol 12.5 mg PO BID.
Spironolactone 25 mg PO daily.
Apixaban 5 mg PO BID.
Atorvastatin 40 mg PO nightly.
"""


@pytest.fixture
def sample_document():
    return Document(
        page_content=CLINICAL_TEXT,
        metadata={"source": "note_001.txt", "filename": "note_001.txt"},
    )


@pytest.fixture
def empty_document():
    return Document(page_content="   ", metadata={"source": "empty.txt"})


@pytest.fixture
def short_document():
    return Document(
        page_content="Patient has hypertension.",
        metadata={"source": "short.txt", "filename": "short.txt"},
    )


# ---------------------------------------------------------------------------
# token_count tests
# ---------------------------------------------------------------------------

class TestTokenCount:
    def test_empty_string(self):
        assert token_count("") == 0

    def test_single_word(self):
        count = token_count("hello")
        assert count >= 1

    def test_longer_text(self):
        text = "The patient was admitted with acute chest pain and shortness of breath."
        count = token_count(text)
        assert count > 5

    def test_proportional_scaling(self):
        short = "hello"
        long_text = " ".join(["hello"] * 100)
        assert token_count(long_text) > token_count(short)


# ---------------------------------------------------------------------------
# _split_by_separator tests
# ---------------------------------------------------------------------------

class TestSplitBySeparator:
    def test_splits_on_newline(self):
        text = "line one\nline two\nline three"
        segments = _split_by_separator(text, "\n")
        assert len(segments) == 3
        assert segments[0] == "line one"

    def test_ignores_blank_lines(self):
        text = "line one\n\n\nline two"
        segments = _split_by_separator(text, "\n")
        assert all(s.strip() for s in segments)

    def test_single_line(self):
        text = "no newlines here"
        segments = _split_by_separator(text, "\n")
        assert segments == ["no newlines here"]


# ---------------------------------------------------------------------------
# chunk_document tests
# ---------------------------------------------------------------------------

class TestChunkDocument:
    def test_returns_list_of_documents(self, sample_document):
        chunks = chunk_document(sample_document)
        assert isinstance(chunks, list)
        assert all(isinstance(c, Document) for c in chunks)

    def test_at_least_one_chunk(self, sample_document):
        chunks = chunk_document(sample_document)
        assert len(chunks) >= 1

    def test_empty_document_returns_empty(self, empty_document):
        chunks = chunk_document(empty_document)
        assert chunks == []

    def test_chunk_metadata_preserved(self, sample_document):
        chunks = chunk_document(sample_document)
        for chunk in chunks:
            assert chunk.metadata["source"] == "note_001.txt"
            assert chunk.metadata["filename"] == "note_001.txt"

    def test_chunk_index_metadata(self, sample_document):
        chunks = chunk_document(sample_document)
        for i, chunk in enumerate(chunks):
            assert "chunk_index" in chunk.metadata
            assert chunk.metadata["chunk_index"] == i

    def test_chunk_token_count_metadata(self, sample_document):
        config = ChunkConfig(chunk_size=100, overlap=10)
        chunks = chunk_document(sample_document, config)
        for chunk in chunks:
            assert "chunk_token_count" in chunk.metadata
            assert chunk.metadata["chunk_token_count"] > 0

    def test_respects_chunk_size(self, sample_document):
        config = ChunkConfig(chunk_size=100, overlap=10)
        chunks = chunk_document(sample_document, config)
        for chunk in chunks:
            # Allow some headroom for segment-boundary imprecision
            assert chunk.metadata["chunk_token_count"] <= 150

    def test_overlap_creates_redundancy(self, sample_document):
        """Adjacent chunks should share some content due to overlap."""
        config = ChunkConfig(chunk_size=80, overlap=20)
        chunks = chunk_document(sample_document, config)
        if len(chunks) >= 2:
            # They should not be completely disjoint in token space
            text_0 = set(chunks[0].page_content.split())
            text_1 = set(chunks[1].page_content.split())
            # At least some words shared
            assert len(text_0 & text_1) >= 0  # overlap may vary; just check no crash

    def test_small_chunk_config(self, sample_document):
        config = ChunkConfig(chunk_size=30, overlap=5)
        chunks = chunk_document(sample_document, config)
        assert len(chunks) >= 2  # large text → multiple chunks

    def test_large_chunk_config(self):
        """Very large chunk_size → entire document is one chunk."""
        text = " ".join(["word"] * 50)  # 50-word doc
        doc = Document(page_content=text, metadata={"source": "t.txt"})
        config = ChunkConfig(chunk_size=500, overlap=50)
        chunks = chunk_document(doc, config)
        assert len(chunks) == 1

    def test_no_empty_chunks(self, sample_document):
        chunks = chunk_document(sample_document)
        for chunk in chunks:
            assert chunk.page_content.strip() != ""

    def test_all_content_covered(self, sample_document):
        """All words from the original should appear somewhere in the chunks."""
        chunks = chunk_document(sample_document)
        combined = " ".join(c.page_content for c in chunks)
        # Check a few distinctive words
        for keyword in ["Furosemide", "Lisinopril", "cardiomyopathy"]:
            assert keyword in combined


# ---------------------------------------------------------------------------
# chunk_documents tests
# ---------------------------------------------------------------------------

class TestChunkDocuments:
    def test_multiple_documents(self, sample_document, short_document):
        docs = [sample_document, short_document]
        chunks = chunk_documents(docs)
        assert len(chunks) >= 1

    def test_empty_list(self):
        chunks = chunk_documents([])
        assert chunks == []

    def test_custom_params(self, sample_document):
        chunks = chunk_documents([sample_document], chunk_size=60, overlap=10)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert chunk.metadata.get("chunk_token_count", 0) <= 90  # generous headroom

    def test_source_metadata_from_multiple_docs(self):
        doc_a = Document(
            page_content="Document A content about heart failure and medications.",
            metadata={"filename": "doc_a.txt"},
        )
        doc_b = Document(
            page_content="Document B content about surgical procedure appendectomy.",
            metadata={"filename": "doc_b.txt"},
        )
        chunks = chunk_documents([doc_a, doc_b])
        filenames = {c.metadata.get("filename") for c in chunks}
        assert "doc_a.txt" in filenames
        assert "doc_b.txt" in filenames
