"""
ingestion.py — Document loading for clinical PDFs and text files.

Supports:
  - Plain text (.txt)
  - PDF files (.pdf) via PyMuPDF (fitz) or pdfplumber
  - Directories of documents

Returns a list of LangChain Document objects with metadata.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def _load_text_file(path: Path) -> Document:
    """Load a single .txt file into a Document."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return Document(
        page_content=text,
        metadata={
            "source": str(path),
            "filename": path.name,
            "filetype": "text",
        },
    )


def _load_pdf_file(path: Path) -> List[Document]:
    """
    Load a PDF file, one Document per page.
    Falls back gracefully if PyMuPDF is unavailable.
    """
    try:
        import fitz  # PyMuPDF

        docs: List[Document] = []
        with fitz.open(str(path)) as pdf:
            for page_num, page in enumerate(pdf, start=1):
                text = page.get_text("text")
                if text.strip():
                    docs.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": str(path),
                                "filename": path.name,
                                "filetype": "pdf",
                                "page": page_num,
                                "total_pages": pdf.page_count,
                            },
                        )
                    )
        return docs
    except ImportError:
        logger.warning("PyMuPDF not available; trying pdfplumber.")
        try:
            import pdfplumber

            docs = []
            with pdfplumber.open(str(path)) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        docs.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": str(path),
                                    "filename": path.name,
                                    "filetype": "pdf",
                                    "page": page_num,
                                    "total_pages": len(pdf.pages),
                                },
                            )
                        )
            return docs
        except ImportError:
            raise RuntimeError(
                "No PDF library found. Install PyMuPDF: pip install pymupdf"
            )


def load_documents(paths: List[str | Path]) -> List[Document]:
    """
    Load documents from a list of file paths or directories.

    Args:
        paths: List of file paths (.txt, .pdf) or directory paths.

    Returns:
        Flat list of LangChain Document objects.
    """
    docs: List[Document] = []

    for raw_path in paths:
        p = Path(raw_path)

        if p.is_dir():
            # Recursively collect supported files
            for child in sorted(p.rglob("*")):
                if child.suffix.lower() in {".txt", ".pdf"}:
                    docs.extend(load_documents([child]))

        elif p.suffix.lower() == ".txt":
            try:
                docs.append(_load_text_file(p))
                logger.info("Loaded text file: %s", p.name)
            except Exception as exc:
                logger.error("Failed to load %s: %s", p, exc)

        elif p.suffix.lower() == ".pdf":
            try:
                pdf_docs = _load_pdf_file(p)
                docs.extend(pdf_docs)
                logger.info(
                    "Loaded PDF %s (%d pages)", p.name, len(pdf_docs)
                )
            except Exception as exc:
                logger.error("Failed to load PDF %s: %s", p, exc)

        else:
            logger.warning("Unsupported file type: %s (skipping)", p.suffix)

    logger.info("Total documents loaded: %d", len(docs))
    return docs


def load_uploaded_files(file_objects) -> List[Document]:
    """
    Load documents from Streamlit UploadedFile objects.

    Args:
        file_objects: List of st.UploadedFile from Streamlit's file_uploader.

    Returns:
        List of LangChain Documents.
    """
    import tempfile

    docs: List[Document] = []

    for uploaded in file_objects:
        suffix = Path(uploaded.name).suffix.lower()
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix
        ) as tmp:
            tmp.write(uploaded.read())
            tmp_path = Path(tmp.name)

        try:
            loaded = load_documents([tmp_path])
            # Overwrite source metadata with original filename
            for doc in loaded:
                doc.metadata["source"] = uploaded.name
                doc.metadata["filename"] = uploaded.name
            docs.extend(loaded)
        finally:
            tmp_path.unlink(missing_ok=True)

    return docs
