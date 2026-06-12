"""
chunking.py -- Overlapping token-based document chunking.

Strategy:
  - Uses tiktoken (cl100k_base) to count tokens accurately for OpenAI models.
  - Falls back to whitespace-split word count if tiktoken is unavailable.
  - Default: 500 token chunks with 50 token overlap.
  - Preserves source metadata from parent Documents.
  - Attaches chunk index to metadata.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Token counting helpers
# ---------------------------------------------------------------------------

def _build_tokenizer():
    """Return a tiktoken encoder, or None if unavailable or network-blocked."""
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except ImportError:
        logger.warning("tiktoken not installed; falling back to whitespace token count.")
        return None
    except Exception as exc:
        logger.warning("tiktoken encoding unavailable (%s); falling back to whitespace token count.", exc)
        return None


_TOKENIZER_CACHE = {"value": "unset"}


def _get_tokenizer():
    if _TOKENIZER_CACHE["value"] == "unset":
        _TOKENIZER_CACHE["value"] = _build_tokenizer()
    return _TOKENIZER_CACHE["value"]


def token_count(text: str) -> int:
    """Return approximate token count for text."""
    enc = _get_tokenizer()
    if enc is not None:
        return len(enc.encode(text))
    # Fallback: whitespace split
    return len(text.split())


# ---------------------------------------------------------------------------
# Core chunking logic
# ---------------------------------------------------------------------------

@dataclass
class ChunkConfig:
    """Configuration for the sliding-window chunker."""
    chunk_size: int = 500
    overlap: int = 50
    min_chunk_tokens: int = 5
    separator: str = "\n"


def _split_by_separator(text: str, separator: str) -> List[str]:
    """Split text on separator, keeping non-empty segments."""
    return [p for p in text.split(separator) if p.strip()]


def _merge_segments_into_chunks(segments: List[str], config: ChunkConfig) -> List[str]:
    """
    Greedy merge of segments into fixed-size chunks with overlap.
    """
    chunks: List[str] = []
    current_text_parts: List[str] = []

    for seg in segments:
        seg_tokens = token_count(seg)

        # Single segment larger than chunk_size -- hard-split word by word
        if seg_tokens > config.chunk_size:
            if current_text_parts:
                chunks.append(config.separator.join(current_text_parts))
                current_text_parts = []

            words = seg.split()
            buf: List[str] = []
            buf_tokens = 0
            for word in words:
                w_tok = token_count(word)
                if buf_tokens + w_tok > config.chunk_size and buf:
                    chunks.append(" ".join(buf))
                    overlap_buf: List[str] = []
                    overlap_tok = 0
                    for w in reversed(buf):
                        wt = token_count(w)
                        if overlap_tok + wt <= config.overlap:
                            overlap_buf.insert(0, w)
                            overlap_tok += wt
                        else:
                            break
                    buf = overlap_buf
                    buf_tokens = overlap_tok
                buf.append(word)
                buf_tokens += w_tok
            if buf:
                current_text_parts = buf
            continue

        accumulated = token_count(config.separator.join(current_text_parts)) if current_text_parts else 0

        if accumulated + seg_tokens > config.chunk_size and current_text_parts:
            chunks.append(config.separator.join(current_text_parts))
            overlap_parts: List[str] = []
            overlap_tok = 0
            for part in reversed(current_text_parts):
                pt = token_count(part)
                if overlap_tok + pt <= config.overlap:
                    overlap_parts.insert(0, part)
                    overlap_tok += pt
                else:
                    break
            current_text_parts = overlap_parts

        current_text_parts.append(seg)

    if current_text_parts:
        chunks.append(config.separator.join(current_text_parts))

    return chunks


def chunk_document(doc: Document, config: Optional[ChunkConfig] = None) -> List[Document]:
    """
    Split a single Document into overlapping chunks.

    Args:
        doc:    Source LangChain Document.
        config: Chunking configuration (default 500 tokens / 50 overlap).

    Returns:
        List of Documents with updated metadata including chunk_index.
    """
    if config is None:
        config = ChunkConfig()

    text = doc.page_content.strip()
    if not text:
        return []

    segments = _split_by_separator(text, config.separator)
    raw_chunks = _merge_segments_into_chunks(segments, config)

    result: List[Document] = []
    for idx, chunk_text in enumerate(raw_chunks):
        tok = token_count(chunk_text)
        if tok < config.min_chunk_tokens:
            logger.debug("Dropping short chunk (%d tokens)", tok)
            continue
        metadata = {
            **doc.metadata,
            "chunk_index": idx,
            "chunk_token_count": tok,
            "total_chunks": len(raw_chunks),
        }
        result.append(Document(page_content=chunk_text, metadata=metadata))

    logger.debug("Document '%s' -> %d chunks", doc.metadata.get("filename", "unknown"), len(result))
    return result


def chunk_documents(
    docs: List[Document],
    chunk_size: int = 500,
    overlap: int = 50,
) -> List[Document]:
    """
    Chunk a list of Documents.

    Args:
        docs:       List of source Documents.
        chunk_size: Tokens per chunk.
        overlap:    Overlap tokens between adjacent chunks.

    Returns:
        Flat list of chunked Documents.
    """
    config = ChunkConfig(chunk_size=chunk_size, overlap=overlap)
    all_chunks: List[Document] = []

    for doc in docs:
        chunks = chunk_document(doc, config)
        all_chunks.extend(chunks)

    logger.info(
        "Chunked %d documents -> %d chunks (size=%d, overlap=%d)",
        len(docs), len(all_chunks), chunk_size, overlap,
    )
    return all_chunks
