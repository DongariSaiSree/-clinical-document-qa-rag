"""
generation.py — Answer generation using GPT-4o-mini with retrieved context.

Features:
  - Structured prompt: system role + context window + user question
  - Source citation: tracks which chunks were used
  - Token budgeting: truncates context to stay within model limits
  - Streaming support (optional)
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a clinical decision-support assistant. You answer questions about patients \
based ONLY on the clinical documents provided in the context below.

Rules:
1. Base your answer strictly on the provided context. Do not use prior medical knowledge to fill gaps.
2. If the answer is not in the context, say: "The provided documents do not contain enough information to answer this question."
3. Cite the source document (filename and chunk) when referencing specific information.
4. Use precise medical terminology but explain abbreviations on first use.
5. Never speculate about diagnoses, treatments, or prognoses not supported by the context.
"""

CONTEXT_TEMPLATE = """--- CONTEXT DOCUMENTS ---
{context}
--- END CONTEXT ---
"""

QUERY_TEMPLATE = """Question: {query}

Answer (based only on the context above):"""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class GenerationResult:
    """Encapsulates a generated answer with provenance."""
    answer: str
    sources: List[Dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def _build_context(
    retrieved: List[Tuple[Document, float]],
    max_tokens: int = 3000,
) -> Tuple[str, List[dict]]:
    """
    Build a context string from retrieved (doc, score) pairs.
    Truncates to stay within max_tokens.

    Returns:
        (context_string, list of source metadata dicts)
    """
    context_parts: List[str] = []
    sources: List[dict] = []
    token_count = 0

    for rank, (doc, score) in enumerate(retrieved, start=1):
        meta = doc.metadata
        header = (
            f"[Source {rank}: {meta.get('filename', 'unknown')} "
            f"| chunk {meta.get('chunk_index', '?')} "
            f"| relevance {score:.3f}]"
        )
        chunk_text = f"{header}\n{doc.page_content}\n"

        # Rough token estimate: 1 token ≈ 4 chars
        chunk_tokens = len(chunk_text) // 4
        if token_count + chunk_tokens > max_tokens:
            logger.debug("Context budget exhausted at chunk %d.", rank)
            break

        context_parts.append(chunk_text)
        token_count += chunk_tokens
        sources.append({
            "rank": rank,
            "filename": meta.get("filename", "unknown"),
            "source": meta.get("source", "unknown"),
            "chunk_index": meta.get("chunk_index"),
            "relevance_score": round(score, 4),
            "text_preview": doc.page_content[:200] + "…"
            if len(doc.page_content) > 200
            else doc.page_content,
        })

    return "\n".join(context_parts), sources


# ---------------------------------------------------------------------------
# LLM client
# ---------------------------------------------------------------------------

def _get_llm_client(model: str = "gpt-4o-mini"):
    """Return an OpenAI client. Raises if OPENAI_API_KEY is not set."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "OPENAI_API_KEY environment variable is not set. "
            "Export it or add it to a .env file."
        )
    from openai import OpenAI
    return OpenAI(api_key=api_key), model


# ---------------------------------------------------------------------------
# Main generation function
# ---------------------------------------------------------------------------

def generate_answer(
    query: str,
    retrieved: List[Tuple[Document, float]],
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_context_tokens: int = 3000,
    max_answer_tokens: int = 800,
) -> GenerationResult:
    """
    Generate a grounded answer from retrieved clinical chunks.

    Args:
        query:              User question.
        retrieved:          List of (Document, score) from HybridRetriever.
        model:              OpenAI model name.
        temperature:        Sampling temperature (0 = deterministic).
        max_context_tokens: Token budget for context (approximate).
        max_answer_tokens:  Max tokens in the generated answer.

    Returns:
        GenerationResult with answer text and source provenance.
    """
    if not retrieved:
        return GenerationResult(
            answer="No relevant documents were found to answer this question.",
            sources=[],
            model=model,
        )

    context_str, sources = _build_context(retrieved, max_tokens=max_context_tokens)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                CONTEXT_TEMPLATE.format(context=context_str)
                + QUERY_TEMPLATE.format(query=query)
            ),
        },
    ]

    client, model_name = _get_llm_client(model)

    logger.info("Calling %s with %d context sources…", model_name, len(sources))
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_answer_tokens,
    )

    answer_text = response.choices[0].message.content.strip()
    usage = response.usage

    return GenerationResult(
        answer=answer_text,
        sources=sources,
        prompt_tokens=usage.prompt_tokens if usage else 0,
        completion_tokens=usage.completion_tokens if usage else 0,
        model=model_name,
    )


def stream_answer(
    query: str,
    retrieved: List[Tuple[Document, float]],
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_context_tokens: int = 3000,
    max_answer_tokens: int = 800,
) -> Iterator[str]:
    """
    Streaming version of generate_answer.
    Yields text tokens as they arrive from the API.
    """
    if not retrieved:
        yield "No relevant documents were found to answer this question."
        return

    context_str, _ = _build_context(retrieved, max_tokens=max_context_tokens)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                CONTEXT_TEMPLATE.format(context=context_str)
                + QUERY_TEMPLATE.format(query=query)
            ),
        },
    ]

    client, model_name = _get_llm_client(model)

    with client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        max_tokens=max_answer_tokens,
        stream=True,
    ) as stream:
        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content
