"""
evaluation.py — Grounding check and hallucination detection for generated answers.

Methods implemented:
  1. Lexical overlap (fast, no API call) — checks if key noun phrases from the
     answer appear in the retrieved context.
  2. Semantic entailment (NLI-based) — uses a small HuggingFace NLI model to
     classify whether the context entails the answer.
  3. LLM self-check (OpenAI) — asks GPT-4o-mini to verify the answer against
     context (most accurate but costs tokens).

The module returns a GroundingResult with a verdict, confidence, and explanation.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

class Verdict(str, Enum):
    GROUNDED = "GROUNDED"           # Answer is supported by context
    PARTIALLY_GROUNDED = "PARTIAL"  # Some claims supported, others uncertain
    UNGROUNDED = "UNGROUNDED"       # Answer contains unsupported claims
    INSUFFICIENT_CONTEXT = "INSUFFICIENT_CONTEXT"  # Context too sparse to check


@dataclass
class GroundingResult:
    verdict: Verdict
    confidence: float          # 0.0 – 1.0
    explanation: str
    method: str                # "lexical", "nli", or "llm"
    flagged_phrases: List[str] = field(default_factory=list)  # unsupported claims

    @property
    def is_grounded(self) -> bool:
        return self.verdict in (Verdict.GROUNDED, Verdict.PARTIALLY_GROUNDED)

    @property
    def badge_color(self) -> str:
        """Streamlit badge color."""
        colors = {
            Verdict.GROUNDED: "green",
            Verdict.PARTIALLY_GROUNDED: "orange",
            Verdict.UNGROUNDED: "red",
            Verdict.INSUFFICIENT_CONTEXT: "gray",
        }
        return colors[self.verdict]


# ---------------------------------------------------------------------------
# Lexical overlap check (no dependencies beyond stdlib)
# ---------------------------------------------------------------------------

def _extract_noun_phrases(text: str) -> List[str]:
    """
    Simple heuristic: extract capitalized multi-word phrases and medical
    numeric patterns (e.g., "EF 30%", "BNP 1840 pg/mL").
    """
    # Capitalized phrases (2–4 words)
    cap_pattern = r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})\b"
    # Medical measurements: number + unit
    med_pattern = r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|mL|dL|mmHg|bpm|kg|%|mEq|pg|ng|IU|U)\b"

    phrases = re.findall(cap_pattern, text)
    measurements = re.findall(med_pattern, text, re.IGNORECASE)
    return list(set(phrases + measurements))


def lexical_grounding_check(
    answer: str,
    retrieved: List[Tuple[Document, float]],
    min_overlap_ratio: float = 0.5,
) -> GroundingResult:
    """
    Check grounding by measuring what fraction of extracted key phrases
    from the answer appear in the retrieved context.

    Args:
        answer:             Generated answer text.
        retrieved:          Retrieved (Document, score) pairs used for generation.
        min_overlap_ratio:  Threshold for GROUNDED verdict.

    Returns:
        GroundingResult
    """
    if not retrieved:
        return GroundingResult(
            verdict=Verdict.INSUFFICIENT_CONTEXT,
            confidence=0.0,
            explanation="No context was retrieved; cannot verify grounding.",
            method="lexical",
        )

    context_combined = " ".join(doc.page_content for doc, _ in retrieved).lower()

    phrases = _extract_noun_phrases(answer)
    if not phrases:
        return GroundingResult(
            verdict=Verdict.GROUNDED,
            confidence=0.7,
            explanation="No key noun phrases detected to verify (short or generic answer).",
            method="lexical",
        )

    found = [p for p in phrases if p.lower() in context_combined]
    missing = [p for p in phrases if p.lower() not in context_combined]
    overlap_ratio = len(found) / len(phrases)

    if overlap_ratio >= min_overlap_ratio:
        verdict = Verdict.GROUNDED
        confidence = min(0.95, 0.5 + overlap_ratio * 0.5)
    elif overlap_ratio >= 0.25:
        verdict = Verdict.PARTIALLY_GROUNDED
        confidence = 0.3 + overlap_ratio
    else:
        verdict = Verdict.UNGROUNDED
        confidence = max(0.05, 1.0 - overlap_ratio)

    explanation = (
        f"Lexical check: {len(found)}/{len(phrases)} key phrases found in context "
        f"(overlap ratio {overlap_ratio:.0%}). "
    )
    if missing:
        explanation += f"Phrases not found in context: {', '.join(missing[:5])}."

    return GroundingResult(
        verdict=verdict,
        confidence=round(confidence, 3),
        explanation=explanation,
        method="lexical",
        flagged_phrases=missing,
    )


# ---------------------------------------------------------------------------
# NLI-based grounding check (sentence-transformers)
# ---------------------------------------------------------------------------

def nli_grounding_check(
    answer: str,
    retrieved: List[Tuple[Document, float]],
    model_name: str = "cross-encoder/nli-MiniLM2-L6-H768",
    top_chunks: int = 3,
) -> GroundingResult:
    """
    Use a Natural Language Inference (NLI) cross-encoder to check whether
    the retrieved context entails the answer.

    The model classifies each (context_sentence, answer_sentence) pair as
    ENTAILMENT / NEUTRAL / CONTRADICTION.

    Falls back to lexical check if sentence-transformers is unavailable.
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        logger.warning("sentence-transformers unavailable; falling back to lexical check.")
        return lexical_grounding_check(answer, retrieved)

    if not retrieved:
        return GroundingResult(
            verdict=Verdict.INSUFFICIENT_CONTEXT,
            confidence=0.0,
            explanation="No context to check against.",
            method="nli",
        )

    # Take top chunks as premise
    context_text = " ".join(
        doc.page_content for doc, _ in retrieved[:top_chunks]
    )

    # Split answer into sentences
    answer_sentences = [s.strip() for s in re.split(r"[.!?]", answer) if len(s.strip()) > 20]
    if not answer_sentences:
        answer_sentences = [answer]

    model = CrossEncoder(model_name)
    label_map = {0: "contradiction", 1: "entailment", 2: "neutral"}

    entailed, contradicted, neutral = 0, 0, 0
    flagged: List[str] = []

    for sentence in answer_sentences:
        scores = model.predict([(context_text, sentence)])
        label_idx = int(scores.argmax()) if hasattr(scores, "argmax") else 1
        label = label_map.get(label_idx, "neutral")

        if label == "entailment":
            entailed += 1
        elif label == "contradiction":
            contradicted += 1
            flagged.append(sentence[:120])
        else:
            neutral += 1

    total = len(answer_sentences)
    entail_ratio = entailed / total
    contradict_ratio = contradicted / total

    if contradict_ratio > 0.2:
        verdict = Verdict.UNGROUNDED
        confidence = 0.5 + contradict_ratio * 0.5
    elif entail_ratio >= 0.6:
        verdict = Verdict.GROUNDED
        confidence = 0.5 + entail_ratio * 0.45
    else:
        verdict = Verdict.PARTIALLY_GROUNDED
        confidence = 0.4 + entail_ratio * 0.3

    explanation = (
        f"NLI check over {total} answer sentence(s): "
        f"{entailed} entailed, {neutral} neutral, {contradicted} contradicted."
    )

    return GroundingResult(
        verdict=verdict,
        confidence=round(confidence, 3),
        explanation=explanation,
        method="nli",
        flagged_phrases=flagged,
    )


# ---------------------------------------------------------------------------
# LLM self-check (OpenAI GPT-4o-mini)
# ---------------------------------------------------------------------------

LLM_CHECK_SYSTEM = """You are a medical quality-assurance auditor. \
Given a CONTEXT (excerpts from clinical documents) and an ANSWER generated from that context, \
determine whether the ANSWER is grounded in the CONTEXT.

Respond in this EXACT JSON format:
{
  "verdict": "GROUNDED" | "PARTIAL" | "UNGROUNDED",
  "confidence": <float 0-1>,
  "explanation": "<one sentence>",
  "flagged_phrases": ["<phrase1>", ...]
}

Rules:
- GROUNDED: all factual claims in the answer appear in the context.
- PARTIAL: most claims appear but 1-2 are uncertain or inferred.
- UNGROUNDED: the answer contains claims not supported by the context.
"""

LLM_CHECK_USER = """CONTEXT:
{context}

ANSWER:
{answer}

Evaluate grounding:"""


def llm_grounding_check(
    answer: str,
    retrieved: List[Tuple[Document, float]],
    model: str = "gpt-4o-mini",
    top_chunks: int = 4,
) -> GroundingResult:
    """
    Use GPT-4o-mini to verify whether the answer is supported by context.
    Most accurate but consumes API tokens. Falls back to lexical check on error.
    """
    import json
    import os

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        logger.warning("OPENAI_API_KEY not set; falling back to lexical grounding check.")
        return lexical_grounding_check(answer, retrieved)

    if not retrieved:
        return GroundingResult(
            verdict=Verdict.INSUFFICIENT_CONTEXT,
            confidence=0.0,
            explanation="No context retrieved.",
            method="llm",
        )

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)

        context_text = "\n\n".join(
            f"[Chunk {i+1}]: {doc.page_content}"
            for i, (doc, _) in enumerate(retrieved[:top_chunks])
        )

        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": LLM_CHECK_SYSTEM},
                {
                    "role": "user",
                    "content": LLM_CHECK_USER.format(
                        context=context_text, answer=answer
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=300,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content
        data = json.loads(raw)

        verdict_map = {
            "GROUNDED": Verdict.GROUNDED,
            "PARTIAL": Verdict.PARTIALLY_GROUNDED,
            "UNGROUNDED": Verdict.UNGROUNDED,
        }
        verdict = verdict_map.get(data.get("verdict", "PARTIAL"), Verdict.PARTIALLY_GROUNDED)

        return GroundingResult(
            verdict=verdict,
            confidence=float(data.get("confidence", 0.5)),
            explanation=data.get("explanation", ""),
            method="llm",
            flagged_phrases=data.get("flagged_phrases", []),
        )

    except Exception as exc:
        logger.error("LLM grounding check failed: %s — falling back to lexical.", exc)
        return lexical_grounding_check(answer, retrieved)


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------

def check_grounding(
    answer: str,
    retrieved: List[Tuple[Document, float]],
    method: str = "lexical",  # "lexical" | "nli" | "llm"
) -> GroundingResult:
    """
    Run grounding check using the specified method.

    Args:
        answer:    Generated answer string.
        retrieved: List of (Document, score) used for generation.
        method:    "lexical" (fast, no deps), "nli" (local model), "llm" (best, costs tokens).

    Returns:
        GroundingResult
    """
    if method == "nli":
        return nli_grounding_check(answer, retrieved)
    elif method == "llm":
        return llm_grounding_check(answer, retrieved)
    else:
        return lexical_grounding_check(answer, retrieved)
