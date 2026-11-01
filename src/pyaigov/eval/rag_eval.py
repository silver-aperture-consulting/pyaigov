"""RAG evaluator — pure-Python token-overlap approach, no ML dependencies."""
from __future__ import annotations

import dataclasses
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _token_overlap(a: str, b: str) -> float:
    """Fraction of tokens in *a* that also appear in *b* (recall-style)."""
    a_tokens = Counter(_tokenize(a))
    b_tokens = Counter(_tokenize(b))
    overlap = sum((a_tokens & b_tokens).values())
    total_a = sum(a_tokens.values())
    return overlap / total_a if total_a else 0.0


def _split_sentences(text: str) -> list[str]:
    """Naive sentence splitter (handles . ! ?)."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


@dataclass(frozen=True, slots=True)
class RagEvalResult:
    """Result of a RAG evaluation."""

    faithfulness: float
    relevance: float
    context_precision: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        return (
            "## RAG Evaluation Result\n\n"
            f"- **Faithfulness:** {self.faithfulness:.4f}\n"
            f"- **Relevance:** {self.relevance:.4f}\n"
            f"- **Context Precision:** {self.context_precision:.4f}"
        )


class RagEvaluator:
    """Evaluates RAG pipeline outputs using pure-Python token overlap.

    Metrics
    -------
    faithfulness
        Fraction of answer sentences that are supported by at least one
        context chunk (token overlap > 50%).
    relevance
        Fraction of context chunks that are relevant to the question
        (token overlap > 0%).
    context_precision
        A rank-aware measure: the fraction of relevant contexts that appear
        before the first irrelevant one (AP-style, simplified).
    """

    _FAITHFULNESS_THRESHOLD = 0.5

    def evaluate(
        self,
        question: str,
        answer: str,
        contexts: list[str],
    ) -> RagEvalResult:
        """Evaluate a RAG response.

        Args:
            question: The user's question.
            answer: The generated answer.
            contexts: Retrieved context chunks.

        Returns:
            RagEvalResult with faithfulness, relevance, context_precision.
        """
        faithfulness = self._faithfulness(answer, contexts)
        relevance = self._relevance(question, contexts)
        context_precision = self._context_precision(question, contexts)

        return RagEvalResult(
            faithfulness=round(faithfulness, 4),
            relevance=round(relevance, 4),
            context_precision=round(context_precision, 4),
        )

    def _faithfulness(self, answer: str, contexts: list[str]) -> float:
        """Fraction of answer sentences grounded in any context."""
        sentences = _split_sentences(answer)
        if not sentences or not contexts:
            return 0.0

        combined_context = " ".join(contexts)
        supported = sum(
            1
            for s in sentences
            if _token_overlap(s, combined_context) > self._FAITHFULNESS_THRESHOLD
        )
        return supported / len(sentences)

    def _relevance(self, question: str, contexts: list[str]) -> float:
        """Fraction of context chunks relevant to the question."""
        if not contexts:
            return 0.0
        relevant = sum(1 for c in contexts if _token_overlap(question, c) > 0.0)
        return relevant / len(contexts)

    def _context_precision(self, question: str, contexts: list[str]) -> float:
        """Average precision (simplified) of relevant contexts."""
        if not contexts:
            return 0.0

        is_relevant = [_token_overlap(question, c) > 0.0 for c in contexts]
        if not any(is_relevant):
            return 0.0

        # Simplified: fraction of relevant contexts that appear before the
        # first irrelevant one.
        hits = 0
        for rel in is_relevant:
            if rel:
                hits += 1
            else:
                break
        total_relevant = sum(is_relevant)
        return hits / total_relevant if total_relevant else 0.0
