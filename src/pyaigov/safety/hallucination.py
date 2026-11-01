"""Hallucination Detector — detects unsupported claims in AI responses.

Approach:
  - Splits both response and context into sentences.
  - Tokenizes each sentence into a set of meaningful tokens (lowercased,
    punctuation stripped, stopwords removed).
  - For each response sentence, computes token overlap ratio against the
    full context token set.
  - Sentences with overlap < ``overlap_threshold`` (default 0.30) are flagged
    as potentially unsupported.
  - Final hallucination score = fraction of flagged sentences.

Uses only Python stdlib; no third-party dependencies.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Any

# Common English stopwords to exclude from overlap computation
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "shall",
        "can",
        "need",
        "dare",
        "ought",
        "used",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "from",
        "up",
        "down",
        "out",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "and",
        "but",
        "or",
        "nor",
        "so",
        "yet",
        "both",
        "either",
        "neither",
        "not",
        "only",
        "own",
        "same",
        "than",
        "too",
        "very",
        "just",
        "that",
        "this",
        "these",
        "those",
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "what",
        "which",
        "who",
        "whom",
        "when",
        "where",
        "why",
        "how",
        "all",
        "each",
        "every",
        "more",
        "most",
        "no",
        "any",
        "such",
    }
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    """Tokenize *text* into a set of meaningful lowercase tokens."""
    tokens = _TOKEN_RE.findall(text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _split_sentences(text: str) -> list[str]:
    """Split *text* into sentences."""
    sentences = _SENTENCE_SPLIT_RE.split(text.strip())
    return [s.strip() for s in sentences if s.strip()]


@dataclass(frozen=True, slots=True)
class HallucinationResult:
    """Result of a hallucination detection check.

    Implements ``to_dict()`` and ``to_markdown()`` directly.
    """

    score: float
    unsupported_claims: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Return a Markdown summary of the hallucination check result."""
        lines: list[str] = [
            "## Hallucination Detection Result",
            "",
            f"- **Hallucination Score:** {self.score:.4f}",
            f"- **Unsupported Claims:** {len(self.unsupported_claims)}",
        ]
        if self.unsupported_claims:
            lines.append("")
            lines.append("### Potentially Unsupported Sentences")
            lines.append("")
            for i, claim in enumerate(self.unsupported_claims, 1):
                lines.append(f"{i}. {claim}")
        return "\n".join(lines)


class HallucinationDetector:
    """Detects potentially hallucinated (unsupported) claims in AI responses.

    Parameters
    ----------
    overlap_threshold:
        Minimum token overlap ratio for a sentence to be considered
        supported by the context. Sentences below this threshold are
        flagged. Default ``0.30``.
    min_tokens:
        Minimum number of meaningful tokens a sentence must have to be
        evaluated. Shorter sentences (e.g. "Yes." or "Sure.") are skipped.
        Default ``3``.
    """

    def __init__(
        self,
        overlap_threshold: float = 0.30,
        min_tokens: int = 3,
    ) -> None:
        self._overlap_threshold = overlap_threshold
        self._min_tokens = min_tokens

    def check(self, response: str, context: str) -> HallucinationResult:
        """Check *response* for claims not supported by *context*."""
        context_tokens = _tokenize(context)
        response_sentences = _split_sentences(response)

        unsupported: list[str] = []
        evaluated = 0

        for sentence in response_sentences:
            sentence_tokens = _tokenize(sentence)
            if len(sentence_tokens) < self._min_tokens:
                continue
            evaluated += 1

            if not context_tokens:
                # No context at all — every sentence is unsupported
                unsupported.append(sentence)
                continue

            overlap = len(sentence_tokens & context_tokens)
            ratio = overlap / len(sentence_tokens)
            if ratio < self._overlap_threshold:
                unsupported.append(sentence)

        score = 0.0 if evaluated == 0 else len(unsupported) / evaluated

        return HallucinationResult(
            score=score,
            unsupported_claims=unsupported,
        )
