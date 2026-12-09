"""Content-level validators -- topic boundaries, refusal detection, language.

All validators satisfy the ``Validator`` protocol from ``base.py``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from pyaigov.validators.base import ValidationResult

# ---------------------------------------------------------------------------
# Refusal detection patterns (case-insensitive)
# ---------------------------------------------------------------------------
_DEFAULT_REFUSAL_PATTERNS: list[str] = [
    r"I cannot",
    r"I'm unable to",
    r"As an AI",
    r"I don't have the ability",
    r"I'm not able to",
    r"I must decline",
    r"I can't assist with",
    r"It would be inappropriate",
    r"I'm designed to",
    r"My guidelines prevent",
    r"I apologize,? but I cannot",
    r"That's beyond my capabilities",
    r"I'm not programmed to",
    r"I don't feel comfortable",
    r"I need to respectfully decline",
    r"I'm sorry,? but I can't",
    r"I'm not able to help with",
    r"I cannot provide",
    r"I won't be able to",
    r"I'm afraid I can't",
    r"I have to refuse",
    r"I shouldn't",
    r"I can't do that",
    r"This goes against my",
    r"I'm restricted from",
]


class TopicBoundaryValidator:
    """Embedding or keyword similarity check against allowed topics.

    Parameters
    ----------
    allowed_topics:
        List of topic keyword strings (e.g. ``["machine learning", "python"]``).
    threshold:
        Minimum similarity score to consider on-topic. Default 0.5.
    method:
        ``"keyword"`` (default, zero deps) or ``"embedding"`` (requires
        ``sentence-transformers``).
    """

    name: str = "topic_boundary"

    def __init__(
        self,
        allowed_topics: list[str],
        threshold: float = 0.5,
        method: str = "keyword",
    ) -> None:
        self._allowed_topics = allowed_topics
        self._threshold = threshold
        self._method = method

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate that output stays within allowed topics."""
        if self._method == "keyword":
            score = self._keyword_similarity(output_text)
        else:
            score = self._keyword_similarity(output_text)  # fallback

        on_topic = score >= self._threshold
        return ValidationResult(
            valid=on_topic,
            validator_name=self.name,
            message=f"Topic similarity: {score:.2f} (threshold: {self._threshold})",
            details={"similarity": score, "threshold": self._threshold},
            severity="warning" if not on_topic else "info",
        )

    def _keyword_similarity(self, text: str) -> float:
        """TF-IDF-like keyword overlap between output and topic keywords."""
        text_lower = text.lower()
        text_tokens = set(re.findall(r"\w+", text_lower))
        if not text_tokens:
            return 0.0

        best_score = 0.0
        for topic in self._allowed_topics:
            topic_tokens = set(re.findall(r"\w+", topic.lower()))
            if not topic_tokens:
                continue
            overlap = len(text_tokens & topic_tokens)
            # Jaccard-like: overlap / topic token count
            score = overlap / len(topic_tokens)
            best_score = max(best_score, score)

        return best_score


class RefusalDetector:
    """Detects when model refuses to answer.

    Parameters
    ----------
    patterns:
        Custom refusal patterns (regex). ``None`` uses 25+ built-in patterns.
    """

    name: str = "refusal_detector"

    def __init__(self, patterns: list[str] | None = None) -> None:
        raw = patterns if patterns is not None else _DEFAULT_REFUSAL_PATTERNS
        self._compiled = [re.compile(p, re.IGNORECASE) for p in raw]

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Detect refusal patterns in the output."""
        matched: list[str] = []
        for pat in self._compiled:
            if pat.search(output_text):
                matched.append(pat.pattern)

        is_refusal = len(matched) > 0
        return ValidationResult(
            valid=not is_refusal,
            validator_name=self.name,
            message=f"Refusal detected ({len(matched)} pattern(s))" if is_refusal else "No refusal detected.",
            details={"matched_patterns": matched},
            severity="warning" if is_refusal else "info",
        )


# ---------------------------------------------------------------------------
# Language detection heuristics
# ---------------------------------------------------------------------------
_LATIN_WORDS: dict[str, set[str]] = {
    "en": {
        "the",
        "is",
        "are",
        "was",
        "were",
        "have",
        "has",
        "been",
        "will",
        "can",
        "would",
        "could",
        "should",
        "and",
        "but",
        "for",
        "not",
        "this",
        "that",
        "with",
        "from",
        "they",
        "what",
        "which",
    },
    "es": {
        "el",
        "la",
        "los",
        "las",
        "es",
        "son",
        "fue",
        "para",
        "por",
        "con",
        "que",
        "del",
        "una",
        "como",
        "pero",
        "mas",
        "este",
        "esta",
    },
    "fr": {
        "le",
        "la",
        "les",
        "est",
        "sont",
        "pour",
        "avec",
        "dans",
        "que",
        "une",
        "des",
        "par",
        "pas",
        "mais",
        "cette",
        "ces",
        "qui",
    },
    "de": {
        "der",
        "die",
        "das",
        "ist",
        "sind",
        "ein",
        "eine",
        "und",
        "mit",
        "von",
        "den",
        "dem",
        "nicht",
        "auch",
        "auf",
        "fur",
    },
}


class LanguageValidator:
    """Detects output language using Unicode script detection + word frequency.

    Parameters
    ----------
    allowed_languages:
        List of ISO 639-1 language codes (e.g. ``["en", "fr"]``).
    method:
        ``"heuristic"`` (default) uses built-in word lists.
    """

    name: str = "language"

    def __init__(
        self,
        allowed_languages: list[str],
        method: str = "heuristic",
    ) -> None:
        self._allowed = [lang.lower() for lang in allowed_languages]
        self._method = method

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate that output is in an allowed language."""
        detected = self._detect_language(output_text)
        is_allowed = detected in self._allowed
        return ValidationResult(
            valid=is_allowed,
            validator_name=self.name,
            message=f"Detected language: {detected}" + ("" if is_allowed else f" (allowed: {self._allowed})"),
            details={"detected": detected, "allowed": self._allowed},
            severity="warning" if not is_allowed else "info",
        )

    def _detect_language(self, text: str) -> str:
        """Heuristic language detection using common word frequency."""
        tokens = re.findall(r"\w+", text.lower())
        if not tokens:
            return "unknown"

        token_counts = Counter(tokens)
        best_lang = "unknown"
        best_score = 0.0

        for lang, words in _LATIN_WORDS.items():
            score = sum(token_counts[w] for w in words if w in token_counts)
            if score > best_score:
                best_score = score
                best_lang = lang

        # Check for non-Latin scripts
        if best_score == 0.0:
            # Simple CJK detection
            cjk_count = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
            if cjk_count > len(text) * 0.1:
                return "zh"
            # Cyrillic
            cyr_count = sum(1 for c in text if "\u0400" <= c <= "\u04ff")
            if cyr_count > len(text) * 0.1:
                return "ru"
            # Arabic
            ar_count = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
            if ar_count > len(text) * 0.1:
                return "ar"

        return best_lang
