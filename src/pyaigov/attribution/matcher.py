"""Claim-to-source matching using n-gram similarity, exact match, or word overlap.

All matching methods are zero-dependency (no ML models required).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SourceMatch:
    """A single match between a claim and a source chunk.

    Parameters
    ----------
    source_text:
        The matched source chunk text.
    source_index:
        Index of this source in the original source list.
    similarity_score:
        Similarity score (0.0 to 1.0).
    method:
        The matching method used.
    """

    source_text: str
    source_index: int
    similarity_score: float
    method: str


def match_claim_to_sources(
    claim: str,
    sources: list[str],
    method: str = "ngram",
    ngram_size: int = 3,
    top_k: int = 3,
) -> list[SourceMatch]:
    """Find the best-matching source chunks for a given claim.

    Parameters
    ----------
    claim:
        The claim text to verify.
    sources:
        List of source document chunks.
    method:
        Matching method: ``"ngram"`` (Jaccard on character n-grams),
        ``"exact"`` (substring matching), or ``"word_overlap"``
        (word-level Jaccard).
    ngram_size:
        Size of character n-grams for the ngram method.
    top_k:
        Return top K matches, sorted by descending similarity.

    Returns
    -------
    list[SourceMatch]
        Top K matches with similarity scores.
    """
    if not claim or not claim.strip() or not sources:
        return []

    matches: list[SourceMatch] = []
    for idx, source in enumerate(sources):
        if not source or not source.strip():
            continue

        if method == "ngram":
            score = _ngram_similarity(claim, source, n=ngram_size)
        elif method == "exact":
            score = _exact_match(claim, source)
        elif method == "word_overlap":
            score = _word_overlap_similarity(claim, source)
        else:
            msg = f"Unknown matching method: {method!r}. Use 'ngram', 'exact', or 'word_overlap'."
            raise ValueError(msg)

        matches.append(
            SourceMatch(
                source_text=source,
                source_index=idx,
                similarity_score=score,
                method=method,
            )
        )

    # Sort by score descending, return top_k
    matches.sort(key=lambda m: m.similarity_score, reverse=True)
    return matches[:top_k]


# ---------------------------------------------------------------------------
# Private matching implementations
# ---------------------------------------------------------------------------

_PUNCTUATION_RE = re.compile(r"[^\w\s]", re.UNICODE)


def _normalize(text: str) -> str:
    """Lowercase and strip punctuation."""
    return _PUNCTUATION_RE.sub("", text.lower()).strip()


def _get_ngrams(text: str, n: int) -> set[str]:
    """Extract character n-grams from normalized text."""
    normed = _normalize(text)
    if len(normed) < n:
        return {normed} if normed else set()
    return {normed[i : i + n] for i in range(len(normed) - n + 1)}


def _ngram_similarity(text_a: str, text_b: str, n: int = 3) -> float:
    """Jaccard similarity on character n-grams.

    J(A, B) = |A intersection B| / |A union B|

    Both texts are lowercased and stripped of punctuation before
    n-gram extraction.  Returns 0.0 if either text produces zero n-grams.

    Parameters
    ----------
    text_a:
        First text.
    text_b:
        Second text.
    n:
        N-gram size.

    Returns
    -------
    float
        Jaccard similarity between 0.0 and 1.0.
    """
    ngrams_a = _get_ngrams(text_a, n)
    ngrams_b = _get_ngrams(text_b, n)

    if not ngrams_a or not ngrams_b:
        return 0.0

    intersection = ngrams_a & ngrams_b
    union = ngrams_a | ngrams_b

    return len(intersection) / len(union)


def _exact_match(claim: str, source: str) -> float:
    """Check if claim tokens appear as contiguous subsequence in source.

    Returns 1.0 for exact match, 0.0 for no match.
    Both texts normalized: lowercased, punctuation stripped.

    Parameters
    ----------
    claim:
        The claim text.
    source:
        The source text.

    Returns
    -------
    float
        1.0 if claim is a substring of source, 0.0 otherwise.
    """
    claim_norm = _normalize(claim)
    source_norm = _normalize(source)

    if not claim_norm:
        return 0.0

    return 1.0 if claim_norm in source_norm else 0.0


def _word_overlap_similarity(text_a: str, text_b: str) -> float:
    """Word-level Jaccard similarity.

    J(A, B) = |A intersection B| / |A union B|

    Parameters
    ----------
    text_a:
        First text.
    text_b:
        Second text.

    Returns
    -------
    float
        Word Jaccard similarity between 0.0 and 1.0.
    """
    words_a = set(_normalize(text_a).split())
    words_b = set(_normalize(text_b).split())

    if not words_a or not words_b:
        return 0.0

    intersection = words_a & words_b
    union = words_a | words_b

    return len(intersection) / len(union)
