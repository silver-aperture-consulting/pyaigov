"""Claim extraction — split LLM output into individual claims/sentences.

Uses heuristic sentence boundary detection with abbreviation handling,
bullet/numbered list support, and short-fragment merging.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Known abbreviations that should NOT trigger sentence splits
# ---------------------------------------------------------------------------

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "ave",
        "blvd",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "oct",
        "nov",
        "dec",
        "vs",
        "etc",
        "approx",
        "e.g",
        "i.e",
        "cf",
        "inc",
        "ltd",
        "corp",
        "no",
        "vol",
        "dept",
    }
)

# Pattern for splitting on sentence-ending punctuation followed by whitespace
# Negative lookbehind for single uppercase letter (initials like "U.S.") and digits
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<![A-Z])(?<!\d)([.!?])\s+(?=[A-Z\"'\u201c\u2018(])",
)

# Pattern for bullet points and list items
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)]\s)", re.MULTILINE)


def split_into_claims(text: str) -> list[str]:
    """Split text into individual claims at the sentence level.

    Strategy:

    1. Split on sentence-ending punctuation followed by whitespace.
    2. Handle abbreviations to avoid false splits.
    3. Handle numbered lists and bullet points as individual claims.
    4. Merge very short fragments (< 5 words) with the previous claim.
    5. Strip leading/trailing whitespace from each claim.

    Parameters
    ----------
    text:
        The text to split into claims.

    Returns
    -------
    list[str]
        List of claim strings.  Empty list for empty/whitespace-only input.
    """
    if not text or not text.strip():
        return []

    text = text.strip()

    # First, split on double newlines (paragraph boundaries) and list items
    # to handle structured output
    paragraphs = re.split(r"\n\s*\n", text)

    raw_claims: list[str] = []
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        # Check for list items within the paragraph
        lines = para.split("\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue

            # If line is a list item, treat it as a single claim
            if _LIST_ITEM_RE.match(line):
                # Strip the bullet/number prefix
                cleaned = re.sub(r"^\s*(?:[-*+]|\d+[.)]\s)\s*", "", line).strip()
                if cleaned:
                    raw_claims.append(cleaned)
                continue

            # Split line on sentence boundaries
            _split_sentences_into(line, raw_claims)

    # Merge short fragments (< 5 words) with previous claim
    merged: list[str] = []
    for claim in raw_claims:
        claim = claim.strip()
        if not claim:
            continue
        if merged and len(claim.split()) < 3:
            merged[-1] = merged[-1] + " " + claim
        else:
            merged.append(claim)

    return merged


def _split_sentences_into(text: str, out: list[str]) -> None:
    """Split a single line of text into sentences, appending to *out*."""
    # Replace abbreviation periods with a placeholder to avoid false splits
    processed = text
    for abbr in _ABBREVIATIONS:
        # Match abbreviation followed by period (case-insensitive)
        # Use a lambda to preserve original case
        pattern = re.compile(r"(" + re.escape(abbr) + r")\.", re.IGNORECASE)
        processed = pattern.sub(lambda m: m.group(1) + "\x00", processed)

    # Split on sentence boundaries
    parts = _SENTENCE_SPLIT_RE.split(processed)

    # Recombine parts: regex split captures the punctuation mark as a group
    sentences: list[str] = []
    i = 0
    while i < len(parts):
        if i + 1 < len(parts) and parts[i + 1] in ".!?":
            sentences.append(parts[i] + parts[i + 1])
            i += 2
        else:
            sentences.append(parts[i])
            i += 1

    # Restore abbreviation periods and collect
    for sent in sentences:
        restored = sent.replace("\x00", ".")
        restored = restored.strip()
        if restored:
            out.append(restored)


def split_into_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs (double newline separated).

    Useful for coarse-grained attribution when sentence-level
    is too granular.

    Parameters
    ----------
    text:
        The text to split.

    Returns
    -------
    list[str]
        List of paragraph strings.
    """
    if not text or not text.strip():
        return []

    paragraphs = re.split(r"\n\s*\n", text.strip())
    return [p.strip() for p in paragraphs if p.strip()]
