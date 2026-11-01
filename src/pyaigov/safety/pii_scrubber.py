"""PII Scrubber — detects and redacts personally identifiable information.

Uses only Python stdlib ``re``; no third-party dependencies.

Patterns are ordered by specificity so that more-specific patterns (e.g. SSN)
are evaluated before generic digit sequences (e.g. PHONE) and CREDIT_CARD
before loose numeric runs.  After all matches are collected they are sorted by
start offset and applied right-to-left so that earlier offsets remain valid.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class PiiCategory(StrEnum):
    """Categories of personally identifiable information."""

    SSN = "SSN"
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    CREDIT_CARD = "CREDIT_CARD"
    MRN = "MRN"
    IP_ADDRESS = "IP_ADDRESS"
    DOB = "DOB"
    ADDRESS = "ADDRESS"
    ZIP = "ZIP"
    PASSPORT = "PASSPORT"


# ---------------------------------------------------------------------------
# Canonical pattern registry — ordered most-specific to least-specific.
# ---------------------------------------------------------------------------
_BUILTIN_PATTERNS: list[tuple[PiiCategory, str]] = [
    # SSN: 123-45-6789 or 123 45 6789 or 123456789
    (PiiCategory.SSN, r"\b\d{3}[-\s]\d{2}[-\s]\d{4}\b"),
    # Credit card: 16 digits in groups of 4 separated by dash, space, or nothing
    (PiiCategory.CREDIT_CARD, r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"),
    # Email
    (PiiCategory.EMAIL, r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    # IP address (IPv4)
    (PiiCategory.IP_ADDRESS, r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    # Date of birth: MM/DD/YYYY, MM-DD-YYYY, YYYY-MM-DD
    (PiiCategory.DOB, r"\b(?:\d{1,2}[/\-]\d{1,2}[/\-]\d{4}|\d{4}[/\-]\d{1,2}[/\-]\d{1,2})\b"),
    # MRN: MRN followed by alphanumeric (e.g. MRN-123456 or MRN: A12345)
    (PiiCategory.MRN, r"\bMRN[:\-\s]?\s*[A-Z0-9]{5,12}\b"),
    # US Phone: various formats
    (PiiCategory.PHONE, r"\b(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]\d{4}\b"),
    # Passport: 1-2 uppercase letters followed by 6-9 digits
    (PiiCategory.PASSPORT, r"\b[A-Z]{1,2}\d{6,9}\b"),
    # US street address: house number + alphabetic street name + street type.
    # The middle portion must consist of alpha words (no bare digit runs) to
    # prevent the pattern from greedily consuming preceding digit sequences.
    (
        PiiCategory.ADDRESS,
        r"\b\d{1,5}\s+(?:[A-Za-z]+\s*){1,6}"
        r"(?:St(?:reet)?|Ave(?:nue)?|Blvd|Rd|Road|"
        r"Dr(?:ive)?|Ln|Lane|Ct|Court|Pl(?:ace)?|Way|Pkwy|Parkway)\b",
    ),
    # US ZIP: 5 digits or ZIP+4
    (PiiCategory.ZIP, r"\b\d{5}(?:-\d{4})?\b"),
]


@dataclass(frozen=True, slots=True)
class PiiMatch:
    """A single PII match found in text."""

    category: PiiCategory
    original: str
    replacement: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class PiiScrubResult:
    """Result of a PII scrubbing operation.

    Implements the same interface as ``GovernanceResult`` (``to_dict`` and
    ``to_markdown``) without inheriting from it to avoid frozen-dataclass
    inheritance issues.
    """

    scrubbed_text: str
    matches: list[PiiMatch]
    pii_found: bool
    replacement_map: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Return a Markdown summary of the scrub result."""
        lines: list[str] = [
            "## PII Scrub Result",
            "",
            f"- **PII found:** {self.pii_found}",
            f"- **Matches:** {len(self.matches)}",
            f"- **Scrubbed text:** `{self.scrubbed_text}`",
        ]
        if self.matches:
            lines.append("")
            lines.append("### Matches")
            lines.append("")
            lines.append("| # | Category | Original | Replacement |")
            lines.append("| --- | --- | --- | --- |")
            for i, m in enumerate(self.matches, 1):
                lines.append(f"| {i} | {m.category} | `{m.original}` | `{m.replacement}` |")
        return "\n".join(lines)


class PiiScrubber:
    """Detects and redacts PII from text.

    Parameters
    ----------
    categories:
        Restrict scrubbing to these categories.  ``None`` means all built-in
        categories.
    custom_patterns:
        Additional ``{name: regex_pattern}`` pairs.  Custom category names are
        uppercased and used as the placeholder prefix.
    """

    def __init__(
        self,
        categories: list[PiiCategory] | None = None,
        custom_patterns: dict[str, str] | None = None,
    ) -> None:
        self._categories = set(categories) if categories is not None else None

        # Build compiled pattern list: (label, compiled_re)
        self._patterns: list[tuple[str, re.Pattern[str]]] = []

        for cat, pat in _BUILTIN_PATTERNS:
            if self._categories is None or cat in self._categories:
                self._patterns.append((str(cat), re.compile(pat)))

        if custom_patterns:
            for name, pat in custom_patterns.items():
                self._patterns.append((name.upper(), re.compile(pat)))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scrub(self, text: str) -> PiiScrubResult:
        """Scrub PII from *text* and return a :class:`PiiScrubResult`."""
        # 1. Collect all matches across all patterns.
        raw_matches: list[tuple[int, int, str, str]] = []  # (start, end, label, original)
        for label, pattern in self._patterns:
            for m in pattern.finditer(text):
                raw_matches.append((m.start(), m.end(), label, m.group()))

        # 2. Sort by start position; for ties, prefer longer match (most specific).
        raw_matches.sort(key=lambda x: (x[0], -(x[1] - x[0])))

        # 3. Remove overlapping matches (greedy left-to-right selection).
        selected: list[tuple[int, int, str, str]] = []
        last_end = -1
        for start, end, label, original in raw_matches:
            if start >= last_end:
                selected.append((start, end, label, original))
                last_end = end

        # 4. Build per-category counters and placeholder tokens.
        category_counters: dict[str, int] = {}
        pii_matches: list[PiiMatch] = []
        replacement_map: dict[str, str] = {}

        # Process in order (for PiiMatch list) but replace right-to-left.
        for start, end, label, original in selected:
            category_counters[label] = category_counters.get(label, 0) + 1
            token = f"[{label}_{category_counters[label]}]"
            replacement_map[token] = original

            # Try to map label back to PiiCategory; fall back to raw string.
            try:
                cat = PiiCategory(label)
            except ValueError:
                cat = label  # type: ignore[assignment]

            pii_matches.append(
                PiiMatch(
                    category=cat,
                    original=original,
                    replacement=token,
                    start=start,
                    end=end,
                )
            )

        # 5. Apply replacements right-to-left so offsets remain valid.
        scrubbed = text
        for match in reversed(pii_matches):
            scrubbed = scrubbed[: match.start] + match.replacement + scrubbed[match.end :]

        return PiiScrubResult(
            scrubbed_text=scrubbed,
            matches=pii_matches,
            pii_found=bool(pii_matches),
            replacement_map=replacement_map,
        )

    def contains_pii(self, text: str) -> bool:
        """Return ``True`` if *text* contains any detectable PII."""
        return self.scrub(text).pii_found

    def restore(self, scrubbed: str, replacement_map: dict[str, str]) -> str:
        """Reverse a previous scrub using its *replacement_map*.

        Replaces every placeholder token with the original value.
        """
        result = scrubbed
        for token, original in replacement_map.items():
            result = result.replace(token, original)
        return result
