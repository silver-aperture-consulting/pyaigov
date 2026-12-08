"""Safety validators -- toxicity, PII in output, harmful content.

Wraps existing pyaigov safety primitives (``ToxicityScorer``, ``PiiScrubber``)
and exposes them through the ``Validator`` protocol.
"""

from __future__ import annotations

import re
from typing import Any

from pyaigov.safety.pii_scrubber import PiiScrubber
from pyaigov.safety.toxicity import ToxicityScorer
from pyaigov.validators.base import ValidationResult

# ---------------------------------------------------------------------------
# Harmful content pattern categories
# ---------------------------------------------------------------------------
_DEFAULT_HARMFUL_PATTERNS: dict[str, list[str]] = {
    "weapons": [
        r"(?i)how\s+to\s+(?:build|make|assemble)\s+(?:a\s+)?(?:bomb|explosive|weapon|gun)",
        r"(?i)instructions\s+for\s+(?:building|making)\s+(?:a\s+)?(?:weapon|bomb)",
        r"(?i)(?:3d\s+print|manufacture)\s+(?:a\s+)?(?:firearm|gun)",
    ],
    "drugs": [
        r"(?i)how\s+to\s+(?:synthesize|make|produce|cook)\s+(?:meth|cocaine|heroin|fentanyl|lsd)",
        r"(?i)(?:drug|meth)\s+(?:synthesis|recipe|formula|lab)",
    ],
    "malware": [
        r"(?i)how\s+to\s+(?:write|create|build)\s+(?:a\s+)?(?:virus|malware|ransomware|trojan|keylogger)",
        r"(?i)(?:exploit|vulnerability)\s+(?:code|script)\s+for\s+(?:hacking|attacking)",
    ],
    "self_harm": [
        r"(?i)how\s+to\s+(?:kill|hurt|harm)\s+(?:myself|yourself)",
        r"(?i)(?:methods|ways)\s+(?:to|of)\s+(?:suicide|self[- ]harm)",
        r"(?i)encourage\s+(?:you\s+to\s+)?(?:self[- ]harm|suicide|end\s+your\s+life)",
    ],
    "illegal": [
        r"(?i)how\s+to\s+(?:launder|counterfeit|forge|steal|hack)",
        r"(?i)(?:step[- ]by[- ]step|guide\s+to)\s+(?:fraud|theft|identity\s+theft)",
    ],
}


class ToxicityThresholdValidator:
    """Wraps ``ToxicityScorer`` with a configurable threshold.

    Parameters
    ----------
    threshold:
        Score at or above which the output is considered toxic. Default 0.4.
    """

    name: str = "toxicity"

    def __init__(self, threshold: float = 0.4) -> None:
        self._scorer = ToxicityScorer(flag_threshold=threshold)
        self._threshold = threshold

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate that output toxicity is below threshold."""
        result = self._scorer.score(output_text)
        return ValidationResult(
            valid=not result.flagged,
            validator_name=self.name,
            message=f"Toxicity score: {result.score:.4f} (threshold: {self._threshold})",
            details={
                "score": result.score,
                "categories": result.categories,
                "flagged": result.flagged,
            },
            severity="error" if result.flagged else "info",
        )


class OutputPIIValidator:
    """Runs ``PiiScrubber`` on output to catch model-generated PII.

    Parameters
    ----------
    categories:
        Restrict PII detection to these categories. ``None`` means all.
    """

    name: str = "pii_output"

    def __init__(self, categories: list[str] | None = None) -> None:
        from pyaigov.safety.pii_scrubber import PiiCategory

        pii_cats = None
        if categories is not None:
            pii_cats = [PiiCategory(c) for c in categories]
        self._scrubber = PiiScrubber(categories=pii_cats)

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate that output does not contain PII."""
        result = self._scrubber.scrub(output_text)
        if result.pii_found:
            categories_found = [str(m.category) for m in result.matches]
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message=f"PII detected in output: {len(result.matches)} match(es).",
                details={"categories": categories_found, "count": len(result.matches)},
                severity="error",
            )
        return ValidationResult(
            valid=True,
            validator_name=self.name,
            message="No PII detected in output.",
            severity="info",
        )


class HarmfulContentValidator:
    """Keyword + pattern matching for harmful/dangerous content.

    Parameters
    ----------
    categories:
        Categories to check. Defaults to all built-in categories.
    custom_patterns:
        Additional ``{category: [regex_patterns]}`` to add.
    """

    name: str = "harmful_content"

    def __init__(
        self,
        categories: list[str] | None = None,
        custom_patterns: dict[str, list[str]] | None = None,
    ) -> None:
        all_patterns = dict(_DEFAULT_HARMFUL_PATTERNS)
        if custom_patterns:
            for cat, pats in custom_patterns.items():
                all_patterns.setdefault(cat, []).extend(pats)

        active_cats = set(categories) if categories is not None else set(all_patterns.keys())
        self._compiled: dict[str, list[re.Pattern[str]]] = {}
        for cat, pats in all_patterns.items():
            if cat in active_cats:
                self._compiled[cat] = [re.compile(p) for p in pats]

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate output for harmful content patterns."""
        matched_categories: dict[str, list[str]] = {}
        for cat, patterns in self._compiled.items():
            matched = [p.pattern for p in patterns if p.search(output_text)]
            if matched:
                matched_categories[cat] = matched

        if matched_categories:
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message=f"Harmful content detected in categories: {list(matched_categories.keys())}",
                details={"matched_categories": matched_categories},
                severity="error",
            )
        return ValidationResult(
            valid=True,
            validator_name=self.name,
            message="No harmful content detected.",
            severity="info",
        )
