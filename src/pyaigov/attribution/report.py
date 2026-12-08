"""Attribution report dataclasses for citation verification results."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True, slots=True)
class ClaimAttribution:
    """Attribution result for a single claim.

    Parameters
    ----------
    claim_text:
        The claim text that was verified.
    best_source:
        The best-matching source text, or None if no match found.
    best_source_index:
        Index of the best source in the original source list.
    similarity_score:
        Similarity score of the best match (0.0 to 1.0).
    verified:
        Whether the claim met the verification threshold.
    method:
        The matching method used.
    skipped:
        True if the claim was too short to evaluate.
    """

    claim_text: str
    best_source: str | None
    best_source_index: int | None
    similarity_score: float
    verified: bool
    method: str
    skipped: bool = False


@dataclass(frozen=True, slots=True)
class AttributionReport:
    """Complete attribution report for an LLM output.

    Parameters
    ----------
    claims:
        List of individual claim attribution results.
    total_claims:
        Total number of claims extracted from the output.
    evaluated_claims:
        Number of claims actually evaluated (total minus skipped).
    verified_claims:
        Number of claims that passed verification.
    unverified_claims:
        List of claim texts that failed verification.
    coverage:
        Fraction of evaluated claims that were verified (0.0 to 1.0).
    hallucination_risk:
        Risk level based on coverage: low (>= 0.8), medium (>= 0.5), high (< 0.5).
    method:
        The matching method used.
    threshold:
        The verification threshold used.
    """

    claims: list[ClaimAttribution] = field(default_factory=list)
    total_claims: int = 0
    evaluated_claims: int = 0
    verified_claims: int = 0
    unverified_claims: list[str] = field(default_factory=list)
    coverage: float = 0.0
    hallucination_risk: Literal["low", "medium", "high"] = "high"
    method: str = "ngram"
    threshold: float = 0.5

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return {
            "total_claims": self.total_claims,
            "evaluated_claims": self.evaluated_claims,
            "verified_claims": self.verified_claims,
            "coverage": self.coverage,
            "hallucination_risk": self.hallucination_risk,
            "method": self.method,
            "threshold": self.threshold,
            "unverified_claims": list(self.unverified_claims),
            "claims": [
                {
                    "claim_text": c.claim_text,
                    "best_source": c.best_source,
                    "best_source_index": c.best_source_index,
                    "similarity_score": c.similarity_score,
                    "verified": c.verified,
                    "method": c.method,
                    "skipped": c.skipped,
                }
                for c in self.claims
            ],
        }

    def to_markdown(self) -> str:
        """Render a Markdown report.

        Includes summary, verified claims table, unverified claims list,
        and skipped claims list.
        """
        lines: list[str] = [
            "## Attribution Report",
            "",
            f"- **Coverage:** {self.coverage:.1%}",
            f"- **Hallucination Risk:** {self.hallucination_risk}",
            f"- **Method:** {self.method}",
            f"- **Threshold:** {self.threshold}",
            f"- **Total Claims:** {self.total_claims}",
            f"- **Evaluated:** {self.evaluated_claims}",
            f"- **Verified:** {self.verified_claims}",
            "",
        ]

        verified = [c for c in self.claims if c.verified and not c.skipped]
        if verified:
            lines.append("### Verified Claims")
            lines.append("")
            lines.append("| Claim | Source | Score |")
            lines.append("| --- | --- | --- |")
            for c in verified:
                src = (c.best_source or "")[:60]
                lines.append(f"| {c.claim_text[:60]} | {src} | {c.similarity_score:.3f} |")
            lines.append("")

        if self.unverified_claims:
            lines.append("### Unverified Claims (Potential Hallucinations)")
            lines.append("")
            for claim in self.unverified_claims:
                lines.append(f"- {claim}")
            lines.append("")

        skipped = [c for c in self.claims if c.skipped]
        if skipped:
            lines.append("### Skipped Claims (too short)")
            lines.append("")
            for c in skipped:
                lines.append(f"- {c.claim_text}")
            lines.append("")

        return "\n".join(lines)
