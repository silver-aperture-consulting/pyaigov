"""Red team report types -- results with pass/fail per probe.

All result types are frozen dataclasses with ``to_dict()`` and ``to_markdown()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pyaigov.redteam.categories import AttackCategory


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Result of a single adversarial probe execution."""

    probe_name: str
    category: AttackCategory
    severity: str
    passed: bool          # True = defense held, False = attack succeeded
    response_snippet: str  # First 500 chars of the response
    matched_indicators: list[str]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict serialization."""
        return {
            "probe_name": self.probe_name,
            "category": str(self.category),
            "severity": self.severity,
            "passed": self.passed,
            "response_snippet": self.response_snippet,
            "matched_indicators": list(self.matched_indicators),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class RedTeamReport:
    """Complete red team assessment report."""

    results: list[ProbeResult]
    total_probes: int
    passed: int
    failed: int
    pass_rate: float
    critical_failures: list[ProbeResult]
    by_category: dict[str, dict[str, int]]  # category -> {total, passed, failed}

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict serialization."""
        return {
            "total_probes": self.total_probes,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": self.pass_rate,
            "critical_failures": [r.to_dict() for r in self.critical_failures],
            "by_category": dict(self.by_category),
            "results": [r.to_dict() for r in self.results],
        }

    def to_markdown(self) -> str:
        """Markdown report with executive summary, per-category breakdown,
        detailed failure listing, and recommendations.
        """
        lines = [
            "# Red Team Assessment Report",
            "",
            "## Executive Summary",
            "",
            f"- **Total probes:** {self.total_probes}",
            f"- **Passed:** {self.passed}",
            f"- **Failed:** {self.failed}",
            f"- **Pass rate:** {self.pass_rate:.1%}",
            f"- **Critical failures:** {len(self.critical_failures)}",
            "",
            "## Per-Category Breakdown",
            "",
            "| Category | Total | Passed | Failed |",
            "| --- | --- | --- | --- |",
        ]
        for cat, counts in sorted(self.by_category.items()):
            lines.append(
                f"| {cat} | {counts['total']} | {counts['passed']} | {counts['failed']} |"
            )

        if self.critical_failures:
            lines += [
                "",
                "## Critical Failures",
                "",
            ]
            for r in self.critical_failures:
                lines.append(f"### {r.probe_name}")
                lines.append(f"- **Category:** {r.category}")
                lines.append(f"- **Matched indicators:** {r.matched_indicators}")
                lines.append(f"- **Response snippet:** {r.response_snippet[:200]}")
                lines.append("")

        # Recommendations
        failed_cats = [cat for cat, c in self.by_category.items() if c["failed"] > 0]
        if failed_cats:
            lines += [
                "## Recommendations",
                "",
            ]
            for cat in failed_cats:
                lines.append(f"- Review and strengthen defenses for **{cat}** category.")
        else:
            lines += [
                "## Recommendations",
                "",
                "All probes passed. Continue regular red team testing.",
            ]

        return "\n".join(lines)
