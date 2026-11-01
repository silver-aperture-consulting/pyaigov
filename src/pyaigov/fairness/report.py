"""Fairness report aggregation.

Combines multiple fairness result objects into a single Markdown report
with a pass/fail summary table.
"""
from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class HasToMarkdown(Protocol):
    """Protocol for objects that support ``to_markdown()``."""

    def to_markdown(self) -> str: ...
    def to_dict(self) -> dict[str, Any]: ...


class FairnessReport:
    """Aggregates multiple fairness results into a single report.

    Usage
    -----
    >>> report = FairnessReport.from_results(dp_result, eo_result, di_result)
    >>> print(report.to_markdown())
    """

    def __init__(self, results: list[HasToMarkdown]) -> None:
        self._results = results

    @classmethod
    def from_results(cls, *results: HasToMarkdown) -> "FairnessReport":
        """Build a report from one or more fairness result objects."""
        return cls(list(results))

    def to_markdown(self) -> str:
        lines = [
            "# Fairness Report",
            "",
            "## Summary",
            "",
            "| Metric | Passes |",
            "| --- | --- |",
        ]

        for result in self._results:
            d = result.to_dict()
            name = type(result).__name__
            passes = d.get("passes")
            if passes is True:
                status = "PASS"
            elif passes is False:
                status = "FAIL"
            else:
                status = "N/A"
            lines.append(f"| {name} | {status} |")

        lines += ["", "---", ""]

        for result in self._results:
            lines.append(result.to_markdown())
            lines.append("")
            lines.append("---")
            lines.append("")

        return "\n".join(lines)
