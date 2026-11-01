"""EvalReport — serialisable results for an EvalSuite run."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any

from pyaigov.types import MetricResult


@dataclass(frozen=True, slots=True)
class EvalReport:
    """Aggregated results of an EvalSuite run.

    Args:
        suite_name: Name of the EvalSuite that produced this report.
        results: Per-case metric results — each item is a dict mapping
            metric name to MetricResult.
        summary: Averaged metric values across all cases.
    """

    suite_name: str
    results: list[dict[str, MetricResult]]
    summary: dict[str, float]

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict (JSON-serialisable) representation."""
        return {
            "suite_name": self.suite_name,
            "results": [
                {k: v.to_dict() for k, v in case.items()}
                for case in self.results
            ],
            "summary": self.summary,
        }

    def to_json(self, indent: int = 2) -> str:
        """Return a JSON string representation."""
        return json.dumps(self.to_dict(), indent=indent)

    def to_markdown(self) -> str:
        """Return a Markdown table summarising the evaluation."""
        if not self.summary:
            return f"# Eval Report: {self.suite_name}\n\nNo results."

        metric_names = list(self.summary.keys())

        # Header
        header = "| Case | " + " | ".join(metric_names) + " |"
        sep = "| --- | " + " | ".join(["---"] * len(metric_names)) + " |"

        rows = [header, sep]
        for i, case in enumerate(self.results):
            vals = " | ".join(
                f"{case[m].value:.4f}" if m in case else "N/A"
                for m in metric_names
            )
            rows.append(f"| {i + 1} | {vals} |")

        # Summary row
        summary_vals = " | ".join(
            f"{self.summary[m]:.4f}" for m in metric_names
        )
        rows.append(f"| **avg** | {summary_vals} |")

        return (
            f"# Eval Report: {self.suite_name}\n\n"
            + "\n".join(rows)
        )

    def to_html(self) -> str:
        """Return a minimal HTML table."""
        if not self.summary:
            return (
                f"<html><body><h1>Eval Report: {self.suite_name}</h1>"
                "<p>No results.</p></body></html>"
            )

        metric_names = list(self.summary.keys())

        th = "".join(f"<th>{m}</th>" for m in metric_names)
        header_row = f"<tr><th>Case</th>{th}</tr>"

        data_rows = ""
        for i, case in enumerate(self.results):
            tds = "".join(
                f"<td>{case[m].value:.4f}</td>" if m in case else "<td>N/A</td>"
                for m in metric_names
            )
            data_rows += f"<tr><td>{i + 1}</td>{tds}</tr>"

        summary_tds = "".join(
            f"<td>{self.summary[m]:.4f}</td>" for m in metric_names
        )
        summary_row = f"<tr><td><strong>avg</strong></td>{summary_tds}</tr>"

        table = (
            "<table border='1'>"
            f"{header_row}{data_rows}{summary_row}"
            "</table>"
        )
        return (
            f"<html><body>"
            f"<h1>Eval Report: {self.suite_name}</h1>"
            f"{table}"
            f"</body></html>"
        )
