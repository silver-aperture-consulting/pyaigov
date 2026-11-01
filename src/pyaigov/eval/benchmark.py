"""EvalSuite — collect test cases, run metrics, produce EvalReport."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pyaigov.eval.metrics import compute_metrics
from pyaigov.eval.report import EvalReport
from pyaigov.types import MetricResult


@dataclass
class _Case:
    input: str
    expected: str
    actual: str


class EvalSuite:
    """A named collection of evaluation cases.

    Args:
        name: Human-readable name for this suite.

    Example::

        suite = EvalSuite(name="qa-v1")
        suite.add_case(input="q", expected="correct", actual="also correct")
        report = suite.run(metrics=["rouge", "f1"])
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self._cases: list[_Case] = []

    def add_case(self, *, input: str, expected: str, actual: str) -> None:
        """Add a single evaluation case.

        Args:
            input: The original prompt / question.
            expected: Ground-truth reference answer.
            actual: Model-generated answer to evaluate.
        """
        self._cases.append(_Case(input=input, expected=expected, actual=actual))

    def run(
        self,
        metrics: list[str] | None = None,
    ) -> EvalReport:
        """Run selected metrics over all cases and aggregate results.

        Args:
            metrics: Metric names to compute. Defaults to all
                (``["rouge", "bleu", "f1"]``).

        Returns:
            EvalReport with per-case results and averaged summary.
        """
        if not self._cases:
            return EvalReport(suite_name=self.name, results=[], summary={})

        all_metrics = metrics if metrics is not None else ["rouge", "bleu", "f1"]

        results: list[dict[str, MetricResult]] = []
        for case in self._cases:
            case_metrics = compute_metrics(
                case.actual, case.expected, metrics=all_metrics
            )
            results.append(case_metrics)

        # Aggregate: average each metric across cases
        totals: dict[str, float] = {m: 0.0 for m in all_metrics}
        counts: dict[str, int] = {m: 0 for m in all_metrics}
        for case_metrics in results:
            for m, result in case_metrics.items():
                totals[m] += result.value
                counts[m] += 1

        summary: dict[str, float] = {
            m: round(totals[m] / counts[m], 4)
            for m in all_metrics
            if counts[m] > 0
        }

        return EvalReport(suite_name=self.name, results=results, summary=summary)
