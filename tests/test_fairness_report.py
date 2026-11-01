"""Tests for fairness.report module."""

from __future__ import annotations

from pyaigov.fairness.demographic_parity import DemographicParityResult
from pyaigov.fairness.report import FairnessReport, HasToMarkdown


def _make_dp_result(passes: bool) -> DemographicParityResult:
    return DemographicParityResult(
        ratio=0.9 if passes else 0.5,
        passes=passes,
        group_rates={"A": 0.5, "B": 0.45 if passes else 0.25},
        privileged_rate=0.5,
        unprivileged_rate=0.45 if passes else 0.25,
        threshold=0.8,
    )


def test_fairness_report_from_results():
    dp = _make_dp_result(passes=True)
    report = FairnessReport.from_results(dp)
    assert isinstance(report, FairnessReport)


def test_fairness_report_to_markdown_pass():
    dp = _make_dp_result(passes=True)
    report = FairnessReport.from_results(dp)
    md = report.to_markdown()
    assert "Fairness Report" in md
    assert "PASS" in md
    assert "DemographicParityResult" in md


def test_fairness_report_to_markdown_fail():
    dp = _make_dp_result(passes=False)
    report = FairnessReport.from_results(dp)
    md = report.to_markdown()
    assert "FAIL" in md


def test_fairness_report_multiple_results():
    dp1 = _make_dp_result(passes=True)
    dp2 = _make_dp_result(passes=False)
    report = FairnessReport.from_results(dp1, dp2)
    md = report.to_markdown()
    assert "PASS" in md
    assert "FAIL" in md
    # Should show each result section
    assert md.count("DemographicParityResult") == 2


def test_fairness_report_na_status():
    """Result without a 'passes' key should show N/A."""

    class NoPassResult:
        def to_markdown(self) -> str:
            return "## No Pass Result"

        def to_dict(self) -> dict:
            return {"value": 0.5}  # no 'passes' key

    report = FairnessReport([NoPassResult()])  # type: ignore[list-item]
    md = report.to_markdown()
    assert "N/A" in md


def test_has_to_markdown_protocol():
    """Verify DemographicParityResult satisfies the protocol."""
    dp = _make_dp_result(passes=True)
    assert isinstance(dp, HasToMarkdown)
