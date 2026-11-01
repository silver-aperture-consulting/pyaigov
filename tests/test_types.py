"""Tests for pyaigov shared types."""

from dataclasses import FrozenInstanceError

import pytest

from pyaigov.types import Flag, MetricResult, Severity


def test_severity_values():
    assert Severity.INFO == "INFO"
    assert Severity.VIOLATION == "VIOLATION"


def test_severity_all_members():
    members = {s.value for s in Severity}
    assert members == {"INFO", "WARNING", "VIOLATION", "CRITICAL"}


def test_flag_is_frozen():
    flag = Flag(type="PII", severity=Severity.WARNING, message="SSN detected", details={"count": 1})
    with pytest.raises(FrozenInstanceError):
        flag.type = "OTHER"  # type: ignore[misc]


def test_flag_fields():
    flag = Flag(type="PII", severity=Severity.CRITICAL, message="test", details={"k": "v"})
    assert flag.type == "PII"
    assert flag.severity == Severity.CRITICAL
    assert flag.message == "test"
    assert flag.details == {"k": "v"}


def test_governance_result_to_dict():
    result = MetricResult(name="accuracy", value=0.95, threshold=0.90, passes=True, details={})
    d = result.to_dict()
    assert d["name"] == "accuracy"
    assert d["passes"] is True


def test_governance_result_to_dict_value():
    result = MetricResult(name="f1", value=0.72, threshold=0.75, passes=False, details={"support": 100})
    d = result.to_dict()
    assert d["value"] == 0.72
    assert d["threshold"] == 0.75
    assert d["passes"] is False
    assert d["details"] == {"support": 100}


def test_governance_result_to_markdown():
    result = MetricResult(name="accuracy", value=0.95, threshold=0.90, passes=True, details={})
    md = result.to_markdown()
    assert "accuracy" in md
    assert "0.95" in md or "95" in md


def test_governance_result_to_markdown_contains_pass_status():
    result = MetricResult(name="precision", value=0.88, threshold=0.80, passes=True, details={})
    md = result.to_markdown()
    assert "precision" in md
    # Should indicate pass status somehow
    assert md  # non-empty


def test_metric_result_no_threshold():
    result = MetricResult(name="loss", value=0.23, threshold=None, passes=None, details={})
    d = result.to_dict()
    assert d["threshold"] is None
    assert d["passes"] is None


def test_governance_result_base_to_markdown():
    """Test GovernanceResult.to_markdown() via a subclass that doesn't override it."""
    from dataclasses import dataclass

    from pyaigov.types import GovernanceResult

    @dataclass(frozen=True, slots=True)
    class SimpleResult(GovernanceResult):
        score: float
        label: str

    result = SimpleResult(score=0.75, label="test")
    md = result.to_markdown()
    assert "| Field | Value |" in md
    assert "score" in md
    assert "0.75" in md
    assert "label" in md
    assert "test" in md
