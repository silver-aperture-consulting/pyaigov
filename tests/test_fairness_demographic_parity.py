"""Tests for fairness.demographic_parity module."""
import numpy as np
import pytest

from pyaigov.fairness.demographic_parity import demographic_parity


def test_perfect_parity():
    y_true = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result = demographic_parity(y_true, y_pred, groups)
    assert result.ratio == 1.0
    assert result.passes is True


def test_biased_predictions():
    y_true = np.array([1, 1, 1, 1, 1, 1, 1, 1])
    y_pred = np.array([1, 1, 1, 1, 0, 0, 1, 0])  # group B disadvantaged
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result = demographic_parity(y_true, y_pred, groups)
    assert result.ratio < 0.8
    assert result.passes is False
    assert result.group_rates["A"] == 1.0
    assert result.group_rates["B"] == pytest.approx(0.25)


def test_single_group():
    """Review Focus #2: single-group sensitive feature."""
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    groups = np.array(["A", "A", "A", "A"])
    result = demographic_parity(y_true, y_pred, groups)
    assert result.passes is None
    assert "single group" in result.to_markdown().lower()


def test_to_dict_structure():
    result = demographic_parity(
        np.array([1, 0]), np.array([1, 0]), np.array(["A", "B"])
    )
    d = result.to_dict()
    assert "ratio" in d
    assert "group_rates" in d
    assert "passes" in d


def test_threshold_respected():
    """Custom threshold changes pass/fail."""
    y_true = np.array([1, 1, 1, 1, 1, 1, 1, 1])
    y_pred = np.array([1, 1, 1, 1, 0, 1, 1, 1])  # B rate = 0.75
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result_strict = demographic_parity(y_true, y_pred, groups, threshold=0.8)
    result_loose = demographic_parity(y_true, y_pred, groups, threshold=0.7)
    assert result_strict.passes is False
    assert result_loose.passes is True


def test_result_is_frozen():
    result = demographic_parity(
        np.array([1, 0]), np.array([1, 0]), np.array(["A", "B"])
    )
    with pytest.raises((AttributeError, TypeError)):
        result.ratio = 99.0  # type: ignore[misc]


def test_privileged_unprivileged_rates():
    y_true = np.array([1, 1, 1, 1, 1, 1, 1, 1])
    y_pred = np.array([1, 1, 1, 1, 0, 0, 1, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result = demographic_parity(y_true, y_pred, groups)
    assert result.privileged_rate == pytest.approx(1.0)
    assert result.unprivileged_rate == pytest.approx(0.25)
    assert result.threshold == 0.8
