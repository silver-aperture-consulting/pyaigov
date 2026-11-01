"""Tests for fairness.disparate_impact module."""

import numpy as np
import pytest

from pyaigov.fairness.disparate_impact import disparate_impact


def test_four_fifths_rule_passes():
    y_pred = np.array([1, 1, 1, 1, 1, 0, 1, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result = disparate_impact(y_pred, groups)
    assert result.four_fifths_rule == (result.ratio >= 0.8)


def test_disparate_impact_fair():
    y_pred = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result = disparate_impact(y_pred, groups)
    assert result.ratio == pytest.approx(1.0)
    assert result.passes is True
    assert result.four_fifths_rule is True


def test_disparate_impact_unfair():
    # A: 4/4 = 1.0, B: 1/4 = 0.25 => ratio = 0.25
    y_pred = np.array([1, 1, 1, 1, 1, 0, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result = disparate_impact(y_pred, groups)
    assert result.ratio == pytest.approx(0.25)
    assert result.passes is False
    assert result.four_fifths_rule is False


def test_to_dict_structure():
    y_pred = np.array([1, 0, 1, 0])
    groups = np.array(["A", "A", "B", "B"])
    result = disparate_impact(y_pred, groups)
    d = result.to_dict()
    assert "ratio" in d
    assert "passes" in d
    assert "four_fifths_rule" in d


def test_result_is_frozen():
    y_pred = np.array([1, 0, 1, 0])
    groups = np.array(["A", "A", "B", "B"])
    result = disparate_impact(y_pred, groups)
    with pytest.raises((AttributeError, TypeError)):
        result.ratio = 0.5  # type: ignore[misc]
