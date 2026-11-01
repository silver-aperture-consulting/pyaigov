"""Tests for fairness.equalized_odds module."""

import numpy as np
import pytest

from pyaigov.fairness.equalized_odds import equalized_odds


def test_equalized_odds_fair():
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result = equalized_odds(y_true, y_pred, groups)
    assert result.passes is True
    assert result.tpr_ratio == 1.0
    assert result.fpr_ratio == 1.0


def test_equalized_odds_unfair():
    # Group A: TP=2, FP=0, FN=0, TN=2 => TPR=1.0, FPR=0.0
    # Group B: TP=1, FP=0, FN=1, TN=2 => TPR=0.5, FPR=0.0
    y_true = np.array([1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0, 1, 0, 0, 0])
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    result = equalized_odds(y_true, y_pred, groups)
    assert result.tpr_by_group["A"] == pytest.approx(1.0)
    assert result.tpr_by_group["B"] == pytest.approx(0.5)
    assert result.tpr_ratio == pytest.approx(0.5)


def test_to_dict_structure():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    groups = np.array(["A", "A", "B", "B"])
    result = equalized_odds(y_true, y_pred, groups)
    d = result.to_dict()
    assert "tpr_ratio" in d
    assert "fpr_ratio" in d
    assert "passes" in d
    assert "tpr_by_group" in d
    assert "fpr_by_group" in d


def test_result_is_frozen():
    y_true = np.array([1, 0, 1, 0])
    y_pred = np.array([1, 0, 1, 0])
    groups = np.array(["A", "A", "B", "B"])
    result = equalized_odds(y_true, y_pred, groups)
    with pytest.raises((AttributeError, TypeError)):
        result.passes = False  # type: ignore[misc]
