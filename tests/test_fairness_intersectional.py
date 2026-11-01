"""Tests for fairness.intersectional module."""

import numpy as np

from pyaigov.fairness.intersectional import intersectional_audit


def test_intersectional_finds_worst_group():
    y_true = np.ones(16)
    y_pred = np.array([1, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1])
    features = {
        "gender": np.array(["M", "M", "M", "M", "F", "F", "F", "F", "M", "M", "M", "M", "F", "F", "F", "F"]),
        "race": np.array(["W", "W", "W", "W", "W", "W", "W", "W", "B", "B", "B", "B", "B", "B", "B", "B"]),
    }
    result = intersectional_audit(y_true, y_pred, features)
    assert result.worst_group == ("M", "B")  # 25% positive rate


def test_intersectional_to_dict():
    y_true = np.ones(8)
    y_pred = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    features = {
        "gender": np.array(["M", "M", "M", "M", "F", "F", "F", "F"]),
        "race": np.array(["W", "B", "W", "B", "W", "B", "W", "B"]),
    }
    result = intersectional_audit(y_true, y_pred, features)
    d = result.to_dict()
    assert "worst_group" in d
    assert "flags" in d
    assert "group_results" in d


def test_intersectional_group_results_contain_all_combinations():
    y_true = np.ones(8)
    y_pred = np.ones(8)
    features = {
        "gender": np.array(["M", "M", "M", "M", "F", "F", "F", "F"]),
        "race": np.array(["W", "B", "W", "B", "W", "B", "W", "B"]),
    }
    result = intersectional_audit(y_true, y_pred, features)
    # Should have 4 combinations: (M,W), (M,B), (F,W), (F,B)
    assert len(result.group_results) == 4


def test_intersectional_flags_worst_performers():
    y_true = np.ones(8)
    y_pred = np.array([1, 1, 1, 1, 0, 0, 0, 0])  # F group always 0
    features = {
        "gender": np.array(["M", "M", "M", "M", "F", "F", "F", "F"]),
        "race": np.array(["W", "B", "W", "B", "W", "B", "W", "B"]),
    }
    result = intersectional_audit(y_true, y_pred, features)
    assert len(result.flags) > 0


def test_intersectional_to_markdown():
    y_true = np.ones(8)
    y_pred = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    features = {
        "gender": np.array(["M", "M", "M", "M", "F", "F", "F", "F"]),
        "race": np.array(["W", "B", "W", "B", "W", "B", "W", "B"]),
    }
    result = intersectional_audit(y_true, y_pred, features)
    md = result.to_markdown()
    assert "Intersectional Audit" in md
    assert "Worst Group" in md
    assert "Group Results" in md
    assert "Flags" in md
