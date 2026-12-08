"""Tests for pyaigov.integrations.sklearn — fairness_audit."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

from pyaigov.exceptions import IntegrationError


def _purge_sklearn_integration() -> None:
    for key in list(sys.modules):
        if key.startswith("pyaigov.integrations.sklearn"):
            del sys.modules[key]


def _inject_fake_sklearn(monkeypatch) -> None:
    """Inject a fake sklearn module so tests can run without the real package."""
    fake_sklearn = MagicMock(spec=["metrics"])
    monkeypatch.setitem(sys.modules, "sklearn", fake_sklearn)
    # Also inject sklearn.metrics.accuracy_score
    fake_metrics = MagicMock()
    fake_metrics.accuracy_score.side_effect = lambda y_true, y_pred: float(
        np.mean(np.asarray(y_true) == np.asarray(y_pred))
    )
    monkeypatch.setitem(sys.modules, "sklearn.metrics", fake_metrics)
    _purge_sklearn_integration()


def test_sklearn_import_error(monkeypatch):
    """fairness_audit raises IntegrationError when sklearn is absent."""
    monkeypatch.setitem(sys.modules, "sklearn", None)
    _purge_sklearn_integration()

    with pytest.raises(IntegrationError, match="scikit-learn"):
        mod = importlib.import_module("pyaigov.integrations.sklearn")
        classifier = MagicMock()
        mod.fairness_audit(classifier, [[0]], [0], [0])


def test_fairness_audit_basic(monkeypatch):
    """fairness_audit returns expected keys with a trivial perfect classifier."""
    _inject_fake_sklearn(monkeypatch)
    mod = importlib.import_module("pyaigov.integrations.sklearn")

    X = np.array([[0], [1], [0], [1]])
    y_true = np.array([0, 1, 0, 1])
    groups = np.array(["A", "A", "B", "B"])

    classifier = MagicMock()
    classifier.predict.return_value = y_true  # perfect predictions

    result = mod.fairness_audit(classifier, X, y_true, groups)
    assert "passed" in result
    assert "disparate_impact" in result
    assert "demographic_parity_ratio" in result
    assert "group_stats" in result
    assert "threshold" in result
    assert result["threshold"] == 0.8


def test_fairness_audit_passes_when_equitable(monkeypatch):
    """fairness_audit.passed is True when all groups have equal positive rates."""
    _inject_fake_sklearn(monkeypatch)
    mod = importlib.import_module("pyaigov.integrations.sklearn")

    # Both groups predict positive equally
    X = np.zeros((8, 1))
    y_true = np.ones(8)
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    classifier = MagicMock()
    classifier.predict.return_value = y_true  # all positive

    result = mod.fairness_audit(classifier, X, y_true, groups)
    assert result["passed"] is True
    assert result["disparate_impact"] == 1.0


def test_fairness_audit_fails_when_biased(monkeypatch):
    """fairness_audit.passed is False when groups have very different positive rates."""
    _inject_fake_sklearn(monkeypatch)
    mod = importlib.import_module("pyaigov.integrations.sklearn")

    X = np.zeros((8, 1))
    y_true = np.ones(8)
    groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    # Group A: all positive, Group B: all negative
    y_pred = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    classifier = MagicMock()
    classifier.predict.return_value = y_pred

    result = mod.fairness_audit(classifier, X, y_true, groups)
    assert result["passed"] is False
    assert result["disparate_impact"] == 0.0


def test_fairness_audit_group_stats(monkeypatch):
    """fairness_audit returns per-group accuracy."""
    _inject_fake_sklearn(monkeypatch)
    mod = importlib.import_module("pyaigov.integrations.sklearn")

    X = np.zeros((4, 1))
    y_true = np.array([1, 0, 1, 0])
    groups = np.array(["X", "X", "Y", "Y"])
    classifier = MagicMock()
    classifier.predict.return_value = y_true  # perfect

    result = mod.fairness_audit(classifier, X, y_true, groups)
    assert "X" in result["group_stats"]
    assert "Y" in result["group_stats"]
    assert result["group_stats"]["X"]["n"] == 2


def test_fairness_audit_single_group(monkeypatch):
    """fairness_audit handles a single group gracefully."""
    _inject_fake_sklearn(monkeypatch)
    mod = importlib.import_module("pyaigov.integrations.sklearn")

    X = np.zeros((4, 1))
    y_true = np.array([1, 0, 1, 0])
    groups = np.array(["A", "A", "A", "A"])
    classifier = MagicMock()
    classifier.predict.return_value = y_true

    result = mod.fairness_audit(classifier, X, y_true, groups)
    assert result["disparate_impact"] == 1.0
    assert result["passed"] is True
