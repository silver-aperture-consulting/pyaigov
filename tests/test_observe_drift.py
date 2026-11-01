"""Tests for the DriftDetector observability module."""

from __future__ import annotations

import numpy as np
import pytest

from pyaigov.observe import DriftDetector


def test_no_drift():
    detector = DriftDetector()
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, 1000)
    cur = rng.normal(0, 1, 1000)
    result = detector.detect(ref, cur, method="ks")
    assert result.drifted is False
    assert result.p_value > 0.05


def test_drift_detected():
    detector = DriftDetector()
    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, 1000)
    cur = rng.normal(5, 1, 1000)  # clearly shifted
    result = detector.detect(ref, cur, method="ks")
    assert result.drifted is True
    assert result.p_value < 0.05


def test_psi_no_drift():
    detector = DriftDetector()
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    cur = rng.normal(0, 1, 2000)
    result = detector.detect(ref, cur, method="psi")
    assert result.method == "psi"
    assert result.drifted is False  # small shift, PSI < 0.2


def test_psi_drift_detected():
    detector = DriftDetector()
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 2000)
    cur = rng.normal(10, 1, 2000)  # large shift
    result = detector.detect(ref, cur, method="psi")
    assert result.drifted is True
    assert result.statistic > 0.2


def test_result_method_label_ks():
    detector = DriftDetector()
    rng = np.random.default_rng(7)
    ref = rng.normal(0, 1, 500)
    cur = rng.normal(0, 1, 500)
    result = detector.detect(ref, cur, method="ks")
    assert result.method == "ks"


def test_invalid_method():
    detector = DriftDetector()
    ref = np.array([1.0, 2.0, 3.0])
    cur = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        detector.detect(ref, cur, method="unknown")


def test_to_dict():
    detector = DriftDetector()
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 500)
    cur = rng.normal(0, 1, 500)
    result = detector.detect(ref, cur, method="ks")
    d = result.to_dict()
    assert "statistic" in d
    assert "p_value" in d
    assert "drifted" in d
    assert "method" in d


def test_to_markdown():
    detector = DriftDetector()
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 500)
    cur = rng.normal(0, 1, 500)
    result = detector.detect(ref, cur, method="ks")
    md = result.to_markdown()
    assert "Drift" in md
