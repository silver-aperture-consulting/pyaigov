"""Tests for the AnomalyDetector observability module."""

from __future__ import annotations

import numpy as np
import pytest

from pyaigov.observe import AnomalyDetector


def test_anomaly_detection():
    detector = AnomalyDetector(method="zscore", threshold=3.0)
    values = np.array([10, 11, 10, 12, 11, 10, 11, 10])
    result = detector.check(values, new_value=50)
    assert result.is_anomaly is True


def test_normal_value():
    detector = AnomalyDetector()
    values = np.array([10, 11, 10, 12, 11, 10, 11, 10])
    result = detector.check(values, new_value=11)
    assert result.is_anomaly is False


def test_iqr_anomaly():
    detector = AnomalyDetector(method="iqr")
    values = np.array([10.0, 11.0, 10.0, 12.0, 11.0, 10.0, 11.0, 10.0])
    result = detector.check(values, new_value=100.0)
    assert result.is_anomaly is True
    assert result.method == "iqr"


def test_iqr_normal():
    detector = AnomalyDetector(method="iqr")
    values = np.array([10.0, 11.0, 10.0, 12.0, 11.0, 10.0, 11.0, 10.0])
    result = detector.check(values, new_value=11.0)
    assert result.is_anomaly is False


def test_result_has_score_and_threshold():
    detector = AnomalyDetector(method="zscore", threshold=3.0)
    values = np.array([1.0, 2.0, 1.5, 1.8, 2.0])
    result = detector.check(values, new_value=2.0)
    assert result.score >= 0.0
    assert result.threshold == 3.0


def test_invalid_method():
    with pytest.raises(ValueError):
        AnomalyDetector(method="unknown")


def test_to_dict():
    detector = AnomalyDetector()
    values = np.array([10.0, 11.0, 10.0])
    result = detector.check(values, new_value=11.0)
    d = result.to_dict()
    assert "is_anomaly" in d
    assert "score" in d
    assert "threshold" in d
    assert "method" in d


def test_to_markdown():
    detector = AnomalyDetector()
    values = np.array([10.0, 11.0, 10.0])
    result = detector.check(values, new_value=11.0)
    md = result.to_markdown()
    assert "Anomaly" in md


def test_zscore_threshold_custom():
    detector = AnomalyDetector(method="zscore", threshold=2.0)
    values = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # std will be 0, edge case: new_value=1 should handle gracefully
    result = detector.check(values, new_value=1.0)
    # With std=0, any non-zero value is an anomaly
    assert result.is_anomaly is True
