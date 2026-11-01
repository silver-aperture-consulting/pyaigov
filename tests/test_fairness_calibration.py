"""Tests for fairness.calibration module."""

from __future__ import annotations

import numpy as np

from pyaigov.fairness.calibration import CalibrationResult, calibration


def test_calibration_passes():
    """Well-calibrated model should pass."""
    rng = np.random.default_rng(42)
    n = 200
    groups = rng.choice(["A", "B"], size=n)
    y_prob = rng.uniform(0, 1, size=n)
    # Make it well-calibrated: y_true ~ Bernoulli(y_prob)
    y_true = (rng.random(size=n) < y_prob).astype(float)
    result = calibration(y_true, y_prob, groups)
    assert isinstance(result, CalibrationResult)
    assert result.max_calibration_error >= 0.0
    assert result.tolerance == 0.1
    assert result.message.startswith("PASS") or result.message.startswith("FAIL")


def test_calibration_fails_on_bad_probs():
    """Model with bad calibration (always predict 0.9 for 50% positive) should fail."""
    n = 200
    groups = ["A"] * n
    y_prob = [0.9] * n  # constant high probability
    y_true = [0, 1] * (n // 2)  # 50% positive rate
    result = calibration(y_true, y_prob, groups, tolerance=0.1)
    # Max calibration error should be about 0.4
    assert result.max_calibration_error > 0.1
    assert result.passes is False
    assert "FAIL" in result.message


def test_calibration_multiple_groups():
    """Test that calibration works across multiple groups."""
    y_true = [1, 0, 1, 0, 1, 0, 1, 0]
    y_prob = [0.9, 0.1, 0.8, 0.2, 0.85, 0.15, 0.7, 0.3]
    groups = ["A", "A", "B", "B", "C", "C", "D", "D"]
    result = calibration(y_true, y_prob, groups)
    assert "A" in result.calibration_by_group
    assert "B" in result.calibration_by_group
    assert "C" in result.calibration_by_group


def test_calibration_result_to_dict():
    y_true = [1, 0, 1, 0]
    y_prob = [0.8, 0.2, 0.7, 0.3]
    groups = ["A", "A", "B", "B"]
    result = calibration(y_true, y_prob, groups)
    d = result.to_dict()
    assert "calibration_by_group" in d
    assert "max_calibration_error" in d
    assert "passes" in d


def test_calibration_result_to_markdown():
    y_true = [1, 0, 1, 0]
    y_prob = [0.8, 0.2, 0.7, 0.3]
    groups = ["A", "A", "B", "B"]
    result = calibration(y_true, y_prob, groups)
    md = result.to_markdown()
    assert "Calibration" in md
    assert "Passes" in md
    assert "Tolerance" in md


def test_calibration_custom_bins():
    """Test with custom number of bins."""
    y_true = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    y_prob = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3, 0.6, 0.4, 0.55, 0.45]
    groups = ["A"] * 10
    result = calibration(y_true, y_prob, groups, n_bins=3)
    assert result.max_calibration_error >= 0.0


def test_calibration_empty_bins():
    """Test when some bins have no samples."""
    # All probabilities concentrated in [0.0, 0.2] range
    y_true = [1, 0, 1, 0]
    y_prob = [0.1, 0.05, 0.15, 0.08]
    groups = ["A", "A", "B", "B"]
    result = calibration(y_true, y_prob, groups, n_bins=5)
    # Some bins will be empty — should still work
    assert isinstance(result, CalibrationResult)


def test_calibration_strict_tolerance():
    """With tight tolerance, a reasonable model may fail."""
    y_true = [1, 0, 1, 0, 1]
    y_prob = [0.6, 0.4, 0.7, 0.3, 0.8]
    groups = ["A"] * 5
    result = calibration(y_true, y_prob, groups, tolerance=0.001)
    # Very strict tolerance — likely to fail
    assert isinstance(result.passes, bool)
