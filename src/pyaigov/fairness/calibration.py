"""Calibration fairness metric.

Measures whether predicted probabilities match actual positive rates
per group and bin.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Result of a calibration fairness computation.

    Attributes
    ----------
    calibration_by_group:
        Nested dict: group -> bin_label -> {"predicted": float, "actual": float}.
    max_calibration_error:
        Maximum absolute difference between predicted and actual across all
        group-bin pairs.
    passes:
        True if max_calibration_error <= tolerance.
    tolerance:
        Acceptable maximum calibration error (default 0.1).
    message:
        Human-readable status message.
    """

    calibration_by_group: dict[str, dict[str, dict[str, float]]]
    max_calibration_error: float
    passes: bool
    tolerance: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "## Calibration",
            "",
            f"- **Max Calibration Error:** {self.max_calibration_error:.4f}",
            f"- **Passes:** {self.passes}",
            f"- **Tolerance:** {self.tolerance}",
            f"- **Status:** {self.message}",
        ]
        return "\n".join(lines)


def calibration(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    sensitive_feature: ArrayLike,
    n_bins: int = 5,
    tolerance: float = 0.1,
) -> CalibrationResult:
    """Compute calibration fairness across sensitive feature groups.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.
    y_prob:
        Predicted probabilities (floats in [0, 1]).
    sensitive_feature:
        Group membership for each sample.
    n_bins:
        Number of equal-width bins (default 5).
    tolerance:
        Maximum acceptable calibration error (default 0.1).

    Returns
    -------
    CalibrationResult
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    groups_arr = np.asarray(sensitive_feature)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    unique_groups = np.unique(groups_arr)

    calibration_by_group: dict[str, dict[str, dict[str, float]]] = {}
    max_error = 0.0

    for g in unique_groups:
        group_key = str(g)
        mask = groups_arr == g
        yt = y_true_arr[mask]
        yp = y_prob_arr[mask]
        calibration_by_group[group_key] = {}

        for i in range(n_bins):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            # Include right edge in last bin
            if i == n_bins - 1:
                in_bin = (yp >= lo) & (yp <= hi)
            else:
                in_bin = (yp >= lo) & (yp < hi)

            bin_label = f"{lo:.1f}-{hi:.1f}"
            if in_bin.any():
                predicted = float(np.mean(yp[in_bin]))
                actual = float(np.mean(yt[in_bin]))
                error = abs(predicted - actual)
                max_error = max(max_error, error)
                calibration_by_group[group_key][bin_label] = {
                    "predicted": predicted,
                    "actual": actual,
                }

    passes = max_error <= tolerance
    status = "PASS" if passes else "FAIL"
    message = (
        f"{status}: max calibration error = {max_error:.4f} "
        f"(tolerance {tolerance})."
    )

    return CalibrationResult(
        calibration_by_group=calibration_by_group,
        max_calibration_error=max_error,
        passes=passes,
        tolerance=tolerance,
        message=message,
    )
