"""Anomaly Detector — flags outlier values in a reference distribution.

Supported methods:
  - ``zscore``  Flags if |z| > threshold.  When std=0, any non-equal value
                is treated as an anomaly.
  - ``iqr``     Flags if value is outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
                The threshold parameter is ignored for this method.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

_SUPPORTED_METHODS = {"zscore", "iqr"}


@dataclass(frozen=True, slots=True)
class AnomalyResult:
    """Result of a single anomaly check."""

    is_anomaly: bool
    score: float
    threshold: float
    method: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        status = "ANOMALY" if self.is_anomaly else "Normal"
        lines = [
            "## Anomaly Detection Result",
            "",
            f"- **Status:** {status}",
            f"- **Method:** {self.method}",
            f"- **Score:** {self.score:.4f}",
            f"- **Threshold:** {self.threshold:.4f}",
        ]
        return "\n".join(lines)


class AnomalyDetector:
    """Detects outliers in a stream of values.

    Parameters
    ----------
    method:
        ``"zscore"`` or ``"iqr"``.
    threshold:
        For ``zscore``: number of standard deviations beyond which a value
        is an anomaly (default 3.0).
        Ignored for ``iqr`` (which always uses the 1.5*IQR rule).

    Raises
    ------
    ValueError
        If *method* is not in ``{"zscore", "iqr"}``.
    """

    def __init__(self, method: str = "zscore", threshold: float = 3.0) -> None:
        if method not in _SUPPORTED_METHODS:
            raise ValueError(
                f"Unknown anomaly method {method!r}. Supported: {sorted(_SUPPORTED_METHODS)}."
            )
        self._method = method
        self._threshold = threshold

    def check(self, values: Any, new_value: float) -> AnomalyResult:
        """Check whether *new_value* is anomalous given *values* as context.

        Parameters
        ----------
        values:
            1-D array-like of reference observations (the baseline population).
        new_value:
            The value to evaluate.

        Returns
        -------
        AnomalyResult
        """
        arr = np.asarray(values, dtype=float).ravel()

        if self._method == "zscore":
            return self._check_zscore(arr, float(new_value))
        else:  # iqr
            return self._check_iqr(arr, float(new_value))

    # ------------------------------------------------------------------
    def _check_zscore(self, arr: np.ndarray, new_value: float) -> AnomalyResult:
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std == 0.0:
            # All values are identical: any deviation is infinitely anomalous
            score = 0.0 if new_value == mean else float("inf")
            is_anomaly = new_value != mean
        else:
            score = abs(new_value - mean) / std
            is_anomaly = score > self._threshold

        return AnomalyResult(
            is_anomaly=bool(is_anomaly),
            score=score if np.isfinite(score) else float(self._threshold + 1),
            threshold=self._threshold,
            method="zscore",
        )

    def _check_iqr(self, arr: np.ndarray, new_value: float) -> AnomalyResult:
        q1 = float(np.percentile(arr, 25))
        q3 = float(np.percentile(arr, 75))
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        is_anomaly = new_value < lower or new_value > upper

        # Score: distance from the nearest fence, normalised by IQR
        if iqr > 0.0:
            if new_value < lower:
                score = (lower - new_value) / iqr
            elif new_value > upper:
                score = (new_value - upper) / iqr
            else:
                score = 0.0
        else:
            # Degenerate: IQR == 0
            score = 0.0 if lower <= new_value <= upper else 1.0

        return AnomalyResult(
            is_anomaly=bool(is_anomaly),
            score=float(score),
            threshold=self._threshold,
            method="iqr",
        )
