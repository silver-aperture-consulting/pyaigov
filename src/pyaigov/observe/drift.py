"""Drift Detector — detects distributional shift between reference and current data.

Supported methods:
  - ``psi``  Population Stability Index; drifted when PSI > 0.2.
  - ``ks``   Kolmogorov-Smirnov two-sample test.  Uses ``scipy.stats.ks_2samp``
             when scipy is installed; falls back to a pure-numpy approximation.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Optional scipy import
# ---------------------------------------------------------------------------
try:
    from scipy.stats import ks_2samp as _scipy_ks_2samp

    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Pure-numpy KS approximation
# ---------------------------------------------------------------------------


def _numpy_ks_2samp(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Two-sample KS statistic + approximate p-value using a pure-numpy approach.

    The KS statistic is the maximum absolute difference between the two
    empirical CDFs.  The p-value approximation uses the Kolmogorov distribution
    formula for large samples (equivalent to scipy for n > ~35).
    """
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    combined = np.concatenate([a_sorted, b_sorted])
    combined_sorted = np.sort(combined)

    # Empirical CDF values at each combined sample point
    cdf_a = np.searchsorted(a_sorted, combined_sorted, side="right") / len(a_sorted)
    cdf_b = np.searchsorted(b_sorted, combined_sorted, side="right") / len(b_sorted)

    statistic = float(np.max(np.abs(cdf_a - cdf_b)))

    # Kolmogorov distribution approximation
    n1, n2 = len(a_sorted), len(b_sorted)
    en = np.sqrt(n1 * n2 / (n1 + n2))
    z = (en + 0.12 + 0.11 / en) * statistic

    # p-value via the Kolmogorov Q function (series approximation)
    # Q(z) = 2 * sum_{k=1}^{inf} (-1)^{k-1} * exp(-2*k^2*z^2)
    # Truncate at k=100 for convergence
    ks = np.arange(1, 101)
    p_value = float(2.0 * np.sum((-1.0) ** (ks - 1) * np.exp(-2.0 * ks**2 * z**2)))
    p_value = max(0.0, min(1.0, p_value))

    return statistic, p_value


# ---------------------------------------------------------------------------
# PSI implementation
# ---------------------------------------------------------------------------


def _compute_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index.

    Bins both arrays on the reference distribution's quantile edges,
    then computes PSI = sum((cur% - ref%) * ln(cur% / ref%)).
    """
    # Define bin edges from reference quantiles
    percentiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.percentile(reference, percentiles)
    # Ensure strictly increasing edges (degenerate data guard)
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 2:
        return 0.0

    ref_counts, _ = np.histogram(reference, bins=bin_edges)
    cur_counts, _ = np.histogram(current, bins=bin_edges)

    # Normalize to proportions; add small epsilon to avoid log(0) / division by 0
    eps = 1e-8
    ref_pct = (ref_counts / len(reference)) + eps
    cur_pct = (cur_counts / len(current)) + eps

    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi


# ---------------------------------------------------------------------------
# Result + Detector
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DriftResult:
    """Result of a distributional drift check."""

    statistic: float
    p_value: float
    drifted: bool
    method: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        status = "DRIFT DETECTED" if self.drifted else "No Drift"
        lines = [
            "## Drift Detection Result",
            "",
            f"- **Status:** {status}",
            f"- **Method:** {self.method}",
            f"- **Statistic:** {self.statistic:.6f}",
            f"- **p-value:** {self.p_value:.6f}",
        ]
        return "\n".join(lines)


class DriftDetector:
    """Detects distributional drift between a reference and current dataset.

    Parameters
    ----------
    psi_threshold:
        PSI value above which drift is flagged (default 0.2).
    ks_alpha:
        KS test significance level (default 0.05).

    Usage::

        detector = DriftDetector()
        result = detector.detect(reference_array, current_array, method="ks")
    """

    def __init__(
        self,
        psi_threshold: float = 0.2,
        ks_alpha: float = 0.05,
    ) -> None:
        self._PSI_THRESHOLD = psi_threshold
        self._KS_ALPHA = ks_alpha

    def detect(
        self,
        reference: Any,
        current: Any,
        method: str = "psi",
    ) -> DriftResult:
        """Run the specified drift test.

        Parameters
        ----------
        reference:
            1-D array-like of reference (baseline) values.
        current:
            1-D array-like of current (production) values.
        method:
            ``"psi"`` for Population Stability Index or ``"ks"`` for the
            Kolmogorov-Smirnov two-sample test.

        Returns
        -------
        DriftResult

        Raises
        ------
        ValueError
            If *method* is not ``"psi"`` or ``"ks"``.
        """
        ref = np.asarray(reference, dtype=float).ravel()
        cur = np.asarray(current, dtype=float).ravel()

        if method == "psi":
            statistic = _compute_psi(ref, cur)
            # PSI has no classical p-value; use a proxy: 1 - min(psi/threshold, 1)
            p_value = max(0.0, 1.0 - statistic / self._PSI_THRESHOLD)
            drifted = statistic > self._PSI_THRESHOLD

        elif method == "ks":
            if _HAS_SCIPY:
                ks_result = _scipy_ks_2samp(ref, cur)
                statistic = float(ks_result.statistic)
                p_value = float(ks_result.pvalue)
            else:
                statistic, p_value = _numpy_ks_2samp(ref, cur)
            drifted = p_value < self._KS_ALPHA

        else:
            raise ValueError(f"Unknown drift method {method!r}. Supported: 'psi', 'ks'.")

        return DriftResult(
            statistic=statistic,
            p_value=p_value,
            drifted=drifted,
            method=method,
        )
