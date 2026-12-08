"""scikit-learn integration — fairness audit helpers for sklearn classifiers.

Lazy-imports ``sklearn``; raises ``IntegrationError`` if absent.

Install with::

    pip install pyaigov[sklearn]
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _require_sklearn() -> Any:
    """Return ``sklearn`` or raise ``IntegrationError``."""
    try:
        import sklearn

        return sklearn
    except (ImportError, ModuleNotFoundError) as exc:
        from pyaigov.exceptions import IntegrationError

        raise IntegrationError("scikit-learn is not installed. Install with: pip install pyaigov[sklearn]") from exc


def fairness_audit(
    classifier: Any,
    X: Any,
    y_true: Any,
    sensitive_feature: Any,
    *,
    threshold: float = 0.8,
) -> dict[str, Any]:
    """Run a fairness audit on an sklearn classifier.

    Computes accuracy per group, demographic parity ratio, and disparate impact.

    Parameters
    ----------
    classifier:
        A fitted sklearn-compatible classifier with a ``predict`` method.
    X:
        Feature matrix (array-like).
    y_true:
        True labels (array-like).
    sensitive_feature:
        Array of group labels (one per sample).
    threshold:
        Disparate impact threshold (default 0.8 — the 80 % rule).

    Returns
    -------
    dict
        Keys: ``passed``, ``disparate_impact``, ``demographic_parity_ratio``,
        ``group_stats``, ``threshold``.

    Raises
    ------
    IntegrationError
        If ``scikit-learn`` is not installed.
    """
    _require_sklearn()
    from sklearn.metrics import accuracy_score

    y_pred = np.asarray(classifier.predict(X))
    y_true_arr = np.asarray(y_true)
    sensitive = np.asarray(sensitive_feature)

    groups = np.unique(sensitive)
    group_stats: dict[str, dict[str, float]] = {}
    positive_rates: list[float] = []

    for g in groups:
        mask = sensitive == g
        g_pred = y_pred[mask]
        g_true = y_true_arr[mask]

        acc = float(accuracy_score(g_true, g_pred))
        pos_rate = float(np.mean(g_pred == 1)) if len(g_pred) > 0 else 0.0

        group_stats[str(g)] = {"accuracy": acc, "positive_rate": pos_rate, "n": int(mask.sum())}
        positive_rates.append(pos_rate)

    from pyaigov.fairness import disparate_impact as _di

    di_result = _di(y_pred, sensitive)
    disparate_impact_val = di_result.ratio
    demographic_parity_ratio = di_result.ratio

    passed = disparate_impact_val >= threshold

    return {
        "passed": passed,
        "disparate_impact": disparate_impact_val,
        "demographic_parity_ratio": demographic_parity_ratio,
        "group_stats": group_stats,
        "threshold": threshold,
    }
