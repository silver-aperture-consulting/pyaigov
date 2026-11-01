"""Equalized odds fairness metric.

Measures whether TPR and FPR are equal across groups.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class EqualizedOddsResult:
    """Result of an equalized odds computation.

    Attributes
    ----------
    tpr_ratio:
        min(TPR) / max(TPR) across groups.
    fpr_ratio:
        min(FPR) / max(FPR) across groups. 1.0 when all FPRs are 0.
    passes:
        True if both tpr_ratio and fpr_ratio >= threshold.
    tpr_by_group:
        True positive rate per group.
    fpr_by_group:
        False positive rate per group.
    threshold:
        Minimum acceptable ratio.
    message:
        Human-readable status message.
    """

    tpr_ratio: float
    fpr_ratio: float
    passes: bool
    tpr_by_group: dict[str, float]
    fpr_by_group: dict[str, float]
    threshold: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "## Equalized Odds",
            "",
            f"- **TPR Ratio:** {self.tpr_ratio:.4f}",
            f"- **FPR Ratio:** {self.fpr_ratio:.4f}",
            f"- **Passes:** {self.passes}",
            f"- **Threshold:** {self.threshold}",
            f"- **Status:** {self.message}",
            "",
            "### TPR by Group",
            "",
        ]
        for group, rate in self.tpr_by_group.items():
            lines.append(f"- **{group}:** {rate:.4f}")
        lines += ["", "### FPR by Group", ""]
        for group, rate in self.fpr_by_group.items():
            lines.append(f"- **{group}:** {rate:.4f}")
        return "\n".join(lines)


def _safe_ratio(min_val: float, max_val: float) -> float:
    """Return min/max ratio; 1.0 if max is 0 (both are 0 => equal)."""
    if max_val == 0.0:
        return 1.0
    return min_val / max_val


def equalized_odds(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_feature: ArrayLike,
    threshold: float = 0.8,
) -> EqualizedOddsResult:
    """Compute equalized odds across sensitive feature groups.

    Parameters
    ----------
    y_true:
        Ground-truth binary labels.
    y_pred:
        Model binary predictions.
    sensitive_feature:
        Group membership for each sample.
    threshold:
        Minimum acceptable ratio for both TPR and FPR (default 0.8).

    Returns
    -------
    EqualizedOddsResult
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    groups_arr = np.asarray(sensitive_feature)

    unique_groups = np.unique(groups_arr)

    tpr_by_group: dict[str, float] = {}
    fpr_by_group: dict[str, float] = {}

    for g in unique_groups:
        mask = groups_arr == g
        yt = y_true_arr[mask]
        yp = y_pred_arr[mask]

        positives = yt == 1
        negatives = yt == 0

        tpr = float(np.mean(yp[positives] == 1)) if positives.any() else 0.0
        fpr = float(np.mean(yp[negatives] == 1)) if negatives.any() else 0.0

        tpr_by_group[str(g)] = tpr
        fpr_by_group[str(g)] = fpr

    tpr_values = list(tpr_by_group.values())
    fpr_values = list(fpr_by_group.values())

    tpr_ratio = _safe_ratio(min(tpr_values), max(tpr_values))
    fpr_ratio = _safe_ratio(min(fpr_values), max(fpr_values))

    passes = tpr_ratio >= threshold and fpr_ratio >= threshold
    status = "PASS" if passes else "FAIL"
    message = (
        f"{status}: TPR ratio = {tpr_ratio:.4f}, FPR ratio = {fpr_ratio:.4f} "
        f"(threshold {threshold})."
    )

    return EqualizedOddsResult(
        tpr_ratio=tpr_ratio,
        fpr_ratio=fpr_ratio,
        passes=passes,
        tpr_by_group=tpr_by_group,
        fpr_by_group=fpr_by_group,
        threshold=threshold,
        message=message,
    )
