"""Demographic parity fairness metric.

Measures whether positive prediction rates are equal across groups.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class DemographicParityResult:
    """Result of a demographic parity computation.

    Attributes
    ----------
    ratio:
        min(group_rate) / max(group_rate). 1.0 means perfect parity.
        ``None`` when only a single group is present.
    passes:
        ``True`` if ratio >= threshold, ``False`` if ratio < threshold,
        ``None`` if the check cannot be performed (e.g. single group).
    group_rates:
        Positive prediction rate for each group.
    privileged_rate:
        Rate of the most-favoured group (highest positive rate).
    unprivileged_rate:
        Rate of the least-favoured group (lowest positive rate).
    threshold:
        The threshold used to determine pass/fail (default 0.8).
    message:
        Human-readable status message.
    """

    ratio: float | None
    passes: bool | None
    group_rates: dict[str, float]
    privileged_rate: float | None
    unprivileged_rate: float | None
    threshold: float
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "## Demographic Parity",
            "",
            f"- **Ratio:** {self.ratio if self.ratio is not None else 'N/A'}",
            f"- **Passes:** {self.passes if self.passes is not None else 'N/A'}",
            f"- **Threshold:** {self.threshold}",
            f"- **Status:** {self.message}",
            "",
            "### Group Rates",
            "",
        ]
        for group, rate in self.group_rates.items():
            lines.append(f"- **{group}:** {rate:.4f}")
        return "\n".join(lines)


def demographic_parity(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_feature: ArrayLike,
    threshold: float = 0.8,
) -> DemographicParityResult:
    """Compute demographic parity across sensitive feature groups.

    Parameters
    ----------
    y_true:
        Ground-truth labels (unused in the ratio computation but accepted
        for API consistency and future calibration use).
    y_pred:
        Model predictions (binary: 0 or 1).
    sensitive_feature:
        Group membership for each sample.
    threshold:
        Minimum acceptable ratio (default 0.8 — the four-fifths rule).

    Returns
    -------
    DemographicParityResult
    """
    y_pred_arr = np.asarray(y_pred)
    groups_arr = np.asarray(sensitive_feature)

    unique_groups = np.unique(groups_arr)

    if len(unique_groups) == 1:
        group = str(unique_groups[0])
        rate = float(np.mean(y_pred_arr == 1))
        return DemographicParityResult(
            ratio=None,
            passes=None,
            group_rates={group: rate},
            privileged_rate=None,
            unprivileged_rate=None,
            threshold=threshold,
            message="Cannot compute parity: only a single group present in sensitive_feature.",
        )

    group_rates: dict[str, float] = {}
    for g in unique_groups:
        mask = groups_arr == g
        group_rates[str(g)] = float(np.mean(y_pred_arr[mask] == 1))

    rates = list(group_rates.values())
    max_rate = max(rates)
    min_rate = min(rates)

    if max_rate == 0.0:
        ratio = 1.0
    else:
        ratio = min_rate / max_rate

    passes = ratio >= threshold

    privileged_group = max(group_rates, key=lambda g: group_rates[g])
    unprivileged_group = min(group_rates, key=lambda g: group_rates[g])

    status = "PASS" if passes else "FAIL"
    message = (
        f"{status}: demographic parity ratio = {ratio:.4f} "
        f"(threshold {threshold}). "
        f"Privileged group '{privileged_group}' rate = {group_rates[privileged_group]:.4f}, "
        f"unprivileged group '{unprivileged_group}' rate = {group_rates[unprivileged_group]:.4f}."
    )

    return DemographicParityResult(
        ratio=ratio,
        passes=passes,
        group_rates=group_rates,
        privileged_rate=group_rates[privileged_group],
        unprivileged_rate=group_rates[unprivileged_group],
        threshold=threshold,
        message=message,
    )
