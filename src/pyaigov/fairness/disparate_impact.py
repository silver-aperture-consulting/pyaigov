"""Disparate impact fairness metric.

Measures whether selection rates are equal across groups (y_pred only).
Includes the explicit four-fifths (80%) rule flag.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class DisparateImpactResult:
    """Result of a disparate impact computation.

    Attributes
    ----------
    ratio:
        min(selection_rate) / max(selection_rate) across groups.
    passes:
        True if ratio >= 0.8 (four-fifths rule).
    four_fifths_rule:
        Explicit flag for the four-fifths rule (alias for passes at
        the 0.8 threshold; always reflects ratio >= 0.8 regardless of
        any custom threshold argument).
    selection_rates:
        Selection rate per group.
    message:
        Human-readable status message.
    """

    ratio: float
    passes: bool
    four_fifths_rule: bool
    selection_rates: dict[str, float]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "## Disparate Impact",
            "",
            f"- **Ratio:** {self.ratio:.4f}",
            f"- **Passes:** {self.passes}",
            f"- **Four-Fifths Rule:** {self.four_fifths_rule}",
            f"- **Status:** {self.message}",
            "",
            "### Selection Rates by Group",
            "",
        ]
        for group, rate in self.selection_rates.items():
            lines.append(f"- **{group}:** {rate:.4f}")
        return "\n".join(lines)


def disparate_impact(
    y_pred: ArrayLike,
    sensitive_feature: ArrayLike,
) -> DisparateImpactResult:
    """Compute disparate impact ratio across sensitive feature groups.

    Parameters
    ----------
    y_pred:
        Model binary predictions (selection decisions).
    sensitive_feature:
        Group membership for each sample.

    Returns
    -------
    DisparateImpactResult
    """
    y_pred_arr = np.asarray(y_pred)
    groups_arr = np.asarray(sensitive_feature)

    unique_groups = np.unique(groups_arr)

    selection_rates: dict[str, float] = {}
    for g in unique_groups:
        mask = groups_arr == g
        selection_rates[str(g)] = float(np.mean(y_pred_arr[mask] == 1))

    rates = list(selection_rates.values())
    max_rate = max(rates)
    min_rate = min(rates)

    if max_rate == 0.0:
        ratio = 1.0
    else:
        ratio = min_rate / max_rate

    four_fifths_rule = ratio >= 0.8
    passes = four_fifths_rule

    status = "PASS" if passes else "FAIL"
    message = (
        f"{status}: disparate impact ratio = {ratio:.4f}. "
        f"Four-fifths rule {'satisfied' if four_fifths_rule else 'violated'}."
    )

    return DisparateImpactResult(
        ratio=ratio,
        passes=passes,
        four_fifths_rule=four_fifths_rule,
        selection_rates=selection_rates,
        message=message,
    )
