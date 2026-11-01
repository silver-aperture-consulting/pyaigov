"""Intersectional fairness audit.

Computes demographic parity for every combination of sensitive feature
values (Cartesian product) and flags worst-performing intersections.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from pyaigov.types import Flag, MetricResult, Severity


@dataclass(frozen=True, slots=True)
class IntersectionalResult:
    """Result of an intersectional fairness audit.

    Attributes
    ----------
    group_results:
        Maps each group combination tuple to a ``MetricResult`` with the
        positive prediction rate and comparison to the overall rate.
    worst_group:
        The group combination with the lowest positive prediction rate.
    flags:
        Flags raised for groups that perform significantly below average.
    feature_names:
        Ordered list of feature names (keys of ``sensitive_features``).
    message:
        Human-readable summary.
    """

    group_results: dict[tuple[str, ...], MetricResult]
    worst_group: tuple[str, ...]
    flags: list[Flag]
    feature_names: list[str]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_results": {
                str(k): dataclasses.asdict(v)
                for k, v in self.group_results.items()
            },
            "worst_group": list(self.worst_group),
            "flags": [dataclasses.asdict(f) for f in self.flags],
            "feature_names": self.feature_names,
            "message": self.message,
        }

    def to_markdown(self) -> str:
        lines = [
            "## Intersectional Audit",
            "",
            f"- **Worst Group:** {self.worst_group}",
            f"- **Status:** {self.message}",
            "",
            "### Group Results",
            "",
            "| Group | Positive Rate | Passes |",
            "| --- | --- | --- |",
        ]
        for group, metric in sorted(
            self.group_results.items(), key=lambda kv: kv[1].value
        ):
            passes_str = str(metric.passes) if metric.passes is not None else "N/A"
            lines.append(f"| {group} | {metric.value:.4f} | {passes_str} |")
        if self.flags:
            lines += ["", "### Flags", ""]
            for flag in self.flags:
                lines.append(f"- **[{flag.severity}]** {flag.message}")
        return "\n".join(lines)


def intersectional_audit(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    sensitive_features: dict[str, ArrayLike],
    flag_threshold: float = 0.8,
) -> IntersectionalResult:
    """Audit fairness across all intersections of sensitive features.

    Parameters
    ----------
    y_true:
        Ground-truth labels (accepted for API consistency).
    y_pred:
        Model binary predictions.
    sensitive_features:
        Mapping of feature name -> array of group labels.
    flag_threshold:
        Groups with positive rate < flag_threshold * overall_rate are flagged.

    Returns
    -------
    IntersectionalResult
    """
    y_pred_arr = np.asarray(y_pred)
    feature_names = list(sensitive_features.keys())
    feature_arrays = [np.asarray(sensitive_features[k]) for k in feature_names]

    # Build unique values per feature
    unique_values = [list(np.unique(arr)) for arr in feature_arrays]

    overall_rate = float(np.mean(y_pred_arr == 1))

    group_results: dict[tuple[str, ...], MetricResult] = {}

    for combo in product(*unique_values):
        # Boolean mask for all samples in this intersection
        mask = np.ones(len(y_pred_arr), dtype=bool)
        for arr, val in zip(feature_arrays, combo):
            mask &= arr == val

        if not mask.any():
            continue

        rate = float(np.mean(y_pred_arr[mask] == 1))
        passes: bool | None = None
        if overall_rate > 0:
            ratio = rate / overall_rate
            passes = ratio >= flag_threshold

        group_key = tuple(str(v) for v in combo)
        group_results[group_key] = MetricResult(
            name="positive_rate",
            value=rate,
            threshold=overall_rate * flag_threshold,
            passes=passes,
            details={
                "n_samples": int(mask.sum()),
                "overall_rate": overall_rate,
            },
        )

    if not group_results:
        return IntersectionalResult(
            group_results={},
            worst_group=(),
            flags=[],
            feature_names=feature_names,
            message="No group combinations found.",
        )

    worst_group = min(group_results, key=lambda k: group_results[k].value)

    flags: list[Flag] = []
    for group, metric in group_results.items():
        if metric.passes is False:
            flags.append(
                Flag(
                    type="intersectional_disparity",
                    severity=Severity.WARNING,
                    message=(
                        f"Group {group} has positive rate {metric.value:.4f}, "
                        f"below {flag_threshold * 100:.0f}% of overall rate "
                        f"{overall_rate:.4f}."
                    ),
                    details={
                        "group": list(group),
                        "rate": metric.value,
                        "overall_rate": overall_rate,
                    },
                )
            )

    message = (
        f"Intersectional audit complete: {len(group_results)} group combinations, "
        f"{len(flags)} disparity flags. Worst group: {worst_group} "
        f"(rate = {group_results[worst_group].value:.4f})."
    )

    return IntersectionalResult(
        group_results=group_results,
        worst_group=worst_group,
        flags=flags,
        feature_names=feature_names,
        message=message,
    )
