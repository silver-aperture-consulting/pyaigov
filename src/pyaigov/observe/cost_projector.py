"""Cost projection and budget forecasting for AI pipelines.

Uses numpy linear regression on historical cost data from ``CostTracker``.
No heavy ML dependencies -- numpy only.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from pyaigov.observe.cost_tracker import CostTracker


@dataclass(frozen=True, slots=True)
class CostProjection:
    """Result of a cost projection."""

    projected_total: float
    daily_forecast: list[float]
    confidence_interval: tuple[float, float]  # 95% CI on the total
    trend: Literal["increasing", "stable", "decreasing"]
    growth_rate_pct: float  # daily growth rate as percentage

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict serialization."""
        return {
            "projected_total": self.projected_total,
            "daily_forecast": list(self.daily_forecast),
            "confidence_interval": list(self.confidence_interval),
            "trend": self.trend,
            "growth_rate_pct": self.growth_rate_pct,
        }

    def to_markdown(self) -> str:
        """Human-readable Markdown summary."""
        lines = [
            "## Cost Projection",
            "",
            f"- **Projected total:** ${self.projected_total:.2f}",
            f"- **Trend:** {self.trend}",
            f"- **Growth rate:** {self.growth_rate_pct:.2f}%/day",
            f"- **95% CI:** ${self.confidence_interval[0]:.2f} - ${self.confidence_interval[1]:.2f}",
            f"- **Forecast days:** {len(self.daily_forecast)}",
        ]
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class CostAnomaly:
    """A detected cost anomaly."""

    date: str              # ISO date string
    actual_cost: float
    expected_cost: float
    deviation_sigma: float  # how many std devs from expected
    direction: Literal["above", "below"]

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict serialization."""
        return dataclasses.asdict(self)


@dataclass(frozen=True, slots=True)
class BudgetAlert:
    """Budget overage alert."""

    projected_spend: float
    budget: float
    overage_pct: float           # (projected - budget) / budget * 100
    days_until_exceeded: int | None  # None if already exceeded

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict serialization."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Human-readable Markdown summary."""
        lines = [
            "## Budget Alert",
            "",
            f"- **Projected spend:** ${self.projected_spend:.2f}",
            f"- **Budget:** ${self.budget:.2f}",
            f"- **Overage:** {self.overage_pct:.1f}%",
        ]
        if self.days_until_exceeded is not None:
            lines.append(f"- **Days until exceeded:** {self.days_until_exceeded}")
        else:
            lines.append("- **Status:** Already exceeded")
        return "\n".join(lines)


class CostProjector:
    """Projects future AI costs based on historical usage patterns.

    Uses simple linear regression on daily aggregated costs.
    No heavy ML -- numpy only.

    Parameters
    ----------
    tracker:
        An existing ``CostTracker`` with historical data.
    """

    def __init__(self, tracker: CostTracker) -> None:
        self._tracker = tracker

    def _get_daily_costs(self) -> tuple[list[str], np.ndarray]:
        """Aggregate tracker entries into daily costs.

        Returns
        -------
        tuple[list[str], np.ndarray]
            Sorted date strings and corresponding daily cost totals.
        """
        summary = self._tracker.summary()
        daily: dict[str, float] = defaultdict(float)
        for entry in summary.entries:
            date_str = entry.timestamp.strftime("%Y-%m-%d")
            daily[date_str] += entry.cost

        if not daily:
            return [], np.array([])

        sorted_dates = sorted(daily.keys())
        costs = np.array([daily[d] for d in sorted_dates])
        return sorted_dates, costs

    def _require_min_history(self, costs: np.ndarray, minimum: int = 3) -> None:
        """Raise ValueError if insufficient history."""
        if len(costs) < minimum:
            msg = f"Minimum {minimum} days of history required, got {len(costs)}."
            raise ValueError(msg)

    def _fit_linear(
        self, costs: np.ndarray
    ) -> tuple[float, float, float]:
        """Fit linear trend: y = slope * x + intercept.

        Returns
        -------
        tuple[float, float, float]
            (slope, intercept, residual_std)
        """
        x = np.arange(len(costs), dtype=float)
        coeffs = np.polyfit(x, costs, deg=1)
        slope, intercept = coeffs[0], coeffs[1]

        # Residual standard error
        predicted = slope * x + intercept
        residuals = costs - predicted
        n = len(costs)
        residual_std = float(np.sqrt(np.sum(residuals ** 2) / max(n - 2, 1)))

        return float(slope), float(intercept), residual_std

    def _classify_trend(
        self, slope: float, mean_cost: float
    ) -> Literal["increasing", "stable", "decreasing"]:
        """Classify trend based on slope relative to mean."""
        if mean_cost == 0.0:
            return "stable"
        ratio = slope / mean_cost
        if ratio > 0.01:
            return "increasing"
        if ratio < -0.01:
            return "decreasing"
        return "stable"

    def project_daily(self, days_ahead: int = 30) -> CostProjection:
        """Project daily costs for the next N days.

        Parameters
        ----------
        days_ahead:
            Number of days to project forward. Default 30.

        Returns
        -------
        CostProjection
            Projection with daily forecasts and confidence interval.

        Raises
        ------
        ValueError
            If fewer than 3 days of history are available.
        """
        dates, costs = self._get_daily_costs()
        self._require_min_history(costs, minimum=3)

        slope, intercept, residual_std = self._fit_linear(costs)
        n = len(costs)
        mean_cost = float(np.mean(costs))

        # Project forward
        future_x = np.arange(n, n + days_ahead, dtype=float)
        daily_forecast = [max(0.0, slope * x + intercept) for x in future_x]
        projected_total = sum(daily_forecast)

        # 95% CI on total
        ci_per_day = 1.96 * residual_std
        ci_low = sum(max(0.0, f - ci_per_day) for f in daily_forecast)
        ci_high = sum(f + ci_per_day for f in daily_forecast)

        trend = self._classify_trend(slope, mean_cost)
        growth_rate = (slope / mean_cost * 100) if mean_cost > 0 else 0.0

        return CostProjection(
            projected_total=projected_total,
            daily_forecast=daily_forecast,
            confidence_interval=(ci_low, ci_high),
            trend=trend,
            growth_rate_pct=growth_rate,
        )

    def project_monthly(self, months_ahead: int = 3) -> CostProjection:
        """Project monthly costs by aggregating daily projections.

        Parameters
        ----------
        months_ahead:
            Number of months to project. Default 3.

        Returns
        -------
        CostProjection
            Projection aggregated to monthly granularity.
        """
        return self.project_daily(days_ahead=months_ahead * 30)

    def detect_anomaly(
        self,
        threshold_sigma: float = 2.0,
    ) -> list[CostAnomaly]:
        """Detect days where cost deviated significantly from trend.

        Parameters
        ----------
        threshold_sigma:
            Number of standard deviations above which a point is anomalous.

        Returns
        -------
        list[CostAnomaly]
            Anomalous days with deviation details.
        """
        dates, costs = self._get_daily_costs()
        self._require_min_history(costs, minimum=3)

        slope, intercept, residual_std = self._fit_linear(costs)
        if residual_std == 0.0:
            return []

        anomalies: list[CostAnomaly] = []
        for i, (date, actual) in enumerate(zip(dates, costs, strict=True)):
            expected = slope * i + intercept
            deviation = actual - expected
            sigma = abs(deviation) / residual_std

            if sigma > threshold_sigma:
                anomalies.append(
                    CostAnomaly(
                        date=date,
                        actual_cost=float(actual),
                        expected_cost=expected,
                        deviation_sigma=sigma,
                        direction="above" if deviation > 0 else "below",
                    )
                )

        return anomalies

    def budget_alert(
        self,
        monthly_budget: float,
    ) -> BudgetAlert | None:
        """Check if projected spend will exceed the monthly budget.

        Parameters
        ----------
        monthly_budget:
            Monthly budget in USD.

        Returns
        -------
        BudgetAlert | None
            Alert with details if overage projected, None if within budget.
        """
        dates, costs = self._get_daily_costs()
        self._require_min_history(costs, minimum=3)

        slope, intercept, _ = self._fit_linear(costs)
        n = len(costs)

        # Project 30 days from now
        future_x = np.arange(n, n + 30, dtype=float)
        daily_forecast = [max(0.0, slope * x + intercept) for x in future_x]
        projected = sum(daily_forecast)

        if projected <= monthly_budget:
            return None

        overage_pct = (projected - monthly_budget) / monthly_budget * 100

        # Calculate days until budget exceeded
        daily_budget = monthly_budget / 30.0
        cumulative = 0.0
        days_until: int | None = None
        for day_idx, daily_cost in enumerate(daily_forecast):
            cumulative += daily_cost
            # Compare cumulative against pro-rated budget
            if cumulative > daily_budget * (day_idx + 1):
                days_until = day_idx
                break

        return BudgetAlert(
            projected_spend=projected,
            budget=monthly_budget,
            overage_pct=overage_pct,
            days_until_exceeded=days_until,
        )
