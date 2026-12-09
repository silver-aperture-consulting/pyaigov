"""Tests for cost projection and budget forecasting -- 20+ tests covering
projection accuracy, anomaly detection, budget alerts, and edge cases.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from pyaigov.observe.cost_projector import (
    BudgetAlert,
    CostAnomaly,
    CostProjection,
    CostProjector,
)
from pyaigov.observe.cost_tracker import CostTracker


def _make_tracker_with_costs(daily_costs: list[float]) -> CostTracker:
    """Create a CostTracker with synthetic daily entries.

    Each entry uses a custom pricing model so we control exact costs.
    """
    tracker = CostTracker(pricing={"test-model": (1.0, 0.0)})  # $1/1k prompt tokens
    base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)

    for day_idx, cost in enumerate(daily_costs):
        # To get exactly `cost` USD: need cost * 1000 prompt tokens at $1/1k
        prompt_tokens = int(cost * 1000)
        tracker.track(
            model="test-model",
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            feature="test",
        )
        # Monkey-patch the timestamp on the internal entry for correct dating
        # We access the internal list directly since CostEntry is frozen
        idx = len(tracker._entries) - 1
        old_entry = tracker._entries[idx]
        new_ts = base_time + timedelta(days=day_idx)
        # Create new entry with correct timestamp
        from pyaigov.observe.cost_tracker import CostEntry

        tracker._entries[idx] = CostEntry(
            model=old_entry.model,
            provider=old_entry.provider,
            prompt_tokens=old_entry.prompt_tokens,
            completion_tokens=old_entry.completion_tokens,
            cost=old_entry.cost,
            feature=old_entry.feature,
            timestamp=new_ts,
        )

    return tracker


# ===================================================================
# CostProjection dataclass
# ===================================================================


class TestCostProjection:
    def test_to_dict(self) -> None:
        p = CostProjection(
            projected_total=100.0,
            daily_forecast=[10.0] * 10,
            confidence_interval=(90.0, 110.0),
            trend="stable",
            growth_rate_pct=0.5,
        )
        d = p.to_dict()
        assert d["projected_total"] == 100.0
        assert d["trend"] == "stable"
        assert len(d["daily_forecast"]) == 10

    def test_to_markdown(self) -> None:
        p = CostProjection(
            projected_total=100.0,
            daily_forecast=[10.0] * 10,
            confidence_interval=(90.0, 110.0),
            trend="increasing",
            growth_rate_pct=2.5,
        )
        md = p.to_markdown()
        assert "Cost Projection" in md
        assert "increasing" in md
        assert "$100.00" in md


# ===================================================================
# CostAnomaly dataclass
# ===================================================================


class TestCostAnomaly:
    def test_to_dict(self) -> None:
        a = CostAnomaly(
            date="2026-01-05",
            actual_cost=50.0,
            expected_cost=10.0,
            deviation_sigma=4.0,
            direction="above",
        )
        d = a.to_dict()
        assert d["date"] == "2026-01-05"
        assert d["direction"] == "above"


# ===================================================================
# BudgetAlert dataclass
# ===================================================================


class TestBudgetAlert:
    def test_to_dict(self) -> None:
        b = BudgetAlert(
            projected_spend=150.0,
            budget=100.0,
            overage_pct=50.0,
            days_until_exceeded=10,
        )
        d = b.to_dict()
        assert d["overage_pct"] == 50.0

    def test_to_markdown(self) -> None:
        b = BudgetAlert(
            projected_spend=200.0,
            budget=100.0,
            overage_pct=100.0,
            days_until_exceeded=None,
        )
        md = b.to_markdown()
        assert "Already exceeded" in md

    def test_to_markdown_with_days(self) -> None:
        b = BudgetAlert(
            projected_spend=150.0,
            budget=100.0,
            overage_pct=50.0,
            days_until_exceeded=15,
        )
        md = b.to_markdown()
        assert "15" in md


# ===================================================================
# Projection accuracy
# ===================================================================


class TestProjectionAccuracy:
    def test_constant_cost_stable_trend(self) -> None:
        tracker = _make_tracker_with_costs([10.0] * 10)
        projector = CostProjector(tracker)
        proj = projector.project_daily(days_ahead=5)
        assert proj.trend == "stable"
        # Each day should be ~10.0
        for f in proj.daily_forecast:
            assert f == pytest.approx(10.0, abs=1.0)

    def test_linearly_increasing_cost(self) -> None:
        # costs: 10, 12, 14, 16, 18, 20, 22, 24, 26, 28
        costs = [10.0 + 2.0 * i for i in range(10)]
        tracker = _make_tracker_with_costs(costs)
        projector = CostProjector(tracker)
        proj = projector.project_daily(days_ahead=5)
        assert proj.trend == "increasing"
        assert proj.growth_rate_pct > 0

    def test_decreasing_cost(self) -> None:
        costs = [50.0 - 3.0 * i for i in range(10)]
        tracker = _make_tracker_with_costs(costs)
        projector = CostProjector(tracker)
        proj = projector.project_daily(days_ahead=5)
        assert proj.trend == "decreasing"
        assert proj.growth_rate_pct < 0

    def test_confidence_interval_contains_projected(self) -> None:
        tracker = _make_tracker_with_costs([10.0] * 10)
        projector = CostProjector(tracker)
        proj = projector.project_daily(days_ahead=10)
        assert proj.confidence_interval[0] <= proj.projected_total
        assert proj.confidence_interval[1] >= proj.projected_total

    def test_project_monthly_aggregates(self) -> None:
        tracker = _make_tracker_with_costs([5.0] * 10)
        projector = CostProjector(tracker)
        proj = projector.project_monthly(months_ahead=1)
        # 1 month = 30 days * ~5.0/day = ~150
        assert proj.projected_total == pytest.approx(150.0, abs=20.0)
        assert len(proj.daily_forecast) == 30


# ===================================================================
# Anomaly detection
# ===================================================================


class TestAnomalyDetection:
    def test_spike_detected(self) -> None:
        # Smooth data with a spike on day 5
        costs = [10.0] * 10
        costs[5] = 100.0  # big spike
        tracker = _make_tracker_with_costs(costs)
        projector = CostProjector(tracker)
        anomalies = projector.detect_anomaly(threshold_sigma=2.0)
        assert len(anomalies) >= 1
        dates = [a.date for a in anomalies]
        assert "2026-01-06" in dates  # day 5 (0-indexed) = Jan 6
        spike_anomaly = [a for a in anomalies if a.date == "2026-01-06"][0]
        assert spike_anomaly.direction == "above"
        assert spike_anomaly.deviation_sigma > 2.0

    def test_no_anomalies_in_smooth_data(self) -> None:
        tracker = _make_tracker_with_costs([10.0] * 10)
        projector = CostProjector(tracker)
        anomalies = projector.detect_anomaly(threshold_sigma=2.0)
        assert len(anomalies) == 0

    def test_threshold_sigma_respected(self) -> None:
        costs = [10.0] * 10
        costs[5] = 20.0  # moderate spike
        tracker = _make_tracker_with_costs(costs)
        projector = CostProjector(tracker)
        # With a very high threshold, it shouldn't flag
        anomalies_strict = projector.detect_anomaly(threshold_sigma=10.0)
        anomalies_loose = projector.detect_anomaly(threshold_sigma=1.0)
        assert len(anomalies_strict) <= len(anomalies_loose)


# ===================================================================
# Budget alerts
# ===================================================================


class TestBudgetAlerts:
    def test_under_budget_returns_none(self) -> None:
        tracker = _make_tracker_with_costs([1.0] * 10)
        projector = CostProjector(tracker)
        alert = projector.budget_alert(monthly_budget=1000.0)
        assert alert is None

    def test_over_budget_returns_alert(self) -> None:
        tracker = _make_tracker_with_costs([100.0] * 10)
        projector = CostProjector(tracker)
        alert = projector.budget_alert(monthly_budget=100.0)
        assert alert is not None
        assert alert.projected_spend > alert.budget
        assert alert.overage_pct > 0

    def test_overage_percentage(self) -> None:
        tracker = _make_tracker_with_costs([10.0] * 10)
        projector = CostProjector(tracker)
        alert = projector.budget_alert(monthly_budget=100.0)
        # 30 days * ~10/day = ~300, budget 100 => overage ~200%
        if alert is not None:
            assert alert.overage_pct == pytest.approx(200.0, abs=20.0)


# ===================================================================
# Edge cases
# ===================================================================


class TestEdgeCases:
    def test_no_history_raises(self) -> None:
        tracker = CostTracker()
        projector = CostProjector(tracker)
        with pytest.raises(ValueError, match="Minimum 3 days"):
            projector.project_daily()

    def test_single_day_raises(self) -> None:
        tracker = _make_tracker_with_costs([10.0])
        projector = CostProjector(tracker)
        with pytest.raises(ValueError, match="Minimum 3 days"):
            projector.project_daily()

    def test_two_days_raises(self) -> None:
        tracker = _make_tracker_with_costs([10.0, 20.0])
        projector = CostProjector(tracker)
        with pytest.raises(ValueError, match="Minimum 3 days"):
            projector.project_daily()

    def test_zero_cost_projection(self) -> None:
        tracker = _make_tracker_with_costs([0.0, 0.0, 0.0, 0.0, 0.0])
        projector = CostProjector(tracker)
        proj = projector.project_daily(days_ahead=5)
        assert proj.projected_total == pytest.approx(0.0, abs=0.01)
        assert proj.trend == "stable"

    def test_large_spike_no_overflow(self) -> None:
        costs = [10.0] * 10
        costs[5] = 1_000_000.0
        tracker = _make_tracker_with_costs(costs)
        projector = CostProjector(tracker)
        # Should not raise
        proj = projector.project_daily(days_ahead=5)
        assert proj.projected_total >= 0.0
