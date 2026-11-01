"""Tests for CLI dashboard module."""

from __future__ import annotations

import numpy as np

from pyaigov.observe.anomaly import AnomalyDetector
from pyaigov.observe.cost_tracker import CostTracker
from pyaigov.observe.dashboard import Dashboard, DashboardSnapshot
from pyaigov.observe.drift import DriftDetector
from pyaigov.observe.latency import LatencyMonitor


def test_dashboard_empty():
    """Dashboard with no data prints 'No data recorded yet.'"""
    dashboard = Dashboard()
    output = dashboard.print_summary()
    assert "No data recorded yet" in output


def test_dashboard_with_cost():
    tracker = CostTracker()
    tracker.track(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, feature="chat")
    dashboard = Dashboard(cost_tracker=tracker)
    output = dashboard.print_summary()
    assert "Cost" in output
    assert "gpt-4o" in output


def test_dashboard_with_latency():
    monitor = LatencyMonitor()
    monitor.record(100.0)
    monitor.record(200.0)
    monitor.record(150.0)
    dashboard = Dashboard(latency_monitor=monitor)
    output = dashboard.print_summary()
    assert "Latency" in output
    assert "P95" in output


def test_dashboard_with_drift():
    dashboard = Dashboard()
    detector = DriftDetector()
    ref = np.random.normal(0, 1, 500)
    cur = np.random.normal(5, 1, 500)
    result = detector.detect(ref, cur, method="ks")
    dashboard.record_drift("feature_x", result)
    output = dashboard.print_summary()
    assert "Drift" in output
    assert "feature_x" in output
    assert "DRIFTED" in output


def test_dashboard_with_anomaly():
    dashboard = Dashboard()
    detector = AnomalyDetector(method="zscore", threshold=2.0)
    values = np.array([10, 11, 10, 12, 11, 10])
    result = detector.check(values, new_value=50)
    dashboard.record_anomaly("response_time", result)
    output = dashboard.print_summary()
    assert "Anomal" in output
    assert "response_time" in output
    assert "ANOMALY" in output


def test_dashboard_snapshot():
    tracker = CostTracker()
    tracker.track(model="gpt-4o-mini", prompt_tokens=100, completion_tokens=50, feature="test")
    monitor = LatencyMonitor()
    monitor.record(50.0)
    dashboard = Dashboard(cost_tracker=tracker, latency_monitor=monitor)
    snap = dashboard.snapshot()
    assert isinstance(snap, DashboardSnapshot)
    assert snap.cost is not None
    assert snap.latency is not None


def test_dashboard_snapshot_to_dict():
    tracker = CostTracker()
    tracker.track(model="gpt-4o", prompt_tokens=100, completion_tokens=50, feature="x")
    dashboard = Dashboard(cost_tracker=tracker)
    snap = dashboard.snapshot()
    d = snap.to_dict()
    assert "cost" in d
    assert d["cost"]["total_cost"] > 0


def test_dashboard_full_integration():
    """All four signals together."""
    tracker = CostTracker()
    tracker.track(model="gpt-4o", prompt_tokens=500, completion_tokens=100, feature="chat")
    monitor = LatencyMonitor()
    monitor.record(120.0)
    monitor.record(80.0)

    dashboard = Dashboard(cost_tracker=tracker, latency_monitor=monitor)

    detector = DriftDetector()
    ref = np.random.normal(0, 1, 200)
    cur = np.random.normal(0, 1, 200)
    dashboard.record_drift("scores", detector.detect(ref, cur, method="psi"))

    ad = AnomalyDetector()
    dashboard.record_anomaly("latency", ad.check(np.array([100, 110, 105, 95, 100]), 102))

    output = dashboard.print_summary()
    assert "Cost" in output
    assert "Latency" in output
    assert "Drift" in output
    assert "Anomal" in output
    assert "pyaigov Observability Dashboard" in output
