"""Tests for LatencyMonitor and LatencyStats."""

from __future__ import annotations

from pyaigov.observe.latency import LatencyMonitor, LatencyStats


def test_latency_stats_to_dict():
    stats = LatencyStats(mean_ms=10.0, p50_ms=9.5, p95_ms=15.0, p99_ms=20.0, count=100)
    d = stats.to_dict()
    assert d["mean_ms"] == 10.0
    assert d["p50_ms"] == 9.5
    assert d["count"] == 100


def test_latency_stats_to_markdown():
    stats = LatencyStats(mean_ms=10.0, p50_ms=9.5, p95_ms=15.0, p99_ms=20.0, count=100)
    md = stats.to_markdown()
    assert "Latency Statistics" in md
    assert "100" in md
    assert "10.00 ms" in md


def test_latency_monitor_empty_stats():
    monitor = LatencyMonitor()
    stats = monitor.stats()
    assert stats.count == 0
    assert stats.mean_ms == 0.0
    assert stats.p50_ms == 0.0
    assert stats.p95_ms == 0.0
    assert stats.p99_ms == 0.0


def test_latency_monitor_record_and_stats():
    monitor = LatencyMonitor()
    for ms in [10.0, 20.0, 30.0, 40.0, 50.0]:
        monitor.record(ms)
    stats = monitor.stats()
    assert stats.count == 5
    assert stats.mean_ms == 30.0
    assert stats.p50_ms == 30.0


def test_latency_monitor_per_endpoint():
    monitor = LatencyMonitor()
    monitor.record(10.0, endpoint="search")
    monitor.record(20.0, endpoint="search")
    monitor.record(100.0, endpoint="upload")
    stats_search = monitor.stats(endpoint="search")
    assert stats_search.count == 2
    assert stats_search.mean_ms == 15.0
    stats_upload = monitor.stats(endpoint="upload")
    assert stats_upload.count == 1
    assert stats_upload.mean_ms == 100.0


def test_latency_monitor_aggregate_all():
    monitor = LatencyMonitor()
    monitor.record(10.0, endpoint="A")
    monitor.record(20.0, endpoint="B")
    monitor.record(30.0, endpoint="A")
    stats = monitor.stats()  # aggregate
    assert stats.count == 3
    assert stats.mean_ms == 20.0


def test_latency_monitor_missing_endpoint():
    monitor = LatencyMonitor()
    monitor.record(10.0, endpoint="existing")
    stats = monitor.stats(endpoint="nonexistent")
    assert stats.count == 0
    assert stats.mean_ms == 0.0


def test_latency_monitor_percentiles():
    monitor = LatencyMonitor()
    # Record 100 values: 1..100
    for i in range(1, 101):
        monitor.record(float(i))
    stats = monitor.stats()
    assert stats.count == 100
    assert abs(stats.p50_ms - 50.5) < 1.0
    assert stats.p95_ms >= 90.0
    assert stats.p99_ms >= 95.0
