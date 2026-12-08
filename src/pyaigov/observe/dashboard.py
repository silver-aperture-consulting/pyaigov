"""CLI dashboard for real-time AI pipeline monitoring.

Renders a terminal-based summary of cost, latency, drift, and anomaly
metrics. No external dependencies — uses only stdlib print formatting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pyaigov.observe.anomaly import AnomalyDetector, AnomalyResult
from pyaigov.observe.cost_tracker import CostSummary, CostTracker
from pyaigov.observe.drift import DriftDetector, DriftResult
from pyaigov.observe.latency import LatencyMonitor, LatencyStats


@dataclass
class DashboardSnapshot:
    """A point-in-time snapshot of all monitored metrics.

    Attributes:
        cost: Cost summary from the tracker (None if no tracker).
        latency: Latency stats (None if no monitor).
        drift_results: Named drift results (empty if none computed).
        anomaly_results: Named anomaly results (empty if none computed).
    """

    cost: CostSummary | None = None
    latency: LatencyStats | None = None
    drift_results: dict[str, DriftResult] | None = None
    anomaly_results: dict[str, AnomalyResult] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        if self.cost is not None:
            d["cost"] = self.cost.to_dict()
        if self.latency is not None:
            d["latency"] = self.latency.to_dict()
        if self.drift_results:
            d["drift"] = {k: v.to_dict() for k, v in self.drift_results.items()}
        if self.anomaly_results:
            d["anomalies"] = {k: v.to_dict() for k, v in self.anomaly_results.items()}
        return d


class Dashboard:
    """CLI dashboard that aggregates observability signals.

    Example::

        from pyaigov.observe import CostTracker, LatencyMonitor, Dashboard

        tracker = CostTracker()
        monitor = LatencyMonitor()
        dashboard = Dashboard(cost_tracker=tracker, latency_monitor=monitor)

        # ... track costs and latencies ...

        dashboard.print_summary()
    """

    __slots__ = (
        "_cost_tracker",
        "_latency_monitor",
        "_drift_detector",
        "_anomaly_detector",
        "_drift_results",
        "_anomaly_results",
    )

    def __init__(
        self,
        cost_tracker: CostTracker | None = None,
        latency_monitor: LatencyMonitor | None = None,
        drift_detector: DriftDetector | None = None,
        anomaly_detector: AnomalyDetector | None = None,
    ) -> None:
        self._cost_tracker = cost_tracker
        self._latency_monitor = latency_monitor
        self._drift_detector = drift_detector
        self._anomaly_detector = anomaly_detector
        self._drift_results: dict[str, DriftResult] = {}
        self._anomaly_results: dict[str, AnomalyResult] = {}

    def snapshot(self) -> DashboardSnapshot:
        """Capture a point-in-time snapshot of all tracked metrics."""
        cost = self._cost_tracker.summary() if self._cost_tracker else None
        latency = self._latency_monitor.stats() if self._latency_monitor else None
        return DashboardSnapshot(
            cost=cost,
            latency=latency,
            drift_results=dict(self._drift_results) if self._drift_results else None,
            anomaly_results=dict(self._anomaly_results) if self._anomaly_results else None,
        )

    def record_drift(self, name: str, result: DriftResult) -> None:
        """Record a named drift detection result for dashboard display."""
        self._drift_results[name] = result

    def record_anomaly(self, name: str, result: AnomalyResult) -> None:
        """Record a named anomaly detection result for dashboard display."""
        self._anomaly_results[name] = result

    def print_summary(self) -> str:
        """Build a formatted CLI summary and return it as a string.

        The caller is responsible for printing or logging the output.
        """
        lines: list[str] = []
        sep = "=" * 60
        lines.append(sep)
        lines.append("  pyaigov Observability Dashboard")
        lines.append(sep)

        snap = self.snapshot()

        # Cost section
        if snap.cost is not None:
            lines.append("")
            lines.append("--- Cost ---")
            lines.append(f"  Total: ${snap.cost.total_cost:.6f}")
            lines.append(f"  Calls: {len(snap.cost.entries)}")
            for model, cost in sorted(snap.cost.by_model.items()):
                lines.append(f"    {model}: ${cost:.6f}")

        # Latency section
        if snap.latency is not None:
            lines.append("")
            lines.append("--- Latency ---")
            lines.append(f"  Mean:  {snap.latency.mean_ms:.1f}ms")
            lines.append(f"  P50:   {snap.latency.p50_ms:.1f}ms")
            lines.append(f"  P95:   {snap.latency.p95_ms:.1f}ms")
            lines.append(f"  P99:   {snap.latency.p99_ms:.1f}ms")
            lines.append(f"  Count: {snap.latency.count}")

        # Drift section
        if snap.drift_results:
            lines.append("")
            lines.append("--- Drift ---")
            for name, dr in snap.drift_results.items():
                status = "DRIFTED" if dr.drifted else "stable"
                lines.append(f"  {name}: {status} (stat={dr.statistic:.4f}, p={dr.p_value:.4f})")

        # Anomaly section
        if snap.anomaly_results:
            lines.append("")
            lines.append("--- Anomalies ---")
            for name, ar in snap.anomaly_results.items():
                status = "ANOMALY" if ar.is_anomaly else "normal"
                lines.append(f"  {name}: {status} (score={ar.score:.4f}, threshold={ar.threshold:.2f})")

        if not any([snap.cost, snap.latency, snap.drift_results, snap.anomaly_results]):
            lines.append("")
            lines.append("  No data recorded yet.")

        lines.append("")
        lines.append(sep)

        output = "\n".join(lines)
        return output
