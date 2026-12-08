"""Latency Monitor — records endpoint durations and computes percentile stats.

Uses ``numpy.percentile`` for p50/p95/p99 calculations.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Percentile latency statistics for a set of recorded durations."""

    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    count: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        lines = [
            "## Latency Statistics",
            "",
            f"- **Count:** {self.count}",
            f"- **Mean:** {self.mean_ms:.2f} ms",
            f"- **p50:** {self.p50_ms:.2f} ms",
            f"- **p95:** {self.p95_ms:.2f} ms",
            f"- **p99:** {self.p99_ms:.2f} ms",
        ]
        return "\n".join(lines)


class LatencyMonitor:
    """Records per-endpoint latency durations and computes percentile stats.

    Parameters
    ----------
    (none) — all state is accumulated via :meth:`record`.
    """

    __slots__ = ("_durations", "_all")

    def __init__(self) -> None:
        # endpoint -> list of durations in ms
        self._durations: dict[str, list[float]] = {}
        self._all: list[float] = []

    def record(self, duration_ms: float, endpoint: str = "") -> None:
        """Record a single latency observation.

        Parameters
        ----------
        duration_ms:
            Observed duration in milliseconds.
        endpoint:
            Optional endpoint label for per-endpoint statistics.
        """
        self._all.append(duration_ms)
        if endpoint not in self._durations:
            self._durations[endpoint] = []
        self._durations[endpoint].append(duration_ms)

    def stats(self, endpoint: str | None = None) -> LatencyStats:
        """Compute latency statistics.

        Parameters
        ----------
        endpoint:
            If given, return stats only for that endpoint.
            If *None*, aggregate across all recorded durations.

        Returns
        -------
        LatencyStats
        """
        data = self._durations.get(endpoint, []) if endpoint is not None else self._all

        if not data:
            return LatencyStats(mean_ms=0.0, p50_ms=0.0, p95_ms=0.0, p99_ms=0.0, count=0)

        arr = np.array(data, dtype=float)
        return LatencyStats(
            mean_ms=float(np.mean(arr)),
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=float(np.percentile(arr, 99)),
            count=len(data),
        )
