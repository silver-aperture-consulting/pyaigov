"""Shared types for pyaigov.

All public result types are frozen dataclasses that implement
`to_dict() -> dict` and `to_markdown() -> str`.
"""

from __future__ import annotations

import dataclasses
import sys
from dataclasses import dataclass
from typing import Any

if sys.version_info >= (3, 11):
    from enum import StrEnum
else:
    from enum import Enum

    class StrEnum(str, Enum):
        """Backport of StrEnum for Python < 3.11."""

        pass


__all__ = ["MetricResult", "StrEnum"]


class Severity(StrEnum):
    """Severity levels for governance flags."""

    INFO = "INFO"
    WARNING = "WARNING"
    VIOLATION = "VIOLATION"
    CRITICAL = "CRITICAL"


@dataclass(frozen=True, slots=True)
class Flag:
    """A single governance flag raised during evaluation."""

    type: str
    severity: Severity
    message: str
    details: dict[str, Any]


@dataclass(frozen=True, slots=True)
class GovernanceResult:
    """Base class for all governance result objects.

    All subclasses must implement `to_dict` and `to_markdown`.
    Subclasses that add fields automatically get correct `to_dict`
    because `dataclasses.asdict` is recursive.
    """

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation of this result."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Return a Markdown-formatted summary of this result."""
        lines: list[str] = ["| Field | Value |", "| --- | --- |"]
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            lines.append(f"| {field.name} | {value} |")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class MetricResult(GovernanceResult):
    """Result of a single metric computation."""

    name: str
    value: float
    threshold: float | None
    passes: bool | None
    details: dict[str, Any]

    def to_markdown(self) -> str:
        """Return a Markdown summary focused on the metric fields."""
        status = "PASS" if self.passes else ("FAIL" if self.passes is False else "N/A")
        lines = [
            f"## Metric: {self.name}",
            "",
            f"- **Value:** {self.value}",
            f"- **Threshold:** {self.threshold if self.threshold is not None else 'N/A'}",
            f"- **Status:** {status}",
        ]
        if self.details:
            lines.append("- **Details:**")
            for k, v in self.details.items():
                lines.append(f"  - {k}: {v}")
        return "\n".join(lines)
