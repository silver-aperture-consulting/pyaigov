"""Foundation types for the validators module.

Provides ``ValidationResult`` (frozen dataclass) and the ``Validator`` protocol
that all validators must satisfy.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Immutable result from a single validator run."""

    valid: bool
    validator_name: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    severity: Literal["error", "warning", "info"] = "error"

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict serialization."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Human-readable Markdown summary."""
        status = "PASS" if self.valid else "FAIL"
        lines = [
            f"## Validation: {self.validator_name}",
            "",
            f"- **Status:** {status}",
            f"- **Severity:** {self.severity}",
            f"- **Message:** {self.message}",
        ]
        if self.details:
            lines.append("- **Details:**")
            for k, v in self.details.items():
                lines.append(f"  - {k}: {v}")
        return "\n".join(lines)


@runtime_checkable
class Validator(Protocol):
    """Protocol that all validators must satisfy."""

    name: str

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate a single input/output pair.

        Parameters
        ----------
        input_text:
            The user's input prompt (None if validating output only).
        output_text:
            The LLM's response text.
        context:
            Optional metadata -- RAG source chunks, conversation history,
            system prompt, etc.

        Returns
        -------
        ValidationResult
            Immutable result with pass/fail, message, and details.
        """
        ...
