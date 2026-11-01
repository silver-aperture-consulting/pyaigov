"""Guardrail Pipeline — chains safety checks into a single pipeline.

Pipeline behaviour:
  - Steps are applied in order.
  - ``PromptGuard`` and ``JailbreakDetector`` are *blocking* steps:
    if they return a blocked result, the pipeline stops and returns
    ``GuardrailResult(passed=False, blocked_by=<step_name>, ...)``.
  - ``PiiScrubber`` is a *non-blocking* step: it scrubs text in-place
    and continues.
  - Any other callable step is called with the current text; if it has a
    ``.blocked`` attribute that is ``True``, it is treated as a blocker.

Default pipeline (via ``GuardrailPipeline.default()``):
  PromptGuard → JailbreakDetector → PiiScrubber

Uses only Python stdlib; no third-party dependencies.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class GuardrailResult:
    """Result of a guardrail pipeline check.

    Implements ``to_dict()`` and ``to_markdown()`` directly.
    """

    passed: bool
    blocked_by: str | None
    flags: list[Any]
    scrubbed_text: str | None

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Return a Markdown summary of the guardrail result."""
        status = "PASSED" if self.passed else f"BLOCKED by {self.blocked_by}"
        lines: list[str] = [
            "## Guardrail Pipeline Result",
            "",
            f"- **Status:** {status}",
            f"- **Passed:** {self.passed}",
            f"- **Blocked by:** {self.blocked_by or 'N/A'}",
            f"- **Flags:** {len(self.flags)}",
            f"- **Scrubbed text:** `{self.scrubbed_text}`",
        ]
        if self.flags:
            lines.append("")
            lines.append("### Flags")
            for flag in self.flags:
                lines.append(f"- `{flag}`")
        return "\n".join(lines)


def _step_name(step: object) -> str:
    """Return a display name for *step*."""
    return type(step).__name__


class GuardrailPipeline:
    """A chain of safety checks applied to text.

    Parameters
    ----------
    steps:
        Ordered list of step objects.  Recognised step types:
        - ``PromptGuard``: called via ``.check(text)``; blocking if ``.blocked``.
        - ``JailbreakDetector``: called via ``.check(text)``; blocking if ``.blocked``.
        - ``PiiScrubber``: called via ``.scrub(text)``; non-blocking; updates text.
        - Any other callable: called with the current text string.
    """

    def __init__(self, steps: list[Any]) -> None:
        self._steps = steps

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def default(cls) -> "GuardrailPipeline":
        """Create the default pipeline: PromptGuard → JailbreakDetector → PiiScrubber."""
        from pyaigov.safety.jailbreak import JailbreakDetector
        from pyaigov.safety.pii_scrubber import PiiScrubber
        from pyaigov.safety.prompt_injection import PromptGuard

        return cls(steps=[PromptGuard(), JailbreakDetector(), PiiScrubber()])

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_input(self, text: str) -> GuardrailResult:
        """Run the pipeline on input *text*."""
        return self._run(text)

    def check_output(self, text: str, context: str | None = None) -> GuardrailResult:
        """Run the pipeline on output *text* (context is unused by default steps)."""
        return self._run(text)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run(self, text: str) -> GuardrailResult:
        """Execute each step in order, returning early if blocked."""
        from pyaigov.safety.jailbreak import JailbreakDetector
        from pyaigov.safety.pii_scrubber import PiiScrubber
        from pyaigov.safety.prompt_injection import PromptGuard

        current_text = text
        all_flags: list[Any] = []

        for step in self._steps:
            name = _step_name(step)

            if isinstance(step, (PromptGuard, JailbreakDetector)):
                result = step.check(current_text)
                all_flags.extend(result.flags)
                if result.blocked:
                    return GuardrailResult(
                        passed=False,
                        blocked_by=name,
                        flags=all_flags,
                        scrubbed_text=current_text,
                    )

            elif isinstance(step, PiiScrubber):
                scrub_result = step.scrub(current_text)
                current_text = scrub_result.scrubbed_text
                # Non-blocking; continue regardless

            else:
                # Generic callable step
                result = step(current_text)
                if hasattr(result, "blocked") and result.blocked:
                    flags = list(getattr(result, "flags", []))
                    all_flags.extend(flags)
                    return GuardrailResult(
                        passed=False,
                        blocked_by=name,
                        flags=all_flags,
                        scrubbed_text=current_text,
                    )
                if hasattr(result, "flags"):
                    all_flags.extend(result.flags)

        return GuardrailResult(
            passed=True,
            blocked_by=None,
            flags=all_flags,
            scrubbed_text=current_text,
        )
