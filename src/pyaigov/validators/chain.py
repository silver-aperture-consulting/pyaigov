"""Validator composition -- chain multiple validators into a single pass.

``ValidatorChain`` runs validators sequentially with configurable
``fail_fast`` or ``collect_all`` modes.
"""

from __future__ import annotations

from typing import Any

from pyaigov.validators.base import ValidationResult


class ValidatorChain:
    """Compose multiple validators into a single validation pass.

    Parameters
    ----------
    validators:
        Ordered list of validators to run.
    fail_fast:
        If True (default), stops on first error-severity failure.
        If False, runs all validators and collects all results.
    """

    def __init__(
        self,
        validators: list[Any],  # list[Validator] but Any for duck typing
        fail_fast: bool = True,
    ) -> None:
        self._validators = validators
        self._fail_fast = fail_fast
        self._last_results: list[ValidationResult] = []

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> list[ValidationResult]:
        """Run all validators and return results.

        Parameters
        ----------
        input_text:
            User input prompt (None if output-only validation).
        output_text:
            LLM response text.
        context:
            Optional metadata dict.

        Returns
        -------
        list[ValidationResult]
            Results from each validator that was run.
        """
        results: list[ValidationResult] = []
        for validator in self._validators:
            result = validator.validate(input_text, output_text, context)
            results.append(result)
            if self._fail_fast and not result.valid and result.severity == "error":
                break
        self._last_results = results
        return results

    @property
    def all_passed(self) -> bool:
        """True if the last ``validate()`` call had zero error-severity failures."""
        return all(
            r.valid or r.severity != "error"
            for r in self._last_results
        )
