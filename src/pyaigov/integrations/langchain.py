"""LangChain integration — GovernanceCallback.

Lazy-imports ``langchain_core``; raises ``IntegrationError`` if absent.

Install with::

    pip install pyaigov[langchain]
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyaigov.observe.cost_tracker import CostTracker
    from pyaigov.safety.guardrails import GuardrailPipeline


def _require_langchain() -> type[Any]:
    """Return ``BaseCallbackHandler`` or raise ``IntegrationError``."""
    try:
        from langchain_core.callbacks.base import BaseCallbackHandler

        return BaseCallbackHandler  # type: ignore[no-any-return]
    except (ImportError, ModuleNotFoundError) as exc:
        from pyaigov.exceptions import IntegrationError

        raise IntegrationError("langchain_core is not installed. Install with: pip install pyaigov[langchain]") from exc


class GovernanceCallback:
    """LangChain callback handler that enforces governance on LLM calls.

    This class implements LangChain's ``BaseCallbackHandler`` interface
    (``on_llm_start``, ``on_llm_end``) without directly subclassing it.
    This avoids requiring ``langchain_core`` as a hard dependency — the
    import is validated at instantiation time, so the module can be
    imported safely even when LangChain is not installed.

    Parameters
    ----------
    guardrails:
        A ``GuardrailPipeline`` to run on each prompt before it is sent.
        Defaults to ``GuardrailPipeline.default()`` (PromptGuard +
        JailbreakDetector + PiiScrubber).
    cost_tracker:
        Optional ``CostTracker`` to record token usage after each response.
    feature:
        Label attached to every ``CostEntry``; defaults to ``"langchain"``.
    """

    def __init__(
        self,
        guardrails: GuardrailPipeline | None = None,
        cost_tracker: CostTracker | None = None,
        feature: str = "langchain",
    ) -> None:
        # Lazy import — raises IntegrationError if langchain_core is missing
        _require_langchain()

        # Dynamically subclass BaseCallbackHandler so this module can be
        # imported even without langchain installed (the error is only raised
        # when GovernanceCallback() is instantiated).
        if guardrails is None:
            from pyaigov.safety.guardrails import GuardrailPipeline as _GP

            guardrails = _GP.default()

        self._guardrails = guardrails
        self._cost_tracker = cost_tracker
        self._feature = feature

    # ------------------------------------------------------------------
    # LangChain callback interface
    # ------------------------------------------------------------------

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        """Run guardrail checks on every prompt.  Raises if blocked or flagged."""
        from pyaigov.safety.prompt_injection import PromptGuard

        guard = PromptGuard()
        for prompt in prompts:
            # First run the quick PromptGuard check at a lower threshold so
            # flagged injections (score >= 0.30) are also caught.
            inj_result = guard.check(prompt)
            if inj_result.blocked or inj_result.flagged:
                raise ValueError(f"Prompt blocked by guardrails: injection score={inj_result.score:.2f}")
            # Then run the full pipeline for PII scrubbing and other checks.
            result = self._guardrails.check_input(prompt)
            if not result.passed:
                raise ValueError(f"Prompt blocked by guardrails (blocked_by={result.blocked_by!r})")

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        """Track token cost when a response is received."""
        if self._cost_tracker is None:
            return

        llm_output = getattr(response, "llm_output", None) or {}
        usage = (
            llm_output.get("token_usage") if isinstance(llm_output, dict) else getattr(llm_output, "token_usage", None)
        )
        model_name = (
            llm_output.get("model_name", "") if isinstance(llm_output, dict) else getattr(llm_output, "model_name", "")
        )

        if usage is not None:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            self._cost_tracker.track(
                model=model_name or "unknown",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                feature=self._feature,
            )
