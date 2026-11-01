"""Anthropic integration — GovernedAnthropic wrapper and ``governed_anthropic`` factory.

Lazy-imports ``anthropic``; raises ``IntegrationError`` if absent.

Install with::

    pip install pyaigov[anthropic]
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyaigov.observe.cost_tracker import CostTracker
    from pyaigov.safety.guardrails import GuardrailPipeline


def _require_anthropic() -> None:
    """Raise ``IntegrationError`` if ``anthropic`` is not installed."""
    try:
        import anthropic as _anthropic  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        from pyaigov.exceptions import IntegrationError

        raise IntegrationError(
            "anthropic is not installed. "
            "Install with: pip install pyaigov[anthropic]"
        )


class _GovernedMessages:
    """Proxy for ``client.messages`` that enforces governance."""

    def __init__(
        self,
        messages_api: Any,
        guardrails: GuardrailPipeline | None,
        cost_tracker: CostTracker | None,
        feature: str,
    ) -> None:
        self._messages_api = messages_api
        self._guardrails = guardrails
        self._cost_tracker = cost_tracker
        self._feature = feature

    def create(self, **kwargs: Any) -> Any:
        """Intercept an Anthropic ``messages.create`` call."""
        # --- Pre-call: guardrail check ---
        if self._guardrails is not None:
            from pyaigov.safety.prompt_injection import PromptGuard

            guard = PromptGuard()
            messages: list[dict[str, Any]] = kwargs.get("messages", [])
            for msg in messages:
                content = msg.get("content", "") or ""
                # content can be a string or list of blocks
                if isinstance(content, list):
                    text_parts = [
                        block.get("text", "") for block in content if isinstance(block, dict)
                    ]
                    content = " ".join(text_parts)
                if content:
                    inj = guard.check(content)
                    if inj.blocked or inj.flagged:
                        raise ValueError(
                            f"Message blocked by guardrails: injection score={inj.score:.2f}"
                        )
                    result = self._guardrails.check_input(content)
                    if not result.passed:
                        raise ValueError(
                            f"Message blocked by guardrails (blocked_by={result.blocked_by!r})"
                        )

        # --- Actual API call ---
        response = self._messages_api.create(**kwargs)

        # --- Post-call: cost tracking ---
        if self._cost_tracker is not None:
            usage = getattr(response, "usage", None)
            model = getattr(response, "model", kwargs.get("model", "unknown")) or "unknown"
            if usage is not None:
                prompt_tokens = int(getattr(usage, "input_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "output_tokens", 0) or 0)
                self._cost_tracker.track(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    feature=self._feature,
                )

        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._messages_api, name)


class GovernedAnthropic:
    """Wrapper around an Anthropic client that enforces governance on calls.

    Use :func:`governed_anthropic` to construct an instance.
    """

    def __init__(
        self,
        client: Any,
        guardrails: GuardrailPipeline | None,
        cost_tracker: CostTracker | None,
        feature: str,
    ) -> None:
        self._client = client
        self.messages = _GovernedMessages(
            messages_api=client.messages,
            guardrails=guardrails,
            cost_tracker=cost_tracker,
            feature=feature,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def governed_anthropic(
    client: Any,
    guardrails: GuardrailPipeline | None = None,
    cost_tracker: CostTracker | None = None,
    feature: str = "anthropic",
) -> GovernedAnthropic:
    """Wrap an Anthropic client with pyaigov governance.

    Parameters
    ----------
    client:
        An ``anthropic.Anthropic`` instance.
    guardrails:
        A ``GuardrailPipeline`` to check every outgoing message.
        Defaults to ``GuardrailPipeline.default()``.
    cost_tracker:
        Optional ``CostTracker`` for post-call token accounting.
    feature:
        Label attached to every ``CostEntry``; defaults to ``"anthropic"``.

    Returns
    -------
    GovernedAnthropic
        A proxy that intercepts ``messages.create``.

    Raises
    ------
    IntegrationError
        If ``anthropic`` is not installed.
    """
    _require_anthropic()

    if guardrails is None:
        from pyaigov.safety.guardrails import GuardrailPipeline

        guardrails = GuardrailPipeline.default()

    return GovernedAnthropic(
        client=client,
        guardrails=guardrails,
        cost_tracker=cost_tracker,
        feature=feature,
    )
