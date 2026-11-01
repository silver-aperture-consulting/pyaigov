"""OpenAI integration — GovernedOpenAI wrapper and ``governed_openai`` factory.

Lazy-imports ``openai``; raises ``IntegrationError`` if absent.

Install with::

    pip install pyaigov[openai]
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pyaigov.observe.cost_tracker import CostTracker
    from pyaigov.safety.guardrails import GuardrailPipeline


def _require_openai() -> None:
    """Raise ``IntegrationError`` if ``openai`` is not installed."""
    try:
        import openai as _openai  # noqa: F401
    except (ImportError, ModuleNotFoundError):
        from pyaigov.exceptions import IntegrationError

        raise IntegrationError(
            "openai is not installed. "
            "Install with: pip install pyaigov[openai]"
        )


class _GovernedCompletions:
    """Proxy for ``client.chat.completions`` that enforces governance."""

    def __init__(
        self,
        completions: Any,
        guardrails: GuardrailPipeline | None,
        cost_tracker: CostTracker | None,
        feature: str,
    ) -> None:
        self._completions = completions
        self._guardrails = guardrails
        self._cost_tracker = cost_tracker
        self._feature = feature

    def create(self, **kwargs: Any) -> Any:
        """Intercept a ``chat.completions.create`` call."""
        # --- Pre-call: guardrail check ---
        if self._guardrails is not None:
            from pyaigov.safety.prompt_injection import PromptGuard

            guard = PromptGuard()
            messages: list[dict[str, Any]] = kwargs.get("messages", [])
            for msg in messages:
                content = msg.get("content", "") or ""
                if content:
                    # Raise on flagged injection (score >= 0.30) to catch
                    # adversarial prompts before they reach the API.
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
        response = self._completions.create(**kwargs)

        # --- Post-call: cost tracking ---
        if self._cost_tracker is not None:
            usage = getattr(response, "usage", None)
            model = getattr(response, "model", kwargs.get("model", "unknown")) or "unknown"
            if usage is not None:
                prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
                self._cost_tracker.track(
                    model=model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    feature=self._feature,
                )

        return response


class _GovernedChat:
    """Proxy for ``client.chat`` that exposes a governed completions object."""

    def __init__(self, chat: Any, completions: _GovernedCompletions) -> None:
        self._chat = chat
        self.completions = completions

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chat, name)


class GovernedOpenAI:
    """Wrapper around an OpenAI client that enforces governance on calls.

    Use :func:`governed_openai` to construct an instance.
    """

    def __init__(
        self,
        client: Any,
        guardrails: GuardrailPipeline | None,
        cost_tracker: CostTracker | None,
        feature: str,
    ) -> None:
        self._client = client
        governed_completions = _GovernedCompletions(
            completions=client.chat.completions,
            guardrails=guardrails,
            cost_tracker=cost_tracker,
            feature=feature,
        )
        self.chat = _GovernedChat(chat=client.chat, completions=governed_completions)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def governed_openai(
    client: Any,
    guardrails: GuardrailPipeline | None = None,
    cost_tracker: CostTracker | None = None,
    feature: str = "openai",
) -> GovernedOpenAI:
    """Wrap an OpenAI client with pyaigov governance.

    Parameters
    ----------
    client:
        An ``openai.OpenAI`` (or ``AsyncOpenAI``) instance.
    guardrails:
        A ``GuardrailPipeline`` to check every outgoing message.
        Defaults to ``GuardrailPipeline.default()``.
    cost_tracker:
        Optional ``CostTracker`` for post-call token accounting.
    feature:
        Label attached to every ``CostEntry``; defaults to ``"openai"``.

    Returns
    -------
    GovernedOpenAI
        A proxy that intercepts ``chat.completions.create``.

    Raises
    ------
    IntegrationError
        If ``openai`` is not installed.
    """
    _require_openai()

    if guardrails is None:
        from pyaigov.safety.guardrails import GuardrailPipeline

        guardrails = GuardrailPipeline.default()

    return GovernedOpenAI(
        client=client,
        guardrails=guardrails,
        cost_tracker=cost_tracker,
        feature=feature,
    )
