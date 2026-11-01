"""Cost Tracker — tracks token usage and computes costs across AI model calls.

Built-in pricing table covers common models.  Unknown models return cost=0.0
(no error raised).  Review Focus #5: zero completion tokens must not error.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

# ---------------------------------------------------------------------------
# Built-in pricing: model_name -> (prompt_per_1k, completion_per_1k) in USD
# ---------------------------------------------------------------------------
_DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4o":                    (0.0025,  0.010),
    "gpt-4o-mini":               (0.00015, 0.0006),
    "gpt-4-turbo":               (0.010,   0.030),
    "gpt-4":                     (0.030,   0.060),
    "gpt-3.5-turbo":             (0.0005,  0.0015),
    # Anthropic
    "claude-3-5-sonnet-20241022": (0.003,  0.015),
    "claude-3-5-sonnet-20240620": (0.003,  0.015),
    "claude-3-5-haiku-20241022":  (0.0008, 0.004),
    "claude-3-opus-20240229":     (0.015,  0.075),
    "claude-3-haiku-20240307":    (0.00025, 0.00125),
    "claude-3-sonnet-20240229":   (0.003,  0.015),
    # Google
    "gemini-1.5-pro":            (0.00125, 0.005),
    "gemini-1.5-flash":          (0.000075, 0.0003),
    "gemini-1.0-pro":            (0.0005,  0.0015),
    # Meta / open models
    "llama-3-70b":               (0.00059, 0.00079),
    "llama-3-8b":                (0.00020, 0.00020),
    "mixtral-8x7b":              (0.00027, 0.00027),
}

# Provider look-up derived from the same table keys
_PROVIDER_MAP: dict[str, str] = {}
for _k in _DEFAULT_PRICING:
    if _k.startswith("gpt") or _k.startswith("o1"):
        _PROVIDER_MAP[_k] = "openai"
    elif _k.startswith("claude"):
        _PROVIDER_MAP[_k] = "anthropic"
    elif _k.startswith("gemini"):
        _PROVIDER_MAP[_k] = "google"
    else:
        _PROVIDER_MAP[_k] = "open-source"


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class CostEntry:
    """A single recorded LLM call with its cost."""

    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    cost: float
    feature: str
    timestamp: datetime

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d

    def to_markdown(self) -> str:
        lines = [
            "## Cost Entry",
            "",
            f"- **Model:** {self.model}",
            f"- **Provider:** {self.provider}",
            f"- **Feature:** {self.feature}",
            f"- **Prompt tokens:** {self.prompt_tokens}",
            f"- **Completion tokens:** {self.completion_tokens}",
            f"- **Cost:** ${self.cost:.6f}",
            f"- **Timestamp:** {self.timestamp.isoformat()}",
        ]
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class CostSummary:
    """Aggregated cost summary over all tracked calls."""

    total_cost: float
    by_model: dict[str, float]
    by_feature: dict[str, float]
    entries: list[CostEntry]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cost": self.total_cost,
            "by_model": dict(self.by_model),
            "by_feature": dict(self.by_feature),
            "entries": [e.to_dict() for e in self.entries],
        }

    def to_markdown(self) -> str:
        lines = [
            "## Cost Summary",
            "",
            f"- **Total cost:** ${self.total_cost:.6f}",
            f"- **Calls tracked:** {len(self.entries)}",
            "",
            "### Cost by Model",
        ]
        for model, cost in sorted(self.by_model.items()):
            lines.append(f"- {model}: ${cost:.6f}")
        lines += ["", "### Cost by Feature"]
        for feature, cost in sorted(self.by_feature.items()):
            lines.append(f"- {feature or '(none)'}: ${cost:.6f}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------

class CostTracker:
    """Tracks LLM token usage and accumulates costs.

    Parameters
    ----------
    pricing:
        Optional custom pricing table mapping model name to
        ``(prompt_per_1k_tokens, completion_per_1k_tokens)`` in USD.
        If *None*, the built-in pricing table is used.
        Models absent from the table return cost=0.0 without raising.
    """

    def __init__(self, pricing: dict[str, tuple[float, float]] | None = None) -> None:
        self._pricing: dict[str, tuple[float, float]] = pricing if pricing is not None else _DEFAULT_PRICING
        self._entries: list[CostEntry] = []

    # ------------------------------------------------------------------
    def _compute_cost(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        """Return cost in USD.  Zero completion tokens is handled cleanly."""
        if model not in self._pricing:
            return 0.0
        prompt_rate, completion_rate = self._pricing[model]
        # Use explicit multiplication — zero tokens stays 0.0 without division
        cost = (prompt_tokens / 1000.0) * prompt_rate + (completion_tokens / 1000.0) * completion_rate
        return cost

    def _infer_provider(self, model: str) -> str:
        # Try the shared look-up first, then fall back to keyword heuristics
        if model in _PROVIDER_MAP:
            return _PROVIDER_MAP[model]
        m = model.lower()
        if "gpt" in m or "openai" in m or m.startswith("o1"):
            return "openai"
        if "claude" in m or "anthropic" in m:
            return "anthropic"
        if "gemini" in m or "google" in m:
            return "google"
        return "unknown"

    def track(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        feature: str = "",
    ) -> CostEntry:
        """Record a single LLM call and return its ``CostEntry``."""
        cost = self._compute_cost(model, prompt_tokens, completion_tokens)
        entry = CostEntry(
            model=model,
            provider=self._infer_provider(model),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost=cost,
            feature=feature,
            timestamp=datetime.now(timezone.utc),
        )
        self._entries.append(entry)
        return entry

    def summary(self) -> CostSummary:
        """Return aggregated cost summary over all tracked entries."""
        total = 0.0
        by_model: dict[str, float] = {}
        by_feature: dict[str, float] = {}

        for e in self._entries:
            total += e.cost
            by_model[e.model] = by_model.get(e.model, 0.0) + e.cost
            by_feature[e.feature] = by_feature.get(e.feature, 0.0) + e.cost

        return CostSummary(
            total_cost=total,
            by_model=by_model,
            by_feature=by_feature,
            entries=list(self._entries),
        )

    def reset(self) -> None:
        """Clear all tracked entries."""
        self._entries.clear()
