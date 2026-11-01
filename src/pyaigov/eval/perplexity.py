"""Perplexity scoring for language model evaluation.

Computes perplexity from token-level log-probabilities. Lower is better.
No external dependencies — works with any model that returns log-probs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from pyaigov.types import MetricResult


@dataclass(frozen=True, slots=True)
class PerplexityResult:
    """Result of a perplexity computation.

    Attributes:
        perplexity: The perplexity score (lower is better).
        avg_log_prob: Average log probability per token.
        num_tokens: Number of tokens scored.
    """

    perplexity: float
    avg_log_prob: float
    num_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "perplexity": self.perplexity,
            "avg_log_prob": self.avg_log_prob,
            "num_tokens": self.num_tokens,
        }

    def to_markdown(self) -> str:
        return (
            "## Perplexity\n\n"
            f"- **Perplexity:** {self.perplexity:.4f}\n"
            f"- **Avg log prob:** {self.avg_log_prob:.6f}\n"
            f"- **Tokens scored:** {self.num_tokens}\n"
        )


def perplexity_score(log_probs: list[float]) -> PerplexityResult:
    """Compute perplexity from a list of per-token log-probabilities.

    Perplexity = exp(-1/N * sum(log_probs))

    Args:
        log_probs: List of log-probabilities (base e) for each token.
            Values should be <= 0 (log of a probability).

    Returns:
        PerplexityResult with perplexity, average log-prob, and token count.

    Raises:
        ValueError: If log_probs is empty.
    """
    if not log_probs:
        raise ValueError("log_probs must not be empty")

    n = len(log_probs)
    avg_log_prob = sum(log_probs) / n
    ppl = math.exp(-avg_log_prob)

    return PerplexityResult(
        perplexity=ppl,
        avg_log_prob=avg_log_prob,
        num_tokens=n,
    )


def perplexity_from_loss(loss: float, base: float = math.e) -> float:
    """Convert a cross-entropy loss value to perplexity.

    Args:
        loss: Cross-entropy loss (e.g., from a language model training step).
        base: Base of the logarithm used in the loss. Default is e (natural log).

    Returns:
        Perplexity as a float.
    """
    return float(base**loss)


def as_metric_result(result: PerplexityResult, threshold: float | None = None) -> MetricResult:
    """Convert a PerplexityResult to a standard MetricResult.

    Lower perplexity is better, so passes = (perplexity <= threshold).

    Args:
        result: The perplexity result to convert.
        threshold: Optional maximum acceptable perplexity.

    Returns:
        MetricResult with name="perplexity".
    """
    passes = result.perplexity <= threshold if threshold is not None else None
    return MetricResult(
        name="perplexity",
        value=result.perplexity,
        threshold=threshold,
        passes=passes,
        details=result.to_dict(),
    )
