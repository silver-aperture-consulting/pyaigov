"""Tests for perplexity scoring module."""

from __future__ import annotations

import math

import pytest

from pyaigov.eval.perplexity import as_metric_result, perplexity_from_loss, perplexity_score


def test_perplexity_perfect_prediction():
    """Log-prob of 0 means probability 1.0 → perplexity 1.0."""
    result = perplexity_score([0.0, 0.0, 0.0])
    assert result.perplexity == pytest.approx(1.0)
    assert result.avg_log_prob == pytest.approx(0.0)
    assert result.num_tokens == 3


def test_perplexity_uniform_distribution():
    """Log-prob of -ln(10) → perplexity 10."""
    log_prob = -math.log(10)
    result = perplexity_score([log_prob] * 5)
    assert result.perplexity == pytest.approx(10.0, rel=1e-6)
    assert result.num_tokens == 5


def test_perplexity_higher_is_worse():
    """Lower log-probs should give higher perplexity."""
    good = perplexity_score([-0.1, -0.2, -0.1])
    bad = perplexity_score([-2.0, -3.0, -2.5])
    assert bad.perplexity > good.perplexity


def test_perplexity_empty_raises():
    with pytest.raises(ValueError, match="empty"):
        perplexity_score([])


def test_perplexity_single_token():
    result = perplexity_score([-1.0])
    assert result.perplexity == pytest.approx(math.e, rel=1e-6)
    assert result.num_tokens == 1


def test_perplexity_from_loss():
    assert perplexity_from_loss(0.0) == pytest.approx(1.0)
    assert perplexity_from_loss(1.0) == pytest.approx(math.e, rel=1e-6)
    assert perplexity_from_loss(2.0, base=2.0) == pytest.approx(4.0)


def test_perplexity_result_to_dict():
    result = perplexity_score([-0.5, -0.5])
    d = result.to_dict()
    assert "perplexity" in d
    assert "avg_log_prob" in d
    assert "num_tokens" in d
    assert d["num_tokens"] == 2


def test_perplexity_result_to_markdown():
    result = perplexity_score([-1.0, -1.0])
    md = result.to_markdown()
    assert "Perplexity" in md
    assert "Tokens scored" in md


def test_perplexity_result_is_frozen():
    result = perplexity_score([-1.0])
    with pytest.raises(AttributeError):
        result.perplexity = 999.0  # type: ignore[misc]


def test_as_metric_result_passes():
    ppl = perplexity_score([-0.1, -0.1])  # low perplexity
    mr = as_metric_result(ppl, threshold=5.0)
    assert mr.name == "perplexity"
    assert mr.passes is True
    assert mr.threshold == 5.0


def test_as_metric_result_fails():
    ppl = perplexity_score([-3.0, -3.0])  # high perplexity
    mr = as_metric_result(ppl, threshold=2.0)
    assert mr.passes is False


def test_as_metric_result_no_threshold():
    ppl = perplexity_score([-1.0])
    mr = as_metric_result(ppl)
    assert mr.passes is None
    assert mr.threshold is None
