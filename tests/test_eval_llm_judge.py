"""Tests for LlmJudge (mocked)."""

import sys

import pytest

from pyaigov.eval.llm_judge import LlmJudge
from pyaigov.exceptions import IntegrationError


def test_llm_judge_without_litellm(monkeypatch):
    """Verify graceful error when litellm not installed."""
    monkeypatch.setitem(sys.modules, "litellm", None)
    with pytest.raises(IntegrationError, match="litellm"):
        LlmJudge()


def test_llm_judge_evaluate(mocker):
    mock_completion = mocker.patch("pyaigov.eval.llm_judge.litellm_completion")
    mock_completion.return_value.choices = [
        mocker.Mock(
            message=mocker.Mock(
                content='{"relevance": 5, "accuracy": 4, "completeness": 4, "coherence": 5, "reasoning": "Good answer"}'
            )
        )
    ]
    judge = LlmJudge.__new__(LlmJudge)
    judge.model = "gpt-4o-mini"
    judge.rubric = LlmJudge._default_rubric()
    result = judge.evaluate("What is Python?", "Python is a programming language.")
    assert result.score > 0.0
    assert result.reasoning != ""


def test_judge_result_to_dict(mocker):
    mock_completion = mocker.patch("pyaigov.eval.llm_judge.litellm_completion")
    mock_completion.return_value.choices = [
        mocker.Mock(
            message=mocker.Mock(
                content='{"relevance": 5, "accuracy": 5, "completeness": 5, "coherence": 5, "reasoning": "Perfect"}'
            )
        )
    ]
    judge = LlmJudge.__new__(LlmJudge)
    judge.model = "gpt-4o-mini"
    judge.rubric = LlmJudge._default_rubric()
    result = judge.evaluate("Q", "A")
    d = result.to_dict()
    assert "score" in d
    assert "reasoning" in d
    assert "criteria_scores" in d


def test_judge_result_to_markdown(mocker):
    mock_completion = mocker.patch("pyaigov.eval.llm_judge.litellm_completion")
    mock_completion.return_value.choices = [
        mocker.Mock(
            message=mocker.Mock(
                content='{"relevance": 4, "accuracy": 4, "completeness": 4, "coherence": 4, "reasoning": "OK"}'
            )
        )
    ]
    judge = LlmJudge.__new__(LlmJudge)
    judge.model = "gpt-4o-mini"
    judge.rubric = LlmJudge._default_rubric()
    result = judge.evaluate("Q", "A")
    md = result.to_markdown()
    assert "score" in md.lower() or "Score" in md
