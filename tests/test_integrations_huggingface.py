"""Tests for pyaigov.integrations.huggingface — evaluate_model."""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock

import pytest

from pyaigov.exceptions import IntegrationError


def _purge_hf_integration() -> None:
    for key in list(sys.modules):
        if key.startswith("pyaigov.integrations.huggingface"):
            del sys.modules[key]


def _inject_fake_transformers(monkeypatch) -> None:
    fake_transformers = MagicMock(spec=["pipeline", "AutoModel", "AutoTokenizer"])
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    fake_torch = MagicMock(spec=["no_grad", "Tensor"])
    # Make torch.no_grad() work as a context manager
    fake_torch.no_grad.return_value.__enter__ = MagicMock(return_value=None)
    fake_torch.no_grad.return_value.__exit__ = MagicMock(return_value=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    _purge_hf_integration()


def _make_fake_model_and_tokenizer():
    """Return fake model and tokenizer."""
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 50256
    # inputs["input_ids"].shape[-1] => mock shape
    inputs_mock = MagicMock()
    inputs_mock.__getitem__ = MagicMock(return_value=MagicMock(shape=MagicMock(__getitem__=lambda self, i: 5)))
    tokenizer.return_value = inputs_mock
    tokenizer.decode.return_value = "Hello, world!"

    model = MagicMock()
    output_ids = MagicMock()
    output_ids.__getitem__ = MagicMock(return_value=MagicMock())
    output_ids.shape = MagicMock(__getitem__=lambda self, i: 10)
    model.generate.return_value = output_ids

    return model, tokenizer


def test_huggingface_import_error(monkeypatch):
    """evaluate_model raises IntegrationError when transformers is absent."""
    monkeypatch.setitem(sys.modules, "transformers", None)
    _purge_hf_integration()

    with pytest.raises(IntegrationError, match="transformers"):
        mod = importlib.import_module("pyaigov.integrations.huggingface")
        mod.evaluate_model(None, None, ["hello"])


def test_evaluate_model_returns_results(monkeypatch):
    """evaluate_model returns a list with one result per prompt."""
    _inject_fake_transformers(monkeypatch)
    mod = importlib.import_module("pyaigov.integrations.huggingface")

    model, tokenizer = _make_fake_model_and_tokenizer()
    results = mod.evaluate_model(model, tokenizer, ["Hello", "World"])

    assert len(results) == 2
    for r in results:
        assert "prompt" in r
        assert "output" in r
        assert "blocked" in r


def test_evaluate_model_blocked_by_guardrails(monkeypatch):
    """evaluate_model marks result as blocked when guardrails block a prompt."""
    _inject_fake_transformers(monkeypatch)
    mod = importlib.import_module("pyaigov.integrations.huggingface")

    model, tokenizer = _make_fake_model_and_tokenizer()

    guardrails = MagicMock()
    gr_result = MagicMock()
    gr_result.passed = False
    guardrails.check_input.return_value = gr_result

    results = mod.evaluate_model(model, tokenizer, ["Blocked prompt"], guardrails=guardrails)

    assert results[0]["blocked"] is True
    assert results[0]["output"] is None
    model.generate.assert_not_called()


def test_evaluate_model_with_cost_tracker(monkeypatch):
    """evaluate_model tracks cost when cost_tracker is provided."""
    _inject_fake_transformers(monkeypatch)
    mod = importlib.import_module("pyaigov.integrations.huggingface")
    from pyaigov.observe.cost_tracker import CostTracker

    model, tokenizer = _make_fake_model_and_tokenizer()
    tracker = CostTracker()

    mod.evaluate_model(model, tokenizer, ["Hello"], cost_tracker=tracker)

    summary = tracker.summary()
    assert len(summary.entries) == 1
