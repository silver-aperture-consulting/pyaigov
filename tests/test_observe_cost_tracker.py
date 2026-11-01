"""Tests for the CostTracker observability module."""
from __future__ import annotations

import pytest
from pyaigov.observe import CostTracker


def test_track_cost():
    tracker = CostTracker()
    entry = tracker.track(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, feature="chat")
    assert entry.cost > 0
    assert entry.model == "gpt-4o"


def test_summary():
    tracker = CostTracker()
    tracker.track(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, feature="chat")
    tracker.track(model="gpt-4o-mini", prompt_tokens=2000, completion_tokens=1000, feature="search")
    summary = tracker.summary()
    assert summary.total_cost > 0
    assert "gpt-4o" in summary.by_model
    assert "chat" in summary.by_feature


def test_zero_token_response():
    """Review Focus #5: zero completion tokens must not error."""
    tracker = CostTracker()
    entry = tracker.track(model="gpt-4o", prompt_tokens=100, completion_tokens=0, feature="filtered")
    assert entry.cost >= 0.0  # should not error


def test_unknown_model():
    tracker = CostTracker()
    entry = tracker.track(model="unknown-model-xyz", prompt_tokens=100, completion_tokens=50, feature="test")
    assert entry.cost == 0.0  # unknown pricing, not an error


def test_reset():
    tracker = CostTracker()
    tracker.track(model="gpt-4o", prompt_tokens=500, completion_tokens=200, feature="chat")
    tracker.reset()
    summary = tracker.summary()
    assert summary.total_cost == 0.0
    assert len(summary.entries) == 0


def test_summary_to_dict():
    tracker = CostTracker()
    tracker.track(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, feature="chat")
    summary = tracker.summary()
    d = summary.to_dict()
    assert "total_cost" in d
    assert "by_model" in d
    assert "by_feature" in d


def test_summary_to_markdown():
    tracker = CostTracker()
    tracker.track(model="gpt-4o", prompt_tokens=1000, completion_tokens=500, feature="chat")
    summary = tracker.summary()
    md = summary.to_markdown()
    assert "Cost" in md
    assert "gpt-4o" in md


def test_custom_pricing():
    pricing = {"my-model": (0.01, 0.02)}
    tracker = CostTracker(pricing=pricing)
    entry = tracker.track(model="my-model", prompt_tokens=1000, completion_tokens=1000, feature="test")
    # 1k * 0.01 + 1k * 0.02 = 0.03
    assert abs(entry.cost - 0.03) < 1e-9


def test_entry_fields():
    tracker = CostTracker()
    entry = tracker.track(model="gpt-4o", prompt_tokens=100, completion_tokens=50, feature="demo")
    assert entry.provider != ""
    assert entry.feature == "demo"
    assert entry.prompt_tokens == 100
    assert entry.completion_tokens == 50


def test_by_feature_multiple():
    tracker = CostTracker()
    tracker.track(model="gpt-4o", prompt_tokens=100, completion_tokens=50, feature="a")
    tracker.track(model="gpt-4o", prompt_tokens=100, completion_tokens=50, feature="a")
    tracker.track(model="gpt-4o", prompt_tokens=100, completion_tokens=50, feature="b")
    summary = tracker.summary()
    assert "a" in summary.by_feature
    assert "b" in summary.by_feature
    # feature "a" should have roughly 2x the cost of "b"
    assert summary.by_feature["a"] > summary.by_feature["b"]
