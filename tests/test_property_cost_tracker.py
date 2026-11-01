"""Property-based tests for CostTracker using hypothesis.

Properties verified:
- total_cost is always >= 0
- total_cost equals sum of individual entry costs
- summary().by_model keys match tracked models
- reset() zeroes everything
- entry count matches track count
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from pyaigov.observe import CostTracker

# Strategy for a single track call
track_call = st.fixed_dictionaries(
    {
        "model": st.sampled_from(["gpt-4o", "gpt-4o-mini", "claude-3-5-sonnet-20241022", "unknown-model"]),
        "prompt_tokens": st.integers(min_value=0, max_value=10000),
        "completion_tokens": st.integers(min_value=0, max_value=10000),
        "feature": st.sampled_from(["chat", "search", "embed", ""]),
    }
)


@given(calls=st.lists(track_call, min_size=0, max_size=30))
@settings(max_examples=100)
def test_total_cost_always_non_negative(calls: list[dict]) -> None:
    """Total cost must never be negative."""
    tracker = CostTracker()
    for call in calls:
        tracker.track(**call)
    summary = tracker.summary()
    assert summary.total_cost >= 0.0


@given(calls=st.lists(track_call, min_size=1, max_size=20))
@settings(max_examples=100)
def test_total_cost_equals_sum_of_entries(calls: list[dict]) -> None:
    """Total cost must equal the sum of all individual entry costs."""
    tracker = CostTracker()
    entries = []
    for call in calls:
        entry = tracker.track(**call)
        entries.append(entry)
    summary = tracker.summary()
    expected = sum(e.cost for e in entries)
    assert abs(summary.total_cost - expected) < 1e-10


@given(calls=st.lists(track_call, min_size=1, max_size=20))
@settings(max_examples=100)
def test_by_model_keys_match_tracked_models(calls: list[dict]) -> None:
    """summary().by_model keys must be exactly the set of tracked models."""
    tracker = CostTracker()
    models_used = set()
    for call in calls:
        tracker.track(**call)
        models_used.add(call["model"])
    summary = tracker.summary()
    assert set(summary.by_model.keys()) == models_used


@given(calls=st.lists(track_call, min_size=1, max_size=10))
@settings(max_examples=50)
def test_reset_zeroes_everything(calls: list[dict]) -> None:
    """After reset(), summary must show zero cost and no entries."""
    tracker = CostTracker()
    for call in calls:
        tracker.track(**call)
    tracker.reset()
    summary = tracker.summary()
    assert summary.total_cost == 0.0
    assert len(summary.entries) == 0


@given(calls=st.lists(track_call, min_size=0, max_size=20))
@settings(max_examples=100)
def test_entry_count_matches_track_count(calls: list[dict]) -> None:
    """Number of entries in summary must equal number of track() calls."""
    tracker = CostTracker()
    for call in calls:
        tracker.track(**call)
    summary = tracker.summary()
    assert len(summary.entries) == len(calls)
