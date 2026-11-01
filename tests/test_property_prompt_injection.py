"""Property-based tests for PromptGuard using hypothesis.

Properties verified:
- check never crashes on arbitrary text
- score is always in [0.0, 1.0]
- blocked implies flagged
- empty string is never blocked
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from pyaigov.safety import PromptGuard

guard = PromptGuard()


@given(text=st.text(min_size=0, max_size=1000))
@settings(max_examples=200)
def test_check_never_crashes(text: str) -> None:
    """check() must return a valid InjectionResult for any input."""
    result = guard.check(text)
    assert isinstance(result.score, float)
    assert isinstance(result.blocked, bool)
    assert isinstance(result.flagged, bool)
    assert isinstance(result.matches, list)


@given(text=st.text(min_size=0, max_size=1000))
@settings(max_examples=200)
def test_score_always_in_unit_interval(text: str) -> None:
    """Score must be clamped to [0.0, 1.0]."""
    result = guard.check(text)
    assert 0.0 <= result.score <= 1.0


@given(text=st.text(min_size=0, max_size=1000))
@settings(max_examples=200)
def test_blocked_implies_flagged(text: str) -> None:
    """If a prompt is blocked, it must also be flagged."""
    result = guard.check(text)
    if result.blocked:
        assert result.flagged


def test_empty_string_not_blocked() -> None:
    """Empty string should never be blocked or flagged."""
    result = guard.check("")
    assert result.blocked is False
    assert result.flagged is False
    assert result.score == 0.0
