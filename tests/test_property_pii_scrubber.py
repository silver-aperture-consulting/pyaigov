"""Property-based tests for PiiScrubber using hypothesis.

Properties verified:
- scrub never crashes on arbitrary text
- scrubbed text never contains any detected original PII
- restore(scrub(x)) recovers original text
- scrub is idempotent on the scrubbed output
- contains_pii agrees with scrub().pii_found
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from pyaigov.safety import PiiScrubber

scrubber = PiiScrubber()


@given(text=st.text(min_size=0, max_size=500))
@settings(max_examples=200)
def test_scrub_never_crashes(text: str) -> None:
    """scrub() must return a valid PiiScrubResult for any input."""
    result = scrubber.scrub(text)
    assert isinstance(result.scrubbed_text, str)
    assert isinstance(result.pii_found, bool)
    assert isinstance(result.matches, list)
    assert isinstance(result.replacement_map, dict)


@given(text=st.text(min_size=0, max_size=500))
@settings(max_examples=200)
def test_scrubbed_text_contains_no_originals(text: str) -> None:
    """No detected PII original should appear in the scrubbed output."""
    result = scrubber.scrub(text)
    for match in result.matches:
        assert match.original not in result.scrubbed_text


@given(text=st.text(min_size=0, max_size=500))
@settings(max_examples=200)
def test_restore_round_trip(text: str) -> None:
    """restore(scrubbed, map) must recover the original text."""
    result = scrubber.scrub(text)
    restored = scrubber.restore(result.scrubbed_text, result.replacement_map)
    assert restored == text


@given(text=st.text(min_size=0, max_size=500))
@settings(max_examples=200)
def test_scrub_idempotent(text: str) -> None:
    """Scrubbing already-scrubbed text should not change it further."""
    first = scrubber.scrub(text)
    second = scrubber.scrub(first.scrubbed_text)
    assert second.scrubbed_text == first.scrubbed_text


@given(text=st.text(min_size=0, max_size=500))
@settings(max_examples=200)
def test_contains_pii_agrees_with_scrub(text: str) -> None:
    """contains_pii() must return True iff scrub() finds matches."""
    result = scrubber.scrub(text)
    assert scrubber.contains_pii(text) == result.pii_found
