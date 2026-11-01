"""Tests for the PII scrubber safety module."""
import pytest

from pyaigov.safety import PiiCategory, PiiMatch, PiiScrubResult, PiiScrubber


def test_scrub_ssn():
    scrubber = PiiScrubber()
    result = scrubber.scrub("My SSN is 123-45-6789")
    assert "123-45-6789" not in result.scrubbed_text
    assert "[SSN_1]" in result.scrubbed_text
    assert result.pii_found is True
    assert result.matches[0].category == PiiCategory.SSN


def test_scrub_email():
    result = PiiScrubber().scrub("Email me at test@example.com")
    assert "test@example.com" not in result.scrubbed_text
    assert "[EMAIL_1]" in result.scrubbed_text


def test_scrub_phone():
    result = PiiScrubber().scrub("Call me at 518-669-3006")
    assert "518-669-3006" not in result.scrubbed_text
    assert "[PHONE_1]" in result.scrubbed_text


def test_scrub_credit_card():
    result = PiiScrubber().scrub("Card: 4111-1111-1111-1111")
    assert "[CREDIT_CARD_1]" in result.scrubbed_text


def test_scrub_multiple_same_category():
    result = PiiScrubber().scrub("Call 555-123-4567 or 555-987-6543")
    assert "[PHONE_1]" in result.scrubbed_text
    assert "[PHONE_2]" in result.scrubbed_text
    assert len(result.matches) == 2


def test_no_pii():
    result = PiiScrubber().scrub("Hello world")
    assert result.scrubbed_text == "Hello world"
    assert result.pii_found is False
    assert result.matches == []


def test_restore():
    scrubber = PiiScrubber()
    result = scrubber.scrub("SSN: 123-45-6789")
    restored = scrubber.restore(result.scrubbed_text, result.replacement_map)
    assert "123-45-6789" in restored


def test_contains_pii():
    scrubber = PiiScrubber()
    assert scrubber.contains_pii("SSN: 123-45-6789") is True
    assert scrubber.contains_pii("Hello world") is False


def test_overlapping_ssn_and_address():
    """Review Focus #1: overlapping PII patterns."""
    result = PiiScrubber().scrub("SSN 123-45-6789 lives at 123 Main St")
    assert "[SSN_1]" in result.scrubbed_text
    assert "[ADDRESS_1]" in result.scrubbed_text
    assert result.scrubbed_text.count("[") == 2  # exactly two replacements


def test_selective_categories():
    scrubber = PiiScrubber(categories=[PiiCategory.EMAIL])
    result = scrubber.scrub("SSN 123-45-6789 email test@x.com")
    assert "123-45-6789" in result.scrubbed_text  # SSN not scrubbed
    assert "[EMAIL_1]" in result.scrubbed_text


def test_pii_match_fields():
    """PiiMatch has the correct fields."""
    scrubber = PiiScrubber()
    result = scrubber.scrub("SSN: 123-45-6789")
    match = result.matches[0]
    assert isinstance(match, PiiMatch)
    assert match.category == PiiCategory.SSN
    assert match.original == "123-45-6789"
    assert match.replacement == "[SSN_1]"
    assert isinstance(match.start, int)
    assert isinstance(match.end, int)


def test_pii_scrub_result_to_dict():
    """PiiScrubResult.to_dict returns a plain dict."""
    result = PiiScrubber().scrub("Email: test@example.com")
    d = result.to_dict()
    assert isinstance(d, dict)
    assert "scrubbed_text" in d
    assert "pii_found" in d
    assert "matches" in d
    assert "replacement_map" in d


def test_pii_scrub_result_to_markdown():
    """PiiScrubResult.to_markdown returns a non-empty string."""
    result = PiiScrubber().scrub("Email: test@example.com")
    md = result.to_markdown()
    assert isinstance(md, str)
    assert len(md) > 0


def test_replacement_map_allows_restore():
    """replacement_map keys are placeholder tokens."""
    scrubber = PiiScrubber()
    result = scrubber.scrub("SSN: 123-45-6789 and email test@example.com")
    assert "[SSN_1]" in result.replacement_map
    assert result.replacement_map["[SSN_1]"] == "123-45-6789"


def test_custom_patterns():
    """Custom patterns are applied."""
    scrubber = PiiScrubber(custom_patterns={"CUSTOM": r"ACME-\d{5}"})
    result = scrubber.scrub("Order ACME-12345 is ready")
    assert "ACME-12345" not in result.scrubbed_text
    assert result.pii_found is True
