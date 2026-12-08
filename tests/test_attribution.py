"""Tests for token-level attribution / citation verification.

Covers chunker, matcher, verifier, and report with 25+ tests.
"""

from __future__ import annotations

import pytest

from pyaigov.attribution.chunker import split_into_claims, split_into_paragraphs
from pyaigov.attribution.matcher import (
    SourceMatch,
    _exact_match,
    _ngram_similarity,
    _word_overlap_similarity,
    match_claim_to_sources,
)
from pyaigov.attribution.report import AttributionReport, ClaimAttribution
from pyaigov.attribution.verifier import CitationVerifier

# ===========================================================================
# Chunker tests
# ===========================================================================


class TestChunker:
    """Tests for split_into_claims and split_into_paragraphs."""

    def test_simple_sentences_split(self) -> None:
        text = "The cat sat on the mat. The dog ran away. The bird flew high."
        claims = split_into_claims(text)
        assert len(claims) == 3
        assert "cat sat" in claims[0]
        assert "dog ran" in claims[1]
        assert "bird flew" in claims[2]

    def test_abbreviations_no_false_split(self) -> None:
        text = "Dr. Smith went to St. Louis. He arrived on Jan. 5th."
        claims = split_into_claims(text)
        # Should not split on "Dr." or "St." or "Jan."
        assert any("Dr" in c and "Smith" in c for c in claims)

    def test_numbered_list_handled(self) -> None:
        text = "1. First important item\n2. Second important item\n3. Third important item"
        claims = split_into_claims(text)
        assert len(claims) == 3
        assert "First important item" in claims[0]
        assert "Second important item" in claims[1]

    def test_bullet_points_as_claims(self) -> None:
        text = "- Apples are red\n- Bananas are yellow\n- Grapes are purple"
        claims = split_into_claims(text)
        assert len(claims) == 3
        assert "Apples" in claims[0]

    def test_short_fragments_merged(self) -> None:
        text = "The quick brown fox jumps over the lazy dog. Indeed. Very true."
        claims = split_into_claims(text)
        # "Indeed." and "Very true." should be merged since they have < 5 words
        assert len(claims) <= 2

    def test_empty_input_returns_empty(self) -> None:
        assert split_into_claims("") == []
        assert split_into_claims("   ") == []

    def test_single_sentence_returns_single_element(self) -> None:
        claims = split_into_claims("This is a single sentence.")
        assert len(claims) == 1

    def test_unicode_text_handled(self) -> None:
        text = "Le chat est sur le tapis. Le chien court vite."
        claims = split_into_claims(text)
        assert len(claims) >= 1

    def test_paragraphs_split(self) -> None:
        text = "First paragraph.\n\nSecond paragraph.\n\nThird paragraph."
        paras = split_into_paragraphs(text)
        assert len(paras) == 3

    def test_paragraphs_empty_input(self) -> None:
        assert split_into_paragraphs("") == []


# ===========================================================================
# Matcher tests
# ===========================================================================


class TestNgramSimilarity:
    """Tests for n-gram similarity."""

    def test_identical_texts_score_one(self) -> None:
        score = _ngram_similarity("hello world", "hello world")
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_completely_different_texts_low_score(self) -> None:
        score = _ngram_similarity("the quick brown fox", "xyz abc 123 456")
        assert score < 0.2

    def test_paraphrased_text_moderate_score(self) -> None:
        score = _ngram_similarity(
            "The capital of France is Paris",
            "Paris is the capital city of France",
        )
        assert 0.3 < score < 1.0

    def test_empty_text_returns_zero(self) -> None:
        assert _ngram_similarity("", "hello") == pytest.approx(0.0)
        assert _ngram_similarity("hello", "") == pytest.approx(0.0)


class TestExactMatch:
    """Tests for exact substring matching."""

    def test_exact_substring_returns_one(self) -> None:
        score = _exact_match("hello world", "say hello world today")
        assert score == pytest.approx(1.0)

    def test_no_match_returns_zero(self) -> None:
        score = _exact_match("completely different", "nothing here matches")
        assert score == pytest.approx(0.0)

    def test_case_insensitive(self) -> None:
        score = _exact_match("Hello World", "say hello world today")
        assert score == pytest.approx(1.0)


class TestWordOverlap:
    """Tests for word overlap similarity."""

    def test_identical_words(self) -> None:
        score = _word_overlap_similarity("the cat sat", "the cat sat")
        assert score == pytest.approx(1.0, abs=1e-6)

    def test_no_overlap(self) -> None:
        score = _word_overlap_similarity("alpha beta gamma", "delta epsilon zeta")
        assert score == pytest.approx(0.0)

    def test_partial_overlap(self) -> None:
        score = _word_overlap_similarity(
            "the quick brown fox",
            "the slow brown bear",
        )
        assert 0.2 < score < 0.8


class TestMatchClaimToSources:
    """Tests for the main matching function."""

    def test_top_k_respected(self) -> None:
        sources = ["source A text", "source B text", "source C text"]
        matches = match_claim_to_sources("text here", sources, top_k=2)
        assert len(matches) <= 2

    def test_empty_claim_returns_empty(self) -> None:
        matches = match_claim_to_sources("", ["source"])
        assert matches == []

    def test_empty_sources_returns_empty(self) -> None:
        matches = match_claim_to_sources("claim text", [])
        assert matches == []

    def test_unknown_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown matching method"):
            match_claim_to_sources("claim", ["source"], method="unknown")

    def test_word_overlap_method(self) -> None:
        matches = match_claim_to_sources(
            "the cat sat on the mat",
            ["the cat sat on the mat", "dogs run fast"],
            method="word_overlap",
        )
        assert len(matches) >= 1
        assert matches[0].similarity_score > matches[-1].similarity_score or len(matches) == 1

    def test_source_match_fields(self) -> None:
        matches = match_claim_to_sources(
            "hello world",
            ["hello world today"],
            method="ngram",
        )
        assert len(matches) == 1
        assert isinstance(matches[0], SourceMatch)
        assert matches[0].source_index == 0
        assert matches[0].method == "ngram"
        assert 0.0 <= matches[0].similarity_score <= 1.0


# ===========================================================================
# Verifier tests
# ===========================================================================


class TestCitationVerifier:
    """Tests for the full verification pipeline."""

    def test_all_claims_grounded(self) -> None:
        verifier = CitationVerifier(threshold=0.3, method="ngram")
        output = "Paris is the capital of France. Berlin is the capital of Germany."
        sources = [
            "Paris is the capital of France and is known for the Eiffel Tower.",
            "Berlin is the capital of Germany and has rich history.",
        ]
        report = verifier.verify(output, sources)
        assert report.coverage == pytest.approx(1.0, abs=0.01)
        assert report.hallucination_risk == "low"
        assert report.verified_claims == report.evaluated_claims

    def test_half_hallucinated(self) -> None:
        verifier = CitationVerifier(threshold=0.3, method="ngram")
        output = (
            "Paris is the capital of France. "
            "Zylothian crystals power the quantum drive."
        )
        sources = [
            "Paris is the capital of France.",
        ]
        report = verifier.verify(output, sources)
        assert 0.3 <= report.coverage <= 0.7
        assert report.hallucination_risk in ("medium", "high")
        assert len(report.unverified_claims) >= 1

    def test_all_hallucinated(self) -> None:
        verifier = CitationVerifier(threshold=0.5, method="ngram")
        output = "Aliens built the pyramids. The moon is made of cheese."
        sources = ["The stock market closed higher today."]
        report = verifier.verify(output, sources)
        assert report.coverage < 0.5
        assert report.hallucination_risk == "high"

    def test_short_claims_skipped(self) -> None:
        verifier = CitationVerifier(threshold=0.3, min_claim_words=5)
        output = "Yes. The capital of France is Paris and it is beautiful."
        sources = ["Paris is the capital of France."]
        report = verifier.verify(output, sources)
        skipped = [c for c in report.claims if c.skipped]
        assert len(skipped) >= 1

    def test_threshold_affects_verification(self) -> None:
        output = "The fox jumps over the lazy dog near the river bank."
        sources = ["A quick brown fox leaps over a lazy dog."]

        lenient = CitationVerifier(threshold=0.1, method="ngram")
        strict = CitationVerifier(threshold=0.95, method="ngram")

        lenient_report = lenient.verify(output, sources)
        strict_report = strict.verify(output, sources)

        assert lenient_report.verified_claims >= strict_report.verified_claims

    def test_empty_output_returns_empty_report(self) -> None:
        verifier = CitationVerifier()
        report = verifier.verify("", ["source text"])
        assert report.total_claims == 0
        assert report.evaluated_claims == 0
        assert report.coverage == pytest.approx(0.0)

    def test_empty_sources(self) -> None:
        verifier = CitationVerifier()
        report = verifier.verify("This is a claim with many words.", [])
        assert report.verified_claims == 0
        assert report.hallucination_risk == "high"

    def test_exact_method(self) -> None:
        verifier = CitationVerifier(threshold=0.5, method="exact")
        output = "The cat sat on the mat."
        sources = ["The cat sat on the mat."]
        report = verifier.verify(output, sources)
        assert report.verified_claims >= 1

    def test_word_overlap_method(self) -> None:
        verifier = CitationVerifier(threshold=0.3, method="word_overlap")
        output = "The capital of France is a beautiful city called Paris."
        sources = ["Paris is the beautiful capital of France."]
        report = verifier.verify(output, sources)
        assert report.verified_claims >= 1


# ===========================================================================
# Report tests
# ===========================================================================


class TestAttributionReport:
    """Tests for report serialization."""

    def test_to_dict_has_all_keys(self) -> None:
        report = AttributionReport(
            claims=[
                ClaimAttribution(
                    claim_text="test claim",
                    best_source="test source",
                    best_source_index=0,
                    similarity_score=0.9,
                    verified=True,
                    method="ngram",
                )
            ],
            total_claims=1,
            evaluated_claims=1,
            verified_claims=1,
            unverified_claims=[],
            coverage=1.0,
            hallucination_risk="low",
            method="ngram",
            threshold=0.5,
        )
        d = report.to_dict()
        assert d["total_claims"] == 1
        assert d["coverage"] == pytest.approx(1.0)
        assert d["hallucination_risk"] == "low"
        assert len(d["claims"]) == 1

    def test_to_markdown_contains_sections(self) -> None:
        report = AttributionReport(
            claims=[
                ClaimAttribution(
                    claim_text="verified claim text here",
                    best_source="source text here",
                    best_source_index=0,
                    similarity_score=0.9,
                    verified=True,
                    method="ngram",
                ),
                ClaimAttribution(
                    claim_text="unverified claim text",
                    best_source=None,
                    best_source_index=None,
                    similarity_score=0.1,
                    verified=False,
                    method="ngram",
                ),
            ],
            total_claims=2,
            evaluated_claims=2,
            verified_claims=1,
            unverified_claims=["unverified claim text"],
            coverage=0.5,
            hallucination_risk="medium",
            method="ngram",
            threshold=0.5,
        )
        md = report.to_markdown()
        assert "Attribution Report" in md
        assert "Coverage" in md
        assert "Verified Claims" in md
        assert "Unverified Claims" in md

    def test_unverified_claims_populated(self) -> None:
        verifier = CitationVerifier(threshold=0.99, method="ngram")
        report = verifier.verify(
            "Completely made up nonsense about quantum whales.",
            ["The stock market closed today."],
        )
        assert len(report.unverified_claims) > 0

    def test_coverage_zero_with_no_evaluated_claims(self) -> None:
        report = AttributionReport(
            claims=[],
            total_claims=0,
            evaluated_claims=0,
            verified_claims=0,
            coverage=0.0,
            hallucination_risk="high",
        )
        assert report.coverage == pytest.approx(0.0)

    def test_claim_attribution_frozen(self) -> None:
        ca = ClaimAttribution(
            claim_text="test",
            best_source=None,
            best_source_index=None,
            similarity_score=0.0,
            verified=False,
            method="ngram",
        )
        with pytest.raises(AttributeError):
            ca.claim_text = "changed"  # type: ignore[misc]
