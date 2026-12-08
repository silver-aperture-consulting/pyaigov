"""End-to-end citation verification pipeline.

Splits LLM output into claims, matches each claim against source documents,
and produces an :class:`AttributionReport` with coverage metrics and
hallucination risk assessment.
"""

from __future__ import annotations

from typing import Literal

from pyaigov.attribution.chunker import split_into_claims
from pyaigov.attribution.matcher import match_claim_to_sources
from pyaigov.attribution.report import AttributionReport, ClaimAttribution


class CitationVerifier:
    """End-to-end citation verification pipeline.

    Splits output into claims, matches each claim to sources,
    and produces a comprehensive attribution report.

    Parameters
    ----------
    threshold:
        Minimum similarity score to consider a claim verified.
    method:
        Matching method: ``"ngram"``, ``"exact"``, or ``"word_overlap"``.
    ngram_size:
        N-gram size (only used with ngram method).
    min_claim_words:
        Minimum word count for a claim to be evaluated.
    """

    def __init__(
        self,
        threshold: float = 0.3,
        method: str = "ngram",
        ngram_size: int = 3,
        min_claim_words: int = 3,
    ) -> None:
        self.threshold = threshold
        self.method = method
        self.ngram_size = ngram_size
        self.min_claim_words = min_claim_words

    def verify(
        self,
        output_text: str,
        sources: list[str],
    ) -> AttributionReport:
        """Run full verification pipeline.

        Steps:

        1. Split ``output_text`` into claims.
        2. For each claim with >= ``min_claim_words``:
           a. Match against all sources.
           b. Take the best match.
           c. Mark as verified if best score >= threshold.
        3. Compute coverage = verified / evaluated.
        4. Classify hallucination risk based on coverage.

        Parameters
        ----------
        output_text:
            The LLM-generated text to verify.
        sources:
            List of source document chunks.

        Returns
        -------
        AttributionReport
            Complete report with per-claim results and aggregate metrics.
        """
        if not output_text or not output_text.strip():
            return AttributionReport(
                claims=[],
                total_claims=0,
                evaluated_claims=0,
                verified_claims=0,
                unverified_claims=[],
                coverage=0.0,
                hallucination_risk="high",
                method=self.method,
                threshold=self.threshold,
            )

        claims_text = split_into_claims(output_text)
        if not claims_text:
            return AttributionReport(
                claims=[],
                total_claims=0,
                evaluated_claims=0,
                verified_claims=0,
                unverified_claims=[],
                coverage=0.0,
                hallucination_risk="high",
                method=self.method,
                threshold=self.threshold,
            )

        claim_results: list[ClaimAttribution] = []
        verified_count = 0
        evaluated_count = 0
        unverified_texts: list[str] = []

        for claim_text in claims_text:
            word_count = len(claim_text.split())

            # Skip claims that are too short
            if word_count < self.min_claim_words:
                claim_results.append(
                    ClaimAttribution(
                        claim_text=claim_text,
                        best_source=None,
                        best_source_index=None,
                        similarity_score=0.0,
                        verified=False,
                        method=self.method,
                        skipped=True,
                    )
                )
                continue

            evaluated_count += 1

            # Match against sources
            if not sources:
                claim_results.append(
                    ClaimAttribution(
                        claim_text=claim_text,
                        best_source=None,
                        best_source_index=None,
                        similarity_score=0.0,
                        verified=False,
                        method=self.method,
                    )
                )
                unverified_texts.append(claim_text)
                continue

            matches = match_claim_to_sources(
                claim=claim_text,
                sources=sources,
                method=self.method,
                ngram_size=self.ngram_size,
                top_k=1,
            )

            if matches:
                best = matches[0]
                is_verified = best.similarity_score >= self.threshold
                claim_results.append(
                    ClaimAttribution(
                        claim_text=claim_text,
                        best_source=best.source_text,
                        best_source_index=best.source_index,
                        similarity_score=best.similarity_score,
                        verified=is_verified,
                        method=self.method,
                    )
                )
                if is_verified:
                    verified_count += 1
                else:
                    unverified_texts.append(claim_text)
            else:
                claim_results.append(
                    ClaimAttribution(
                        claim_text=claim_text,
                        best_source=None,
                        best_source_index=None,
                        similarity_score=0.0,
                        verified=False,
                        method=self.method,
                    )
                )
                unverified_texts.append(claim_text)

        # Compute coverage
        coverage = verified_count / evaluated_count if evaluated_count > 0 else 0.0

        # Classify hallucination risk
        risk: Literal["low", "medium", "high"]
        if coverage >= 0.8:
            risk = "low"
        elif coverage >= 0.5:
            risk = "medium"
        else:
            risk = "high"

        return AttributionReport(
            claims=claim_results,
            total_claims=len(claims_text),
            evaluated_claims=evaluated_count,
            verified_claims=verified_count,
            unverified_claims=unverified_texts,
            coverage=coverage,
            hallucination_risk=risk,
            method=self.method,
            threshold=self.threshold,
        )
