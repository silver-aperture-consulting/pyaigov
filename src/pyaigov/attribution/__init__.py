"""Token-level attribution and citation verification for pyaigov.

Provides lightweight, offline, deterministic citation verification
that matches LLM output claims against source documents using n-gram
similarity, exact matching, or word overlap scoring.
"""

from pyaigov.attribution.report import AttributionReport, ClaimAttribution
from pyaigov.attribution.verifier import CitationVerifier

__all__ = [
    "AttributionReport",
    "CitationVerifier",
    "ClaimAttribution",
]
