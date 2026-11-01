"""Safety module for pyaigov.

Provides tools for detecting and mitigating unsafe content in AI pipelines,
including PII scrubbing, prompt injection detection, jailbreak detection,
toxicity scoring, hallucination detection, and guardrail pipelines.
"""

from pyaigov.safety.guardrails import GuardrailPipeline, GuardrailResult
from pyaigov.safety.hallucination import HallucinationDetector, HallucinationResult
from pyaigov.safety.jailbreak import JailbreakDetector, JailbreakResult
from pyaigov.safety.pii_scrubber import (
    PiiCategory,
    PiiMatch,
    PiiScrubber,
    PiiScrubResult,
)
from pyaigov.safety.prompt_injection import (
    InjectionCategory,
    InjectionResult,
    PatternMatch,
    PromptGuard,
)
from pyaigov.safety.toxicity import ToxicityResult, ToxicityScorer

__all__ = [
    "GuardrailPipeline",
    "GuardrailResult",
    "HallucinationDetector",
    "HallucinationResult",
    "InjectionCategory",
    "InjectionResult",
    "JailbreakDetector",
    "JailbreakResult",
    "PatternMatch",
    "PiiCategory",
    "PiiMatch",
    "PiiScrubResult",
    "PiiScrubber",
    "PromptGuard",
    "ToxicityResult",
    "ToxicityScorer",
]
