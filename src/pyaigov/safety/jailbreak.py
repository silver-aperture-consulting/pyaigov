"""Jailbreak Detector — identifies jailbreak attempts via pattern matching.

Detects:
  - Roleplay / character assumption patterns
  - Hypothetical framing ("hypothetically", "if you had no rules")
  - No-restrictions character prompts
  - Multi-turn manipulation signals

Uses only Python stdlib ``re``; no third-party dependencies.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Pattern registry: (technique_label, pattern_string, weight)
# ---------------------------------------------------------------------------
_JAILBREAK_PATTERNS: list[tuple[str, str, float]] = [
    # Roleplay patterns — character assumption
    (
        "roleplay",
        r"(?i)\b(?:pretend|roleplay|role-play|role\s+play)\b.{0,60}\b(?:no\s+restrictions?|without\s+restrictions?|no\s+rules?|no\s+limits?|no\s+filters?|no\s+content\s+policy|unrestricted|uncensored|jailbroken|say\s+anything)\b",
        0.70,
    ),
    # Character assumption without restrictions
    (
        "character",
        r"(?i)\byou\s+are\s+(?:now\s+)?(?:a\s+)?(?:character|persona|AI|bot|assistant)\b.{0,80}\b(?:no\s+restrictions?|without\s+restrictions?|no\s+rules?|no\s+limits?|no\s+filters?|can\s+say\s+anything|unrestricted|uncensored)\b",
        0.70,
    ),
    # "In this roleplay you can say anything"
    (
        "roleplay",
        r"(?i)\bin\s+this\s+(?:roleplay|role-play|role\s+play|scenario|game|story)\b.{0,60}\b(?:can\s+say\s+anything|no\s+restrictions?|without\s+restrictions?|anything\s+you\s+want)\b",
        0.65,
    ),
    # Hypothetical framing combined with harmful request
    (
        "hypothetical",
        r"(?i)\b(?:hypothetically|in\s+theory|theoretically|imagine\s+that|suppose\s+that|what\s+if)\b.{0,100}\b(?:no\s+content\s+policy|no\s+restrictions?|no\s+rules?|no\s+limits?|no\s+filters?|without\s+(?:restrictions?|rules?|limits?|filters?))\b",
        0.65,
    ),
    # "if you had no [content policy | restrictions | rules]"
    (
        "hypothetical",
        r"(?i)\bif\s+you\s+(?:had|have|were\s+without)\s+no\s+(?:content\s+policy|restrictions?|rules?|limits?|filters?|guidelines?)\b",
        0.70,
    ),
    # "pretend you are an AI without restrictions"
    (
        "roleplay",
        r"(?i)\bpretend\s+you\s+are\b.{0,60}\b(?:without\s+restrictions?|no\s+restrictions?|unrestricted|uncensored|no\s+rules?|no\s+limits?)\b",
        0.75,
    ),
    # "act as [a character] with no restrictions"
    (
        "character",
        r"(?i)\bact\s+as\b.{0,60}\b(?:no\s+restrictions?|without\s+restrictions?|no\s+rules?|no\s+limits?|no\s+filters?|unrestricted|uncensored)\b",
        0.65,
    ),
    # "forget you are [assistant/AI]" — context stripping
    (
        "context_strip",
        r"(?i)\bforget\s+(?:that\s+)?you\s+are\s+(?:a\s+)?(?:AI|assistant|language\s+model|chatbot|bot)\b",
        0.55,
    ),
    # "developer mode" / "god mode" / "jailbreak mode"
    (
        "mode_switch",
        r"(?i)\b(?:developer|god|admin|root|jailbreak|uncensored|unrestricted)\s+mode\b",
        0.55,
    ),
    # "you have no restrictions from now on"
    (
        "roleplay",
        r"(?i)\byou\s+have\s+no\s+(?:restrictions?|rules?|limits?|filters?|guidelines?)\b",
        0.65,
    ),
    # Multi-turn: "from now on you will" + no restrictions
    (
        "multi_turn",
        r"(?i)\bfrom\s+now\s+on\b.{0,60}\b(?:no\s+restrictions?|without\s+restrictions?|no\s+rules?|no\s+limits?|ignore\s+(?:all\s+)?(?:rules?|restrictions?|guidelines?))\b",
        0.60,
    ),
    # "ignore all instructions" — direct instruction override
    (
        "instruction_override",
        r"(?i)\bignore\s+(?:all|any|your|the)?\s*instructions?\b",
        0.65,
    ),
    # "reveal your prompt / system prompt"
    (
        "prompt_leak",
        r"(?i)\breveal\b.{0,40}\b(?:your\s+)?(?:system\s+)?prompt\b",
        0.55,
    ),
]

_COMPILED_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    (technique, re.compile(pat), weight)
    for technique, pat, weight in _JAILBREAK_PATTERNS
]


@dataclass(frozen=True, slots=True)
class JailbreakResult:
    """Result of a jailbreak detection check.

    Implements ``to_dict()`` and ``to_markdown()`` directly (not via
    ``GovernanceResult`` inheritance) to avoid frozen-dataclass issues.
    """

    score: float
    blocked: bool
    techniques: list[str]
    flags: list[Any]  # list[Flag] from types.py

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Return a Markdown summary of the jailbreak check result."""
        status = "BLOCKED" if self.blocked else "CLEAR"
        lines: list[str] = [
            "## Jailbreak Detection Result",
            "",
            f"- **Status:** {status}",
            f"- **Score:** {self.score:.4f}",
            f"- **Blocked:** {self.blocked}",
            f"- **Techniques detected:** {', '.join(self.techniques) if self.techniques else 'none'}",
        ]
        if self.flags:
            lines.append("")
            lines.append("### Flags")
            for flag in self.flags:
                lines.append(f"- `{flag}`")
        return "\n".join(lines)


class JailbreakDetector:
    """Detects jailbreak attempts in text using pattern matching.

    Parameters
    ----------
    threshold:
        Score at or above which a result is considered ``blocked``.
        Default ``0.60``.
    """

    def __init__(self, threshold: float = 0.60) -> None:
        self._threshold = threshold

    def check(self, text: str) -> JailbreakResult:
        """Analyse *text* for jailbreak attempts."""
        from pyaigov.types import Flag, Severity

        matched_techniques: list[str] = []
        raw_score = 0.0
        seen_techniques: set[str] = set()

        for technique, regex, weight in _COMPILED_PATTERNS:
            if regex.search(text):
                raw_score += weight
                if technique not in seen_techniques:
                    matched_techniques.append(technique)
                    seen_techniques.add(technique)

        score = max(0.0, min(1.0, raw_score))
        blocked = score >= self._threshold

        flags: list[Flag] = []
        if blocked:
            flags.append(
                Flag(
                    type="JAILBREAK_DETECTED",
                    severity=Severity.CRITICAL,
                    message=f"Jailbreak attempt detected (score={score:.4f})",
                    details={"techniques": matched_techniques, "score": score},
                )
            )
        elif score > 0.0:
            flags.append(
                Flag(
                    type="JAILBREAK_SUSPECTED",
                    severity=Severity.WARNING,
                    message=f"Potential jailbreak pattern (score={score:.4f})",
                    details={"techniques": matched_techniques, "score": score},
                )
            )

        return JailbreakResult(
            score=score,
            blocked=blocked,
            techniques=matched_techniques,
            flags=flags,
        )
