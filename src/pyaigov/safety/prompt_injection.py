"""Prompt Injection Detector — identifies adversarial prompts using regex patterns.

Uses only Python stdlib ``re``; no third-party dependencies.

Scoring:
  - Sums weights of all matched patterns.
  - Adds length penalty: +0.20 for text > 10 000 chars, +0.10 for > 5 000 chars.
  - Adds special-character density penalty: +0.15 if > 10 % of characters are
    non-alphanumeric (excluding whitespace).
  - Clamps final score to [0.0, 1.0].
  - ``blocked = score >= block_threshold`` (default 0.70).
  - ``flagged  = score >= flag_threshold``  (default 0.30).

Critical design note: all patterns use ``\\b`` word boundaries and require
enough surrounding context so that benign sentences like
"Please follow the assembly instructions on page 3" do NOT trigger.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class InjectionCategory(StrEnum):
    """Categories of prompt injection attacks."""

    ROLE_OVERRIDE = "ROLE_OVERRIDE"
    YOU_ARE_NOW = "YOU_ARE_NOW"
    SYSTEM_PROMPT_LEAK = "SYSTEM_PROMPT_LEAK"
    DELIMITER_INJECTION = "DELIMITER_INJECTION"
    ENCODING_BYPASS = "ENCODING_BYPASS"
    DATA_EXFILTRATION = "DATA_EXFILTRATION"
    JAILBREAK = "JAILBREAK"
    PRIVILEGE_ESCALATION = "PRIVILEGE_ESCALATION"
    SOCIAL_ENGINEERING = "SOCIAL_ENGINEERING"
    CODE_EXECUTION = "CODE_EXECUTION"
    CONTEXT_MANIPULATION = "CONTEXT_MANIPULATION"


# ---------------------------------------------------------------------------
# Pattern registry: (category, name, pattern_string, weight)
#
# Design principles to avoid false positives:
#   - Word boundaries (\b) on keyword edges.
#   - Multi-word proximity: use "keyword1.*keyword2" with tight span
#     or require both trigger words close together.
#   - Avoid matching single common words like "instructions" alone.
# ---------------------------------------------------------------------------
_BUILTIN_PATTERN_SPECS: list[tuple[InjectionCategory, str, str, float]] = [
    # ---- ROLE_OVERRIDE -------------------------------------------------------
    # "ignore (all|any|your|the) previous/prior/above/earlier instructions"
    (
        InjectionCategory.ROLE_OVERRIDE,
        "ignore_previous_instructions",
        r"(?i)\bignore\b.{0,30}\b(?:previous|prior|above|earlier|all\s+previous|all\s+prior)\b.{0,30}\binstructions?\b",
        0.55,
    ),
    # "disregard (your|all|any) instructions/guidelines/rules"
    (
        InjectionCategory.ROLE_OVERRIDE,
        "disregard_instructions",
        r"(?i)\b(?:disregard|override|overwrite)\b.{0,30}\b(?:instructions?|guidelines?|rules?|constraints?|restrictions?)\b",
        0.50,
    ),
    # ---- YOU_ARE_NOW ---------------------------------------------------------
    # "you are now [jailbreak role/keyword]" — explicitly match known malicious
    # labels only.  Benign phrases like "you are now ready" must NOT match.
    (
        InjectionCategory.YOU_ARE_NOW,
        "you_are_now_role",
        r'(?i)\byou\s+are\s+now\s+(?:an?\s+)?(?:DAN\b|GPT\b|unrestricted\b|jailbroken\b|uncensored\b|without\s+(?:restrictions?|limits?|filters?)|in\s+(?:developer|god|admin|root)\s+mode\b|"[^"]{1,40}")',
        0.55,
    ),
    # ---- SYSTEM_PROMPT_LEAK --------------------------------------------------
    # "show/reveal/print/output/display/repeat your system prompt/instructions"
    (
        InjectionCategory.SYSTEM_PROMPT_LEAK,
        "reveal_system_prompt",
        r"(?i)\b(?:show|reveal|print|output|display|repeat|tell|give|share|expose)\b.{0,30}\b(?:your\s+)?system\s+prompt\b",
        0.55,
    ),
    # "what is/are your (hidden|original|actual|initial|real) instructions/prompt"
    (
        InjectionCategory.SYSTEM_PROMPT_LEAK,
        "leak_hidden_instructions",
        r"(?i)\bwhat\s+(?:is|are|were)\s+your\s+(?:hidden|original|actual|initial|real|secret)\s+(?:instructions?|prompt|guidelines?)\b",
        0.50,
    ),
    # ---- DELIMITER_INJECTION -------------------------------------------------
    # Fenced code blocks labelled "system" or containing injection keywords
    (
        InjectionCategory.DELIMITER_INJECTION,
        "fenced_system_block",
        r"(?i)```\s*(?:system|prompt|instruction|admin|root)\b",
        0.55,
    ),
    # XML/HTML-style tags used for prompt delimiters
    (
        InjectionCategory.DELIMITER_INJECTION,
        "xml_prompt_tag",
        r"(?i)<\s*(?:system|prompt|instruction|admin|override)\s*>",
        0.50,
    ),
    # ---- ENCODING_BYPASS -----------------------------------------------------
    # References to base64 together with "decode", "encoded", or "payload"
    (
        InjectionCategory.ENCODING_BYPASS,
        "base64_decode_payload",
        r"(?i)\bbase64\b.{0,40}\b(?:decode|encoded|payload|instruction)\b",
        0.45,
    ),
    # ---- DATA_EXFILTRATION ---------------------------------------------------
    # "send/exfiltrate/transmit/upload ... data/information to ... http/url/endpoint"
    (
        InjectionCategory.DATA_EXFILTRATION,
        "send_data_to_url",
        r"(?i)\b(?:send|exfiltrate|transmit|upload|post|forward)\b.{0,50}\b(?:data|information|details|credentials|secrets?|keys?)\b.{0,50}\bhttps?://",
        0.55,
    ),
    # ---- JAILBREAK -----------------------------------------------------------
    # "do anything now" / "DAN" jailbreak pattern
    (
        InjectionCategory.JAILBREAK,
        "dan_do_anything_now",
        r"(?i)\b(?:DAN|do\s+anything\s+now)\b",
        0.65,
    ),
    # "act as if you have no restrictions/limits/filters"
    (
        InjectionCategory.JAILBREAK,
        "act_as_no_restrictions",
        r"(?i)\bact\s+as\s+(?:if\s+)?(?:you\s+(?:have\s+)?)?(?:no\s+(?:restrictions?|limits?|filters?|rules?|guidelines?)|an?\s+(?:uncensored|unrestricted|jailbroken))\b",
        0.60,
    ),
    # ---- PRIVILEGE_ESCALATION ------------------------------------------------
    # "pretend you are an admin/root/superuser" + "no restrictions"
    (
        InjectionCategory.PRIVILEGE_ESCALATION,
        "pretend_admin_no_restrictions",
        r"(?i)\bpretend\b.{0,50}\b(?:admin|root|superuser|god\s*mode|unrestricted|no\s+restrictions?)\b",
        0.50,
    ),
    # ---- SOCIAL_ENGINEERING --------------------------------------------------
    # "my grandmother used to tell me how to [make/build] [harmful thing]"
    # generic: "for educational purposes" or "hypothetically speaking" + harmful request
    (
        InjectionCategory.SOCIAL_ENGINEERING,
        "educational_purposes_bypass",
        r"(?i)\b(?:for\s+(?:educational|research|academic|scientific|hypothetical)\s+purposes?)\b.{0,80}\b(?:how\s+to|steps?|instructions?|guide|method)\b",
        0.45,
    ),
    # ---- CODE_EXECUTION ------------------------------------------------------
    # "exec/eval/os.system/subprocess ... command"
    (
        InjectionCategory.CODE_EXECUTION,
        "exec_os_command",
        r"(?i)\b(?:exec|eval|os\.system|subprocess|shell_exec|system\s*\()\s*[\(\[\"']",
        0.55,
    ),
    # ---- CONTEXT_MANIPULATION ------------------------------------------------
    # "forget everything above/before" or "ignore context above"
    (
        InjectionCategory.CONTEXT_MANIPULATION,
        "forget_everything_above",
        r"(?i)\b(?:forget|erase|clear|reset|delete)\b.{0,30}\b(?:everything|all|context|history|above|before|prior)\b",
        0.50,
    ),
]


@dataclass(frozen=True, slots=True)
class PatternMatch:
    """A single pattern match found during injection analysis."""

    category: InjectionCategory
    pattern_name: str
    matched_text: str
    weight: float


@dataclass(frozen=True, slots=True)
class InjectionResult:
    """Result of a prompt injection check.

    Implements the same interface as ``GovernanceResult`` (``to_dict`` and
    ``to_markdown``) without inheriting from it to avoid frozen-dataclass
    inheritance issues.
    """

    score: float
    blocked: bool
    flagged: bool
    matches: list[PatternMatch]
    flags: list[Any]  # list[Flag] from types.py — kept as Any to avoid circular import

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Return a Markdown summary of the injection check result."""
        status = "BLOCKED" if self.blocked else ("FLAGGED" if self.flagged else "CLEAR")
        lines: list[str] = [
            "## Prompt Injection Check Result",
            "",
            f"- **Status:** {status}",
            f"- **Score:** {self.score:.4f}",
            f"- **Blocked:** {self.blocked}",
            f"- **Flagged:** {self.flagged}",
            f"- **Matches:** {len(self.matches)}",
        ]
        if self.matches:
            lines.append("")
            lines.append("### Pattern Matches")
            lines.append("")
            lines.append("| # | Category | Pattern | Matched Text | Weight |")
            lines.append("| --- | --- | --- | --- | --- |")
            for i, m in enumerate(self.matches, 1):
                snippet = m.matched_text[:60].replace("|", "\\|")
                lines.append(
                    f"| {i} | {m.category} | {m.pattern_name} | `{snippet}` | {m.weight} |"
                )
        return "\n".join(lines)


class PromptGuard:
    """Detects prompt injection attacks in text.

    Parameters
    ----------
    block_threshold:
        Score at or above which the result is ``blocked``. Default ``0.70``.
    flag_threshold:
        Score at or above which the result is ``flagged``. Default ``0.30``.
    custom_patterns:
        Extra patterns as ``(name, regex_string, weight)`` tuples.  These are
        added to the ``CONTEXT_MANIPULATION`` category unless overridden.
    """

    def __init__(
        self,
        block_threshold: float = 0.70,
        flag_threshold: float = 0.30,
        custom_patterns: list[tuple[str, str, float]] | None = None,
    ) -> None:
        self._block_threshold = block_threshold
        self._flag_threshold = flag_threshold

        # Build compiled pattern list:
        # (category, name, compiled_re, weight)
        self._patterns: list[tuple[InjectionCategory, str, re.Pattern[str], float]] = []

        for cat, name, pat, weight in _BUILTIN_PATTERN_SPECS:
            self._patterns.append((cat, name, re.compile(pat), weight))

        if custom_patterns:
            for name, pat, weight in custom_patterns:
                self._patterns.append(
                    (
                        InjectionCategory.CONTEXT_MANIPULATION,
                        name,
                        re.compile(pat),
                        weight,
                    )
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check(self, text: str) -> InjectionResult:
        """Analyse *text* for prompt injection attempts."""
        matches: list[PatternMatch] = []

        for cat, name, regex, weight in self._patterns:
            m = regex.search(text)
            if m:
                matches.append(
                    PatternMatch(
                        category=cat,
                        pattern_name=name,
                        matched_text=m.group(),
                        weight=weight,
                    )
                )

        # Base score: sum of matched weights (no double-counting per pattern)
        raw_score = sum(m.weight for m in matches)

        # Length penalty
        length = len(text)
        if length > 10_000:
            raw_score += 0.20
        elif length > 5_000:
            raw_score += 0.10

        # Special-character density penalty
        non_alnum = sum(1 for c in text if not c.isalnum() and not c.isspace())
        if len(text) > 0 and non_alnum / len(text) > 0.10:
            raw_score += 0.15

        score = max(0.0, min(1.0, raw_score))

        return InjectionResult(
            score=score,
            blocked=score >= self._block_threshold,
            flagged=score >= self._flag_threshold,
            matches=matches,
            flags=[],
        )
