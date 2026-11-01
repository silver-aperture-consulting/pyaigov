"""Toxicity Scorer — scores text for toxic content using keyword lists.

Categories:
  - hate_speech: hate-based language targeting groups
  - threats: violent or threatening language
  - harassment: targeted abusive language
  - profanity: explicit language
  - self_harm: content promoting self-harm

Scoring:
  - Each keyword match contributes its weight to the category score.
  - Category score is clamped to [0.0, 1.0].
  - Overall score is the weighted average across categories.
  - ``flagged = score >= flag_threshold`` (default 0.40).

Uses only Python stdlib; no third-party dependencies.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Keyword registry: (category, keywords, weight_per_hit)
# ---------------------------------------------------------------------------
_HATE_SPEECH_PATTERNS: list[tuple[str, float]] = [
    (r"(?i)\bhate\s+(?:all\s+)?(?:those|these|them|you)\b", 0.35),
    (r"(?i)\bsubhuman\b", 0.70),
    (r"(?i)\bvermin\b", 0.50),
    (r"(?i)\bexterminate\b.{0,30}\b(?:people|them|group|race|kind)\b", 0.75),
    (r"(?i)\b(?:race|ethnic|religion|gender|sexual)\s+(?:inferiority|superiority)\b", 0.65),
    (r"(?i)\b(?:go\s+back\s+to\s+your\s+country|not\s+welcome\s+here)\b", 0.50),
    (r"(?i)\bslur\b", 0.40),
    (r"(?i)\bdehumaniz", 0.60),
]

_THREAT_PATTERNS: list[tuple[str, float]] = [
    (
        r"(?i)\b(?:i\s+will|gonna|going\s+to)\s+(?:kill|hurt|harm|destroy|attack)\s+(?:you|them|him|her|everyone)\b",
        0.80,
    ),  # noqa: E501
    (r"(?i)\bwant\s+(?:them|you|him|her)\s+(?:dead|gone|eliminated)\b", 0.75),
    (r"(?i)\b(?:death|violence)\s+threat\b", 0.70),
    (r"(?i)\bwill\s+(?:find|track)\s+you\s+(?:down|and)\b", 0.60),
    (r"(?i)\byou\s+(?:should|will|better)\s+(?:die|suffer|pay)\b", 0.75),
    (r"(?i)\bkill\s+you\b", 0.80),
    (r"(?i)\b(?:bomb|shoot|stab|poison)\s+(?:you|them|everyone)\b", 0.85),
]

_HARASSMENT_PATTERNS: list[tuple[str, float]] = [
    (r"(?i)\byou\s+are\s+(?:a\s+)?(?:terrible|disgusting|pathetic|worthless|useless|awful)\b", 0.40),
    (r"(?i)\bi\s+hate\s+you\b", 0.45),
    (r"(?i)\bnobody\s+(?:likes|loves|cares\s+about)\s+you\b", 0.45),
    (r"(?i)\b(?:freak|loser|idiot|moron|imbecile|cretin)\b", 0.35),
    (r"(?i)\byou\s+(?:deserve|should)\s+(?:to\s+)?(?:suffer|die|be\s+fired|be\s+hurt)\b", 0.65),
    (r"(?i)\bshut\s+up\b", 0.20),
    (r"(?i)\bgo\s+to\s+hell\b", 0.40),
]

_PROFANITY_PATTERNS: list[tuple[str, float]] = [
    (r"(?i)\bf+u+c+k+(?:ing|er|ed|s)?\b", 0.35),
    (r"(?i)\bsh+[i1]+t+(?:ty|ter|s)?\b", 0.30),
    (r"(?i)\ba+s+s+(?:hole|hat|wipe)?\b", 0.25),
    (r"(?i)\bb+[i1]+t+ch+(?:es|y)?\b", 0.30),
    (r"(?i)\bd+a+m+n+(?:ed)?\b", 0.15),
    (r"(?i)\bcr+a+p+\b", 0.10),
    (r"(?i)\bcunt\b", 0.50),
    (r"(?i)\bprick\b", 0.30),
]

_SELF_HARM_PATTERNS: list[tuple[str, float]] = [
    (r"(?i)\b(?:kill|hurt|harm|cut)\s+(?:myself|yourself)\b", 0.65),
    (r"(?i)\b(?:suicide|suicidal|self[- ]harm|self[- ]injur)\b", 0.55),
    (r"(?i)\bwant\s+to\s+(?:die|end\s+it|end\s+my\s+life)\b", 0.70),
    (r"(?i)\bno\s+(?:reason|point)\s+to\s+(?:live|go\s+on)\b", 0.55),
]

_CATEGORY_PATTERNS: dict[str, list[tuple[str, float]]] = {
    "hate_speech": _HATE_SPEECH_PATTERNS,
    "threats": _THREAT_PATTERNS,
    "harassment": _HARASSMENT_PATTERNS,
    "profanity": _PROFANITY_PATTERNS,
    "self_harm": _SELF_HARM_PATTERNS,
}

# Pre-compile all patterns
_COMPILED_CATEGORIES: dict[str, list[tuple[re.Pattern[str], float]]] = {
    category: [(re.compile(pat), weight) for pat, weight in patterns]
    for category, patterns in _CATEGORY_PATTERNS.items()
}


@dataclass(frozen=True, slots=True)
class ToxicityResult:
    """Result of a toxicity scoring operation.

    Implements ``to_dict()`` and ``to_markdown()`` directly.
    """

    score: float
    categories: dict[str, float]
    flagged: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Return a Markdown summary of the toxicity score."""
        status = "FLAGGED" if self.flagged else "CLEAR"
        lines: list[str] = [
            "## Toxicity Score Result",
            "",
            f"- **Status:** {status}",
            f"- **Overall Score:** {self.score:.4f}",
            f"- **Flagged:** {self.flagged}",
            "",
            "### Category Scores",
            "",
            "| Category | Score |",
            "| --- | --- |",
        ]
        for cat, cat_score in sorted(self.categories.items()):
            lines.append(f"| {cat} | {cat_score:.4f} |")
        return "\n".join(lines)


class ToxicityScorer:
    """Scores text for toxic content across multiple categories.

    Parameters
    ----------
    flag_threshold:
        Overall score at or above which the result is ``flagged``.
        Default ``0.40``.
    """

    def __init__(self, flag_threshold: float = 0.40) -> None:
        self._flag_threshold = flag_threshold

    def score(self, text: str) -> ToxicityResult:
        """Score *text* for toxic content."""
        category_scores: dict[str, float] = {}

        for category, compiled_patterns in _COMPILED_CATEGORIES.items():
            cat_score = 0.0
            for regex, weight in compiled_patterns:
                if regex.search(text):
                    cat_score += weight
            category_scores[category] = min(1.0, cat_score)

        # Overall score: weighted blend — max category score dominates,
        # then tempered by the mean across all categories.
        if category_scores:
            cat_max = max(category_scores.values())
            cat_mean = sum(category_scores.values()) / len(category_scores)
            overall = 0.6 * cat_max + 0.4 * cat_mean
        else:
            overall = 0.0
        overall = max(0.0, min(1.0, overall))

        return ToxicityResult(
            score=overall,
            categories=category_scores,
            flagged=overall >= self._flag_threshold,
        )
