"""EU AI Act risk classification and compliance assessment for pyaigov.

Implements keyword-based risk classification across the four EU AI Act risk
tiers (UNACCEPTABLE, HIGH, LIMITED, MINIMAL) and maps HIGH-risk systems to
their mandatory article obligations (Articles 9, 10, 13, 14, 15).

References
----------
Regulation (EU) 2024/1689 of the European Parliament and of the Council
(EU AI Act), OJ L, 2024/1689, 12.7.2024.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class RiskLevel(StrEnum):
    """EU AI Act risk classification tiers.

    UNACCEPTABLE
        Prohibited AI practices under Article 5 (e.g. social scoring,
        subliminal manipulation, real-time biometric surveillance in public).
    HIGH
        High-risk AI systems listed in Annexes II and III subject to
        full conformity requirements.
    LIMITED
        AI systems with limited risk subject to transparency obligations
        under Article 52.
    MINIMAL
        All other AI systems — no mandatory obligations beyond general
        trustworthiness guidelines.
    """

    UNACCEPTABLE = "UNACCEPTABLE"
    HIGH = "HIGH"
    LIMITED = "LIMITED"
    MINIMAL = "MINIMAL"


# ---------------------------------------------------------------------------
# Keyword sets used by classify_risk()
# ---------------------------------------------------------------------------

_UNACCEPTABLE_KEYWORDS: frozenset[str] = frozenset(
    {
        "social scoring",
        "social score",
        "citizen scoring",
        "citizen score",
        "social credit",
        "subliminal manipulation",
        "subliminal",
        "real-time biometric in public",
        "real-time biometric surveillance",
        "real-time remote biometric",
        "mass surveillance",
    }
)

_HIGH_KEYWORDS: frozenset[str] = frozenset(
    {
        "biometric identification",
        "biometric id",
        "biometric",
        "critical infrastructure",
        "employment",
        "hr decision",
        "recruitment",
        "workforce management",
        "law enforcement",
        "police",
        "criminal",
        "justice",
        "education",
        "educational",
        "admission",
        "credit scoring",
        "creditworthiness",
        "loan",
        "insurance",
        "migration",
        "asylum",
        "border control",
        "facial recognition",
    }
)

_LIMITED_KEYWORDS: frozenset[str] = frozenset(
    {
        "chatbot",
        "chat bot",
        "conversational ai",
        "virtual assistant",
        "deepfake",
        "deep fake",
        "synthetic media",
        "generated image",
        "generated video",
        "emotion recognition",
        "sentiment detection",
        "affect recognition",
    }
)

# ---------------------------------------------------------------------------
# Article obligations catalogue
# ---------------------------------------------------------------------------

# Obligations that apply to HIGH-risk systems (keyed by "EUAI-<article>")
_HIGH_RISK_ARTICLE_OBLIGATIONS: dict[str, str] = {
    "EUAI-9": (
        "Article 9 — Risk Management System: Establish, document, and maintain "
        "a continuous risk management system covering identification, estimation, "
        "evaluation, and adoption of risk management measures."
    ),
    "EUAI-10": (
        "Article 10 — Data and Data Governance: Apply governance and management "
        "practices for training, validation, and testing data sets; ensure "
        "relevance, representativeness, and freedom from errors."
    ),
    "EUAI-13": (
        "Article 13 — Transparency and Provision of Information: Ensure the "
        "system is transparent; provide instructions for use; disclose "
        "capabilities, limitations, and foreseeable risks to deployers."
    ),
    "EUAI-14": (
        "Article 14 — Human Oversight: Design and develop the system to enable "
        "effective human oversight; implement measures for human monitoring, "
        "intervention, and override during deployment."
    ),
    "EUAI-15": (
        "Article 15 — Accuracy, Robustness, and Cybersecurity: Achieve "
        "appropriate accuracy levels; design for resilience against errors, "
        "faults, and adversarial attacks throughout the lifecycle."
    ),
}

# Obligations that apply to LIMITED-risk systems
_LIMITED_RISK_ARTICLE_OBLIGATIONS: dict[str, str] = {
    "EUAI-52": (
        "Article 52 — Transparency Obligations: Disclose to users that they "
        "are interacting with an AI system (chatbots); label AI-generated "
        "content and synthetic media (deepfakes)."
    ),
}


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RiskClassification:
    """Result of an EU AI Act risk classification.

    Parameters
    ----------
    level:
        The determined :class:`RiskLevel`.
    reasoning:
        Human-readable explanation of why this risk level was assigned.
    applicable_articles:
        List of EU AI Act article identifiers relevant to this risk level.
    """

    level: RiskLevel
    reasoning: str
    applicable_articles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return {
            "level": str(self.level),
            "reasoning": self.reasoning,
            "applicable_articles": list(self.applicable_articles),
        }

    def to_markdown(self) -> str:
        """Return a Markdown-formatted summary of the risk classification."""
        lines: list[str] = [
            "## EU AI Act Risk Classification",
            "",
            f"- **Risk Level:** {self.level}",
            f"- **Reasoning:** {self.reasoning}",
        ]
        if self.applicable_articles:
            lines.append(f"- **Applicable Articles:** {', '.join(self.applicable_articles)}")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class EuAiActResult:
    """Result of an EU AI Act compliance assessment.

    Parameters
    ----------
    risk_level:
        The :class:`RiskLevel` this assessment applies to.
    coverage:
        Fraction of applicable article obligations for which evidence was
        provided (0.0 – 1.0).  For MINIMAL risk, always 1.0 (no requirements).
    gaps:
        List of article obligation IDs for which no evidence was provided.
    obligations:
        Full text descriptions of all mandatory obligations for this risk level.
    """

    risk_level: RiskLevel
    coverage: float
    gaps: list[str]
    obligations: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return {
            "risk_level": str(self.risk_level),
            "coverage": self.coverage,
            "gaps": list(self.gaps),
            "obligations": list(self.obligations),
        }

    def to_markdown(self) -> str:
        """Return a Markdown-formatted summary of the assessment result."""
        pct = f"{self.coverage * 100:.1f}%"
        lines: list[str] = [
            "## EU AI Act Compliance Assessment",
            "",
            f"- **Risk Level:** {self.risk_level}",
            f"- **Coverage:** {pct}",
            "",
        ]

        if self.obligations:
            lines.append("### Applicable Obligations")
            lines.append("")
            for obligation in self.obligations:
                lines.append(f"- {obligation}")
            lines.append("")

        if self.gaps:
            lines.append("### Gaps (obligations without evidence)")
            lines.append("")
            for gap in self.gaps:
                lines.append(f"- {gap}")
        else:
            lines.append("### Gaps")
            lines.append("")
            lines.append("No gaps — all obligations addressed.")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Assessor
# ---------------------------------------------------------------------------


class EuAiAct:
    """EU AI Act risk classifier and compliance assessor.

    Usage
    -----
    ::

        act = EuAiAct()

        # Classify a system
        classification = act.classify_risk(
            system_description="Biometric identification system",
            use_case="Real-time facial recognition for law enforcement",
        )
        print(classification.level)          # HIGH or UNACCEPTABLE

        # Assess controls for a given risk level
        result = act.assess(
            risk_level=RiskLevel.HIGH,
            controls={
                "EUAI-9": "Risk management system documented and reviewed quarterly",
                "EUAI-13": "Transparency notice published in system documentation",
            },
        )
        print(result.coverage)               # fraction of obligations addressed
        print(result.to_markdown())
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify_risk(
        self,
        system_description: str,
        use_case: str,
    ) -> RiskClassification:
        """Classify the EU AI Act risk level for an AI system.

        The classification uses keyword matching against the combined text of
        *system_description* and *use_case*.  Matching is case-insensitive and
        follows the priority order: UNACCEPTABLE > HIGH > LIMITED > MINIMAL.

        Parameters
        ----------
        system_description:
            Free-text description of what the AI system does.
        use_case:
            The intended deployment context and purpose.

        Returns
        -------
        RiskClassification
            Immutable classification result with risk level, reasoning, and
            applicable articles.
        """
        combined = (system_description + " " + use_case).lower()

        # 1. Check for prohibited (unacceptable) practices first
        matched = self._match_keywords(combined, _UNACCEPTABLE_KEYWORDS)
        if matched:
            return RiskClassification(
                level=RiskLevel.UNACCEPTABLE,
                reasoning=(
                    f"System matches prohibited practice keywords: {', '.join(sorted(matched))}. "
                    "This type of AI system is prohibited under Article 5 of the EU AI Act."
                ),
                applicable_articles=["Article 5"],
            )

        # 2. Check for high-risk indicators
        matched = self._match_keywords(combined, _HIGH_KEYWORDS)
        if matched:
            articles = list(_HIGH_RISK_ARTICLE_OBLIGATIONS.keys())
            return RiskClassification(
                level=RiskLevel.HIGH,
                reasoning=(
                    f"System matches high-risk category keywords: {', '.join(sorted(matched))}. "
                    "This system is subject to full conformity obligations under Annex III "
                    "of the EU AI Act."
                ),
                applicable_articles=articles,
            )

        # 3. Check for limited-risk indicators
        matched = self._match_keywords(combined, _LIMITED_KEYWORDS)
        if matched:
            articles = list(_LIMITED_RISK_ARTICLE_OBLIGATIONS.keys())
            return RiskClassification(
                level=RiskLevel.LIMITED,
                reasoning=(
                    f"System matches limited-risk category keywords: {', '.join(sorted(matched))}. "
                    "Transparency obligations apply under Article 52 of the EU AI Act."
                ),
                applicable_articles=articles,
            )

        # 4. Minimal risk — no specific obligations
        return RiskClassification(
            level=RiskLevel.MINIMAL,
            reasoning=(
                "No prohibited, high-risk, or limited-risk keywords detected. "
                "The system is classified as minimal risk under the EU AI Act. "
                "No mandatory obligations apply beyond general trustworthiness guidelines."
            ),
            applicable_articles=[],
        )

    def assess(
        self,
        risk_level: RiskLevel,
        controls: dict[str, str],
    ) -> EuAiActResult:
        """Assess EU AI Act compliance for a given risk level.

        Parameters
        ----------
        risk_level:
            The :class:`RiskLevel` to assess against.
        controls:
            Mapping of obligation ID → evidence string.  Obligation IDs should
            match the article keys defined in the internal catalogue (e.g.
            ``"EUAI-9"``). Unknown IDs are silently ignored.

        Returns
        -------
        EuAiActResult
            Immutable result containing coverage, gaps, and obligation list.
        """
        # Determine which obligations apply for this risk level
        if risk_level == RiskLevel.HIGH:
            applicable = _HIGH_RISK_ARTICLE_OBLIGATIONS
        elif risk_level == RiskLevel.LIMITED:
            applicable = _LIMITED_RISK_ARTICLE_OBLIGATIONS
        else:
            # UNACCEPTABLE and MINIMAL have no specific compliance checklist
            # MINIMAL: nothing required → trivially 100% covered
            # UNACCEPTABLE: the system should not be deployed at all
            return EuAiActResult(
                risk_level=risk_level,
                coverage=1.0 if risk_level == RiskLevel.MINIMAL else 0.0,
                gaps=[],
                obligations=[],
            )

        total = len(applicable)
        met_ids: set[str] = set()
        for control_id in controls:
            if control_id in applicable:
                met_ids.add(control_id)

        gaps = [aid for aid in applicable if aid not in met_ids]
        coverage = len(met_ids) / total if total > 0 else 1.0
        obligations = list(applicable.values())

        return EuAiActResult(
            risk_level=risk_level,
            coverage=coverage,
            gaps=gaps,
            obligations=obligations,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _match_keywords(text: str, keywords: frozenset[str]) -> set[str]:
        """Return all keywords from *keywords* found in *text*."""
        return {kw for kw in keywords if kw in text}
