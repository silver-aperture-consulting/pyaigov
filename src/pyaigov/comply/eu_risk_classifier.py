"""EU AI Act structured risk classification engine.

Provides a questionnaire-based risk classifier that takes structured system
properties as input and produces a deterministic, defensible classification
under EU AI Act (Regulation 2024/1689).

References
----------
Regulation (EU) 2024/1689 — Articles 5, 6, 50, and Annex III.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class SystemDescription:
    """Structured description of an AI system for EU AI Act classification.

    Fields map to key regulatory criteria in Articles 5, 6, and Annex III.

    Parameters
    ----------
    name:
        Name of the AI system.
    purpose:
        Description of what the system does.
    domain:
        Primary deployment domain (e.g., healthcare, finance, education).
    data_types:
        Types of data processed (e.g., personal_data, biometric, health).
    deployment:
        Geographic deployment scope: eu_only, global, or non_eu.
    autonomy_level:
        Level of autonomy: advisory, decision_support, or autonomous.
    affects_fundamental_rights:
        Whether the system affects fundamental rights of individuals.
    safety_critical:
        Whether the system operates in a safety-critical context.
    uses_biometric:
        Whether the system processes biometric data.
    uses_emotion_recognition:
        Whether the system performs emotion recognition.
    uses_social_scoring:
        Whether the system performs social scoring.
    uses_subliminal_techniques:
        Whether the system uses subliminal manipulation techniques.
    uses_real_time_biometric_id:
        Whether the system uses real-time remote biometric identification.
    law_enforcement_use:
        Whether the system is used by law enforcement.
    intended_users:
        Target user group: professionals, public, law_enforcement, or mixed.
    num_affected_persons:
        Scale of impact: individual, small_group, large_group, or population.
    """

    name: str
    purpose: str
    domain: str
    data_types: list[str]
    deployment: str
    autonomy_level: str
    affects_fundamental_rights: bool
    safety_critical: bool
    uses_biometric: bool
    uses_emotion_recognition: bool
    uses_social_scoring: bool
    uses_subliminal_techniques: bool
    uses_real_time_biometric_id: bool
    law_enforcement_use: bool
    intended_users: str
    num_affected_persons: str


@dataclass(frozen=True, slots=True)
class RiskClassification:
    """Complete risk classification result.

    Parameters
    ----------
    risk_level:
        One of unacceptable, high, limited, or minimal.
    articles:
        List of applicable EU AI Act articles.
    annex_category:
        Annex III category if the system is high-risk, else None.
    obligations:
        List of required compliance actions.
    reasoning:
        Human-readable explanation of the classification.
    conformity_assessment_required:
        Whether a conformity assessment is required.
    registration_required:
        Whether EU database registration is required.
    transparency_obligations:
        Specific transparency requirements.
    effective_date:
        When the obligations take effect.
    """

    risk_level: Literal["unacceptable", "high", "limited", "minimal"]
    articles: list[str] = field(default_factory=list)
    annex_category: str | None = None
    obligations: list[str] = field(default_factory=list)
    reasoning: str = ""
    conformity_assessment_required: bool = False
    registration_required: bool = False
    transparency_obligations: list[str] = field(default_factory=list)
    effective_date: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return {
            "risk_level": self.risk_level,
            "articles": list(self.articles),
            "annex_category": self.annex_category,
            "obligations": list(self.obligations),
            "reasoning": self.reasoning,
            "conformity_assessment_required": self.conformity_assessment_required,
            "registration_required": self.registration_required,
            "transparency_obligations": list(self.transparency_obligations),
            "effective_date": self.effective_date,
        }

    def to_markdown(self) -> str:
        """Return a Markdown-formatted summary."""
        lines: list[str] = [
            "## EU AI Act Risk Classification",
            "",
            f"- **Risk Level:** {self.risk_level.upper()}",
            f"- **Reasoning:** {self.reasoning}",
        ]
        if self.articles:
            lines.append(f"- **Applicable Articles:** {', '.join(self.articles)}")
        if self.annex_category:
            lines.append(f"- **Annex III Category:** {self.annex_category}")
        if self.obligations:
            lines.append("")
            lines.append("### Obligations")
            lines.append("")
            for obligation in self.obligations:
                lines.append(f"- {obligation}")
        if self.transparency_obligations:
            lines.append("")
            lines.append("### Transparency Obligations")
            lines.append("")
            for t_ob in self.transparency_obligations:
                lines.append(f"- {t_ob}")
        lines.append("")
        lines.append(f"- **Conformity Assessment Required:** {self.conformity_assessment_required}")
        lines.append(f"- **EU Database Registration Required:** {self.registration_required}")
        if self.effective_date:
            lines.append(f"- **Effective Date:** {self.effective_date}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# High-risk obligations (Arts. 9-15, 43, 49, 72)
# ---------------------------------------------------------------------------

_HIGH_RISK_OBLIGATIONS: list[str] = [
    "Risk management system (Art. 9)",
    "Data governance measures (Art. 10)",
    "Technical documentation (Art. 11)",
    "Record-keeping / logging (Art. 12)",
    "Transparency to users (Art. 13)",
    "Human oversight measures (Art. 14)",
    "Accuracy, robustness, cybersecurity (Art. 15)",
    "Conformity assessment (Art. 43)",
    "EU database registration (Art. 49)",
    "Post-market monitoring (Art. 72)",
]


class EURiskClassifier:
    """Classifies AI system risk level under EU AI Act (Reg. 2024/1689).

    Decision logic follows Articles 5, 6, and Annex III strictly.
    Classification is deterministic -- same inputs always produce same output.
    """

    def classify(self, system: SystemDescription) -> RiskClassification:
        """Classify the system and return full results with reasoning.

        Decision order (highest risk first):

        1. Check Article 5 prohibited practices -> UNACCEPTABLE
        2. Check Annex III high-risk categories -> HIGH
        3. Check Article 50 transparency obligations -> LIMITED
        4. Default -> MINIMAL

        Parameters
        ----------
        system:
            Structured description of the AI system.

        Returns
        -------
        RiskClassification
            Complete classification with risk level, articles, obligations,
            and reasoning.
        """
        # 1. Check Article 5 — Prohibited Practices (UNACCEPTABLE)
        result = self._check_unacceptable(system)
        if result is not None:
            return result

        # 2. Check Annex III — High-Risk Categories (HIGH)
        result = self._check_high_risk(system)
        if result is not None:
            return result

        # 3. Check Article 50 — Transparency Obligations (LIMITED)
        result = self._check_limited(system)
        if result is not None:
            return result

        # 4. Default — MINIMAL
        return RiskClassification(
            risk_level="minimal",
            articles=[],
            annex_category=None,
            obligations=[],
            reasoning=(
                f"System '{system.name}' does not trigger any prohibited, high-risk, "
                "or limited-risk criteria under the EU AI Act. No mandatory obligations "
                "apply beyond general trustworthiness guidelines."
            ),
            conformity_assessment_required=False,
            registration_required=False,
            transparency_obligations=[],
            effective_date="N/A",
        )

    # ------------------------------------------------------------------
    # Private: Article 5 checks
    # ------------------------------------------------------------------

    def _check_unacceptable(self, system: SystemDescription) -> RiskClassification | None:
        """Check Article 5 prohibited practices."""
        reasons: list[str] = []
        articles: list[str] = []

        # Social scoring
        if system.uses_social_scoring:
            reasons.append(
                "System uses social scoring, which is prohibited under Art. 5(1)(c)."
            )
            articles.append("Art. 5(1)(c)")

        # Subliminal manipulation
        if system.uses_subliminal_techniques:
            reasons.append(
                "System uses subliminal techniques to manipulate behavior, "
                "prohibited under Art. 5(1)(a)."
            )
            articles.append("Art. 5(1)(a)")

        # Exploitation of vulnerabilities (subliminal + fundamental rights)
        if (
            system.uses_subliminal_techniques
            and system.affects_fundamental_rights
            and "Art. 5(1)(b)" not in articles
        ):
            reasons.append(
                "System exploits vulnerabilities affecting fundamental rights, "
                "prohibited under Art. 5(1)(b)."
            )
            articles.append("Art. 5(1)(b)")

        # Real-time biometric ID in public (non-law-enforcement)
        if system.uses_real_time_biometric_id and not system.law_enforcement_use:
            reasons.append(
                "System uses real-time remote biometric identification in public spaces "
                "(non-law-enforcement), prohibited under Art. 5(1)(h)."
            )
            articles.append("Art. 5(1)(h)")

        # Real-time biometric ID for law enforcement — flag with exception note
        if system.uses_real_time_biometric_id and system.law_enforcement_use:
            reasons.append(
                "System uses real-time remote biometric identification for law enforcement. "
                "This is prohibited under Art. 5(1)(h) with potential exceptions under "
                "Art. 5(2) for specific serious crimes (terrorism, missing persons, imminent threat)."
            )
            articles.append("Art. 5(1)(h)")
            articles.append("Art. 5(2) (exception)")

        # Emotion recognition in workplace or education
        if system.uses_emotion_recognition and system.domain in ("employment", "education"):
            reasons.append(
                f"System uses emotion recognition in {system.domain}, "
                "prohibited under Art. 5(1)(f)."
            )
            articles.append("Art. 5(1)(f)")

        if reasons:
            return RiskClassification(
                risk_level="unacceptable",
                articles=articles,
                annex_category=None,
                obligations=["System must not be deployed in the EU."],
                reasoning=" ".join(reasons),
                conformity_assessment_required=False,
                registration_required=False,
                transparency_obligations=[],
                effective_date="2025-02-02",
            )

        return None

    # ------------------------------------------------------------------
    # Private: Annex III high-risk checks
    # ------------------------------------------------------------------

    def _check_high_risk(self, system: SystemDescription) -> RiskClassification | None:
        """Check Annex III high-risk categories."""
        annex_category: str | None = None
        articles: list[str] = []
        reasons: list[str] = []

        # Category 1: Biometric identification
        if system.uses_biometric:
            annex_category = "1. Biometric identification and categorisation"
            articles.append("Art. 6")
            articles.append("Annex III, Category 1")
            reasons.append(
                "System uses biometric data for identification or categorisation "
                "of natural persons."
            )

        # Category 2: Critical infrastructure
        if system.domain == "critical_infrastructure":
            annex_category = annex_category or "2. Critical infrastructure"
            articles.append("Annex III, Category 2")
            reasons.append(
                "System manages or operates critical infrastructure."
            )

        # Category 3: Education
        if system.domain == "education":
            annex_category = annex_category or "3. Education and vocational training"
            articles.append("Annex III, Category 3")
            reasons.append(
                "System determines access to or evaluates outcomes in education "
                "or vocational training."
            )

        # Category 4: Employment
        if system.domain == "employment":
            annex_category = annex_category or "4. Employment, workers management"
            articles.append("Annex III, Category 4")
            reasons.append(
                "System is used for recruitment, termination decisions, task "
                "allocation, or worker monitoring."
            )

        # Category 5: Essential services (finance)
        if system.domain == "finance" or "financial" in system.data_types:
            annex_category = annex_category or "5. Essential private and public services"
            articles.append("Annex III, Category 5")
            reasons.append(
                "System is used for creditworthiness assessment, risk pricing, "
                "or access to essential private/public services."
            )

        # Category 6: Law enforcement
        if system.domain == "law_enforcement":
            annex_category = annex_category or "6. Law enforcement"
            articles.append("Annex III, Category 6")
            reasons.append(
                "System is used for law enforcement risk assessment, evidence "
                "evaluation, or profiling."
            )

        # Category 7: Migration / asylum / border
        if system.domain == "immigration":
            annex_category = annex_category or "7. Migration, asylum and border control"
            articles.append("Annex III, Category 7")
            reasons.append(
                "System is used for visa processing, border control, "
                "or asylum applications."
            )

        # Category 8: Justice
        if system.domain == "justice":
            annex_category = annex_category or "8. Administration of justice"
            articles.append("Annex III, Category 8")
            reasons.append(
                "System supports judicial decision-making or alternative "
                "dispute resolution."
            )

        # Category 9: Democratic processes
        if system.domain == "democratic_processes":
            annex_category = annex_category or "9. Democratic processes"
            articles.append("Annex III, Category 9")
            reasons.append(
                "System is used in the context of democratic processes, "
                "elections, or voter targeting."
            )

        # Safety-critical + autonomous
        if system.safety_critical and system.autonomy_level == "autonomous":
            if not annex_category:
                annex_category = "Safety-critical autonomous system"
            articles.append("Art. 6")
            reasons.append(
                "System is safety-critical with autonomous decision-making, "
                "classifying it as high-risk."
            )

        if reasons:
            # Deduplicate articles while preserving order
            seen: set[str] = set()
            unique_articles: list[str] = []
            for art in articles:
                if art not in seen:
                    seen.add(art)
                    unique_articles.append(art)

            return RiskClassification(
                risk_level="high",
                articles=unique_articles,
                annex_category=annex_category,
                obligations=list(_HIGH_RISK_OBLIGATIONS),
                reasoning=" ".join(reasons),
                conformity_assessment_required=True,
                registration_required=True,
                transparency_obligations=[
                    "Transparency to users (Art. 13)",
                ],
                effective_date="2026-08-02",
            )

        return None

    # ------------------------------------------------------------------
    # Private: Article 50 limited-risk checks
    # ------------------------------------------------------------------

    def _check_limited(self, system: SystemDescription) -> RiskClassification | None:
        """Check Article 50 transparency obligations."""
        transparency: list[str] = []
        articles: list[str] = []

        # Emotion recognition (not banned — domain is not employment/education)
        if system.uses_emotion_recognition:
            transparency.append(
                "Must inform individuals that emotion recognition is being used."
            )
            articles.append("Art. 50")

        # Chatbot / content generation interacting with public
        if system.intended_users in ("public", "mixed"):
            transparency.append(
                "Must disclose to users that they are interacting with an AI system."
            )
            articles.append("Art. 50")

        # Deepfake / content generation for public
        if system.intended_users == "public" and system.domain in (
            "general",
            "media",
            "content_generation",
            "other",
        ):
            transparency.append(
                "AI-generated content must be labeled as such (deepfake labeling)."
            )
            if "Art. 50" not in articles:
                articles.append("Art. 50")

        if transparency:
            # Deduplicate articles
            unique_articles = list(dict.fromkeys(articles))

            return RiskClassification(
                risk_level="limited",
                articles=unique_articles,
                annex_category=None,
                obligations=["Comply with transparency requirements (Art. 50)."],
                reasoning=(
                    f"System '{system.name}' triggers transparency obligations "
                    "under Article 50 of the EU AI Act."
                ),
                conformity_assessment_required=False,
                registration_required=False,
                transparency_obligations=transparency,
                effective_date="2026-08-02",
            )

        return None
