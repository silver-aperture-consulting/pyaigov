"""Tests for EU AI Act structured risk classification engine.

Covers all four risk levels, borderline cases, multi-domain systems,
and transparency obligations.
"""

from __future__ import annotations

import pytest

from pyaigov.comply.eu_risk_classifier import (
    EURiskClassifier,
    SystemDescription,
)


def _make_system(**overrides: object) -> SystemDescription:
    """Create a minimal SystemDescription with sensible defaults."""
    defaults: dict[str, object] = {
        "name": "Test System",
        "purpose": "Testing",
        "domain": "general",
        "data_types": ["none"],
        "deployment": "eu_only",
        "autonomy_level": "advisory",
        "affects_fundamental_rights": False,
        "safety_critical": False,
        "uses_biometric": False,
        "uses_emotion_recognition": False,
        "uses_social_scoring": False,
        "uses_subliminal_techniques": False,
        "uses_real_time_biometric_id": False,
        "law_enforcement_use": False,
        "intended_users": "professionals",
        "num_affected_persons": "individual",
    }
    defaults.update(overrides)
    return SystemDescription(**defaults)  # type: ignore[arg-type]


@pytest.fixture()
def classifier() -> EURiskClassifier:
    return EURiskClassifier()


# ---------------------------------------------------------------------------
# Unacceptable risk (Article 5)
# ---------------------------------------------------------------------------


class TestUnacceptableRisk:
    """Test Article 5 prohibited practices."""

    def test_social_scoring_is_unacceptable(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Social Score Engine",
            uses_social_scoring=True,
        )
        result = classifier.classify(system)
        assert result.risk_level == "unacceptable"
        assert any("5(1)(c)" in a for a in result.articles)
        assert "social scoring" in result.reasoning.lower()

    def test_subliminal_manipulation_is_unacceptable(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Subliminal Ads",
            uses_subliminal_techniques=True,
        )
        result = classifier.classify(system)
        assert result.risk_level == "unacceptable"
        assert any("5(1)(a)" in a for a in result.articles)

    def test_real_time_biometric_non_law_enforcement_unacceptable(
        self, classifier: EURiskClassifier
    ) -> None:
        system = _make_system(
            name="Public Camera AI",
            uses_real_time_biometric_id=True,
            law_enforcement_use=False,
        )
        result = classifier.classify(system)
        assert result.risk_level == "unacceptable"
        assert any("5(1)(h)" in a for a in result.articles)

    def test_emotion_recognition_in_workplace_unacceptable(
        self, classifier: EURiskClassifier
    ) -> None:
        system = _make_system(
            name="Employee Mood Tracker",
            uses_emotion_recognition=True,
            domain="employment",
        )
        result = classifier.classify(system)
        assert result.risk_level == "unacceptable"
        assert any("5(1)(f)" in a for a in result.articles)
        assert "employment" in result.reasoning.lower()

    def test_emotion_recognition_in_education_unacceptable(
        self, classifier: EURiskClassifier
    ) -> None:
        system = _make_system(
            name="Student Attention Monitor",
            uses_emotion_recognition=True,
            domain="education",
        )
        result = classifier.classify(system)
        assert result.risk_level == "unacceptable"
        assert any("5(1)(f)" in a for a in result.articles)

    def test_real_time_biometric_law_enforcement_flagged_with_exception(
        self, classifier: EURiskClassifier
    ) -> None:
        system = _make_system(
            name="Police Facial Recognition",
            uses_real_time_biometric_id=True,
            law_enforcement_use=True,
        )
        result = classifier.classify(system)
        assert result.risk_level == "unacceptable"
        assert any("5(2)" in a for a in result.articles)
        assert "exception" in result.reasoning.lower()

    def test_subliminal_plus_fundamental_rights_adds_exploitation(
        self, classifier: EURiskClassifier
    ) -> None:
        system = _make_system(
            uses_subliminal_techniques=True,
            affects_fundamental_rights=True,
        )
        result = classifier.classify(system)
        assert result.risk_level == "unacceptable"
        assert any("5(1)(b)" in a for a in result.articles)

    def test_unacceptable_effective_date(self, classifier: EURiskClassifier) -> None:
        system = _make_system(uses_social_scoring=True)
        result = classifier.classify(system)
        assert result.effective_date == "2025-02-02"


# ---------------------------------------------------------------------------
# High risk (Annex III)
# ---------------------------------------------------------------------------


class TestHighRisk:
    """Test Annex III high-risk categories."""

    def test_biometric_identification_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Face ID System",
            uses_biometric=True,
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert result.annex_category is not None
        assert "1" in result.annex_category or "Biometric" in result.annex_category
        assert result.conformity_assessment_required is True

    def test_credit_scoring_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Credit Scorer",
            domain="finance",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert any("Category 5" in a for a in result.articles)

    def test_financial_data_triggers_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Risk Pricer",
            data_types=["financial"],
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"

    def test_hiring_ai_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Hiring Bot",
            domain="employment",
        )
        # employment + emotion recognition would be unacceptable,
        # but employment alone is high-risk
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert any("Category 4" in a for a in result.articles)

    def test_education_assessment_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Exam Grader",
            domain="education",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert any("Category 3" in a for a in result.articles)

    def test_law_enforcement_risk_assessment_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Recidivism Predictor",
            domain="law_enforcement",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert any("Category 6" in a for a in result.articles)

    def test_safety_critical_autonomous_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Self-Driving Controller",
            safety_critical=True,
            autonomy_level="autonomous",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert "safety-critical" in result.reasoning.lower()

    def test_critical_infrastructure_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Power Grid AI",
            domain="critical_infrastructure",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert any("Category 2" in a for a in result.articles)

    def test_immigration_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Visa Processor",
            domain="immigration",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert any("Category 7" in a for a in result.articles)

    def test_justice_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Sentencing Advisor",
            domain="justice",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert any("Category 8" in a for a in result.articles)

    def test_democratic_processes_is_high(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Voter Targeting AI",
            domain="democratic_processes",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"
        assert any("Category 9" in a for a in result.articles)

    def test_high_risk_obligations_complete(self, classifier: EURiskClassifier) -> None:
        system = _make_system(domain="finance")
        result = classifier.classify(system)
        assert len(result.obligations) == 10
        assert any("Art. 9" in o for o in result.obligations)
        assert any("Art. 72" in o for o in result.obligations)

    def test_high_risk_registration_required(self, classifier: EURiskClassifier) -> None:
        system = _make_system(domain="finance")
        result = classifier.classify(system)
        assert result.registration_required is True

    def test_high_risk_effective_date(self, classifier: EURiskClassifier) -> None:
        system = _make_system(domain="finance")
        result = classifier.classify(system)
        assert result.effective_date == "2026-08-02"


# ---------------------------------------------------------------------------
# Limited risk (Article 50)
# ---------------------------------------------------------------------------


class TestLimitedRisk:
    """Test Article 50 transparency obligations."""

    def test_public_chatbot_is_limited(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Customer Service Bot",
            intended_users="public",
        )
        result = classifier.classify(system)
        assert result.risk_level == "limited"
        assert any("Art. 50" in a for a in result.articles)
        assert any("disclose" in t.lower() for t in result.transparency_obligations)

    def test_content_generation_for_public_is_limited(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Content Generator",
            intended_users="public",
            domain="general",
        )
        result = classifier.classify(system)
        assert result.risk_level == "limited"
        assert any("labeled" in t.lower() or "label" in t.lower() for t in result.transparency_obligations)

    def test_emotion_recognition_in_retail_is_limited(self, classifier: EURiskClassifier) -> None:
        """Emotion recognition outside workplace/education is limited, not banned."""
        system = _make_system(
            name="Shopper Mood Detector",
            uses_emotion_recognition=True,
            domain="retail",
        )
        result = classifier.classify(system)
        assert result.risk_level == "limited"
        assert any("emotion" in t.lower() for t in result.transparency_obligations)

    def test_limited_no_conformity_assessment(self, classifier: EURiskClassifier) -> None:
        system = _make_system(intended_users="public")
        result = classifier.classify(system)
        assert result.conformity_assessment_required is False
        assert result.registration_required is False


# ---------------------------------------------------------------------------
# Minimal risk
# ---------------------------------------------------------------------------


class TestMinimalRisk:
    """Test default minimal classification."""

    def test_spam_filter_is_minimal(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Spam Filter",
            purpose="Filter spam emails",
            domain="other",
            intended_users="professionals",
        )
        result = classifier.classify(system)
        assert result.risk_level == "minimal"
        assert len(result.obligations) == 0

    def test_inventory_optimization_is_minimal(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Inventory Optimizer",
            purpose="Optimize warehouse inventory levels",
            domain="other",
            intended_users="professionals",
        )
        result = classifier.classify(system)
        assert result.risk_level == "minimal"

    def test_video_game_ai_is_minimal(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            name="Game NPC AI",
            purpose="Control non-player characters",
            domain="other",
            intended_users="professionals",
        )
        result = classifier.classify(system)
        assert result.risk_level == "minimal"

    def test_all_flags_false_is_minimal(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            intended_users="professionals",
            domain="other",
        )
        result = classifier.classify(system)
        assert result.risk_level == "minimal"
        assert result.conformity_assessment_required is False
        assert result.registration_required is False


# ---------------------------------------------------------------------------
# Edge cases and serialization
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases and serialization."""

    def test_multi_domain_highest_risk_wins(self, classifier: EURiskClassifier) -> None:
        """A system that hits both unacceptable and high should be unacceptable."""
        system = _make_system(
            uses_social_scoring=True,
            domain="finance",
        )
        result = classifier.classify(system)
        assert result.risk_level == "unacceptable"

    def test_non_eu_deployment_still_classified(self, classifier: EURiskClassifier) -> None:
        system = _make_system(
            domain="finance",
            deployment="non_eu",
        )
        result = classifier.classify(system)
        assert result.risk_level == "high"

    def test_to_dict_roundtrip(self, classifier: EURiskClassifier) -> None:
        system = _make_system(domain="finance")
        result = classifier.classify(system)
        d = result.to_dict()
        assert d["risk_level"] == "high"
        assert isinstance(d["articles"], list)
        assert isinstance(d["obligations"], list)
        assert d["conformity_assessment_required"] is True

    def test_to_markdown_contains_key_sections(self, classifier: EURiskClassifier) -> None:
        system = _make_system(domain="finance")
        result = classifier.classify(system)
        md = result.to_markdown()
        assert "Risk Level" in md
        assert "HIGH" in md
        assert "Obligations" in md

    def test_safety_critical_advisory_not_high(self, classifier: EURiskClassifier) -> None:
        """Safety-critical but advisory (not autonomous) should NOT be high from that rule alone."""
        system = _make_system(
            safety_critical=True,
            autonomy_level="advisory",
            domain="other",
            intended_users="professionals",
        )
        result = classifier.classify(system)
        assert result.risk_level == "minimal"
