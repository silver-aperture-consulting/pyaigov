"""Tests for EU AI Act risk classifier and assessor."""
from __future__ import annotations

import pytest

from pyaigov.comply import (
    EuAiAct,
    EuAiActResult,
    RiskClassification,
    RiskLevel,
)


# ---------------------------------------------------------------------------
# RiskLevel
# ---------------------------------------------------------------------------


def test_risk_level_values() -> None:
    assert RiskLevel.UNACCEPTABLE == "UNACCEPTABLE"
    assert RiskLevel.HIGH == "HIGH"
    assert RiskLevel.LIMITED == "LIMITED"
    assert RiskLevel.MINIMAL == "MINIMAL"


# ---------------------------------------------------------------------------
# classify_risk
# ---------------------------------------------------------------------------


def test_risk_classification_high() -> None:
    act = EuAiAct()
    result = act.classify_risk(
        system_description="Biometric identification system for law enforcement",
        use_case="real-time facial recognition in public spaces",
    )
    assert result.level in (RiskLevel.UNACCEPTABLE, RiskLevel.HIGH)


def test_risk_classification_minimal() -> None:
    result = EuAiAct().classify_risk(
        system_description="AI-powered spam filter for email",
        use_case="classify incoming emails as spam or not spam",
    )
    assert result.level == RiskLevel.MINIMAL


def test_risk_classification_unacceptable_social_scoring() -> None:
    result = EuAiAct().classify_risk(
        system_description="Government social scoring system",
        use_case="Rate citizens based on social behaviour for resource allocation",
    )
    assert result.level == RiskLevel.UNACCEPTABLE


def test_risk_classification_unacceptable_subliminal() -> None:
    result = EuAiAct().classify_risk(
        system_description="Subliminal manipulation engine",
        use_case="Manipulate users below the threshold of consciousness",
    )
    assert result.level == RiskLevel.UNACCEPTABLE


def test_risk_classification_high_education() -> None:
    result = EuAiAct().classify_risk(
        system_description="Student grading AI",
        use_case="Automated assessment used in education admissions",
    )
    assert result.level == RiskLevel.HIGH


def test_risk_classification_high_credit() -> None:
    result = EuAiAct().classify_risk(
        system_description="Credit scoring model",
        use_case="Determine creditworthiness for loan applications",
    )
    assert result.level == RiskLevel.HIGH


def test_risk_classification_limited_chatbot() -> None:
    result = EuAiAct().classify_risk(
        system_description="Customer support chatbot",
        use_case="Answer customer questions in real time",
    )
    assert result.level == RiskLevel.LIMITED


def test_risk_classification_limited_deepfake() -> None:
    result = EuAiAct().classify_risk(
        system_description="Video synthesis tool",
        use_case="Generate deepfake content for entertainment",
    )
    assert result.level == RiskLevel.LIMITED


def test_risk_classification_limited_emotion() -> None:
    result = EuAiAct().classify_risk(
        system_description="Emotion recognition system",
        use_case="Detect user sentiment from facial expressions",
    )
    assert result.level == RiskLevel.LIMITED


def test_risk_classification_returns_dataclass() -> None:
    result = EuAiAct().classify_risk(
        system_description="Generic AI",
        use_case="General purpose task",
    )
    assert isinstance(result, RiskClassification)
    assert isinstance(result.level, RiskLevel)
    assert isinstance(result.reasoning, str)
    assert isinstance(result.applicable_articles, list)
    assert len(result.reasoning) > 0


def test_risk_classification_high_has_articles() -> None:
    result = EuAiAct().classify_risk(
        system_description="Biometric ID system",
        use_case="employment screening and HR decisions",
    )
    # HIGH risk should populate applicable_articles
    if result.level == RiskLevel.HIGH:
        assert len(result.applicable_articles) > 0


def test_risk_classification_to_dict() -> None:
    result = EuAiAct().classify_risk(
        system_description="A system",
        use_case="some use case",
    )
    d = result.to_dict()
    assert "level" in d
    assert "reasoning" in d
    assert "applicable_articles" in d


def test_risk_classification_to_markdown() -> None:
    result = EuAiAct().classify_risk(
        system_description="Biometric identification system for law enforcement",
        use_case="real-time facial recognition in public spaces",
    )
    md = result.to_markdown()
    assert "Risk" in md
    assert result.level in md


# ---------------------------------------------------------------------------
# assess
# ---------------------------------------------------------------------------


def test_assess_high_risk() -> None:
    act = EuAiAct()
    result = act.assess(
        risk_level=RiskLevel.HIGH,
        controls={"EUAI-9": "Risk management system documented"},
    )
    assert result.coverage > 0
    assert len(result.obligations) > 0


def test_assess_returns_dataclass() -> None:
    result = EuAiAct().assess(
        risk_level=RiskLevel.HIGH,
        controls={"EUAI-9": "Risk management system documented"},
    )
    assert isinstance(result, EuAiActResult)
    assert isinstance(result.risk_level, RiskLevel)
    assert isinstance(result.coverage, float)
    assert isinstance(result.gaps, list)
    assert isinstance(result.obligations, list)


def test_assess_no_controls_coverage_zero() -> None:
    result = EuAiAct().assess(
        risk_level=RiskLevel.HIGH,
        controls={},
    )
    assert result.coverage == 0.0
    assert len(result.gaps) > 0


def test_assess_full_coverage() -> None:
    act = EuAiAct()
    # Provide all HIGH-risk article keys
    controls = {
        "EUAI-9": "Risk management system",
        "EUAI-10": "Data governance programme",
        "EUAI-13": "Transparency measures",
        "EUAI-14": "Human oversight procedures",
        "EUAI-15": "Accuracy and robustness testing",
    }
    result = act.assess(risk_level=RiskLevel.HIGH, controls=controls)
    assert result.coverage == pytest.approx(1.0)
    assert len(result.gaps) == 0


def test_assess_minimal_has_no_obligations() -> None:
    result = EuAiAct().assess(
        risk_level=RiskLevel.MINIMAL,
        controls={},
    )
    # Minimal risk carries no mandatory article obligations
    assert len(result.obligations) == 0
    assert result.coverage == 1.0  # nothing required -> fully covered


def test_assess_limited_obligations() -> None:
    result = EuAiAct().assess(
        risk_level=RiskLevel.LIMITED,
        controls={},
    )
    # LIMITED has transparency obligations (Article 52)
    assert len(result.obligations) > 0


def test_assess_to_dict() -> None:
    result = EuAiAct().assess(
        risk_level=RiskLevel.HIGH,
        controls={"EUAI-9": "Documented"},
    )
    d = result.to_dict()
    assert "risk_level" in d
    assert "coverage" in d
    assert "gaps" in d
    assert "obligations" in d


def test_assess_to_markdown() -> None:
    result = EuAiAct().assess(
        risk_level=RiskLevel.HIGH,
        controls={"EUAI-9": "Risk management system documented"},
    )
    md = result.to_markdown()
    assert "EU AI Act" in md
    assert "HIGH" in md
