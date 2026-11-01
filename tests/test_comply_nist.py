"""Tests for NIST AI RMF compliance assessment — Task 7."""
from __future__ import annotations

import pytest

from pyaigov.comply.nist_ai_rmf import (
    ControlAssessment,
    NIST_CONTROLS,
    NistAiRmf,
    NistAssessmentResult,
    NistControl,
    NistFunction,
)


# ---------------------------------------------------------------------------
# NistFunction enum
# ---------------------------------------------------------------------------


def test_nist_function_members():
    assert set(NistFunction) == {
        NistFunction.GOVERN,
        NistFunction.MAP,
        NistFunction.MEASURE,
        NistFunction.MANAGE,
    }


def test_nist_function_is_str_enum():
    assert NistFunction.GOVERN == "GOVERN"
    assert NistFunction.MAP == "MAP"


# ---------------------------------------------------------------------------
# NIST_CONTROLS catalogue
# ---------------------------------------------------------------------------


def test_nist_controls_contains_known_ids():
    assert "GOVERN-1.1" in NIST_CONTROLS
    assert "MAP-1.1" in NIST_CONTROLS
    assert "MEASURE-2.1" in NIST_CONTROLS
    assert "MANAGE-1.1" in NIST_CONTROLS


def test_nist_controls_are_nist_control_instances():
    for cid, ctrl in NIST_CONTROLS.items():
        assert isinstance(ctrl, NistControl), f"{cid} is not a NistControl"


def test_nist_controls_id_matches_key():
    for cid, ctrl in NIST_CONTROLS.items():
        assert ctrl.id == cid, f"Key {cid!r} does not match ctrl.id {ctrl.id!r}"


def test_nist_controls_all_functions_present():
    functions_found = {ctrl.function for ctrl in NIST_CONTROLS.values()}
    assert functions_found == set(NistFunction)


def test_nist_controls_non_empty_names_and_descriptions():
    for cid, ctrl in NIST_CONTROLS.items():
        assert ctrl.name, f"{cid} has empty name"
        assert ctrl.description, f"{cid} has empty description"


# ---------------------------------------------------------------------------
# NistControl dataclass
# ---------------------------------------------------------------------------


def test_nist_control_is_frozen():
    ctrl = NIST_CONTROLS["GOVERN-1.1"]
    with pytest.raises((AttributeError, TypeError)):
        ctrl.name = "modified"  # type: ignore[misc]


def test_nist_control_to_dict():
    ctrl = NistControl(
        id="GOVERN-1.1",
        function=NistFunction.GOVERN,
        name="Test Name",
        description="Test Desc",
    )
    d = ctrl.to_dict()
    assert d["id"] == "GOVERN-1.1"
    assert d["function"] == "GOVERN"
    assert d["name"] == "Test Name"
    assert d["description"] == "Test Desc"


# ---------------------------------------------------------------------------
# ControlAssessment dataclass
# ---------------------------------------------------------------------------


def test_control_assessment_is_frozen():
    ca = ControlAssessment(control_id="GOVERN-1.1", status="met", evidence="Done")
    with pytest.raises((AttributeError, TypeError)):
        ca.status = "not_met"  # type: ignore[misc]


def test_control_assessment_valid_statuses():
    for status in ("met", "not_met", "partial", "not_applicable"):
        ca = ControlAssessment(control_id="GOVERN-1.1", status=status, evidence="ev")
        assert ca.status == status


# ---------------------------------------------------------------------------
# NistAssessmentResult dataclass
# ---------------------------------------------------------------------------


def test_nist_assessment_result_has_to_dict():
    result = NistAssessmentResult(
        system_name="Sys",
        risk_level="high",
        coverage=0.5,
        controls_assessed=2,
        controls_total=4,
        gaps=[],
        assessments=[],
    )
    d = result.to_dict()
    assert d["system_name"] == "Sys"
    assert d["coverage"] == 0.5


def test_nist_assessment_result_has_to_markdown():
    result = NistAssessmentResult(
        system_name="Sys",
        risk_level="high",
        coverage=0.5,
        controls_assessed=2,
        controls_total=4,
        gaps=[],
        assessments=[],
    )
    md = result.to_markdown()
    assert isinstance(md, str)
    assert len(md) > 0


# ---------------------------------------------------------------------------
# NistAiRmf.list_controls
# ---------------------------------------------------------------------------


def test_list_controls_all():
    rmf = NistAiRmf()
    all_controls = rmf.list_controls()
    assert len(all_controls) == len(NIST_CONTROLS)
    assert all(isinstance(c, NistControl) for c in all_controls)


def test_list_controls_by_function():
    rmf = NistAiRmf()
    govern = rmf.list_controls(function=NistFunction.GOVERN)
    assert all(c.function == NistFunction.GOVERN for c in govern)
    assert len(govern) > 0


def test_list_controls_by_function_all_functions():
    rmf = NistAiRmf()
    for fn in NistFunction:
        controls = rmf.list_controls(function=fn)
        assert len(controls) > 0, f"No controls for function {fn}"


def test_list_controls_none_returns_all():
    rmf = NistAiRmf()
    assert len(rmf.list_controls(function=None)) == len(NIST_CONTROLS)


# ---------------------------------------------------------------------------
# NistAiRmf.assess — core tests from the brief
# ---------------------------------------------------------------------------


def test_assess_coverage():
    rmf = NistAiRmf()
    result = rmf.assess(
        system_name="Risk Scorer",
        risk_level="high",
        controls={
            "GOVERN-1.1": "AI governance board established",
            "MAP-1.1": "Intended purpose documented",
            "MEASURE-2.1": "Fairness metrics computed quarterly",
            "MANAGE-1.1": "Incident response plan documented",
        },
    )
    assert 0 < result.coverage < 1.0
    assert result.controls_assessed == 4
    assert result.controls_total > 4
    assert len(result.gaps) > 0
    assert result.system_name == "Risk Scorer"


def test_full_coverage():
    rmf = NistAiRmf()
    all_controls = rmf.list_controls()
    evidence = {c.id: "Implemented" for c in all_controls}
    result = rmf.assess("System", "high", evidence)
    assert result.coverage == 1.0
    assert result.gaps == []


def test_assess_to_markdown():
    rmf = NistAiRmf()
    result = rmf.assess("Test", "low", {"GOVERN-1.1": "Done"})
    md = result.to_markdown()
    assert "GOVERN-1.1" in md
    assert "gap" in md.lower() or "Gap" in md


# ---------------------------------------------------------------------------
# NistAiRmf.assess — additional edge cases
# ---------------------------------------------------------------------------


def test_assess_zero_controls():
    rmf = NistAiRmf()
    result = rmf.assess("Empty", "low", {})
    assert result.coverage == 0.0
    assert result.controls_assessed == 0
    assert result.controls_total == len(NIST_CONTROLS)
    assert len(result.gaps) == len(NIST_CONTROLS)


def test_assess_unknown_control_id_ignored():
    """Unknown control IDs should not raise and should not count toward assessed."""
    rmf = NistAiRmf()
    result = rmf.assess("Sys", "medium", {"NONEXISTENT-99.9": "evidence"})
    assert result.controls_assessed == 0


def test_assess_risk_level_preserved():
    rmf = NistAiRmf()
    result = rmf.assess("Sys", "critical", {"GOVERN-1.1": "evidence"})
    assert result.risk_level == "critical"


def test_assess_assessments_list_populated():
    rmf = NistAiRmf()
    result = rmf.assess(
        "Sys",
        "low",
        {"GOVERN-1.1": "Done", "MAP-1.1": "Done"},
    )
    ids = [a.control_id for a in result.assessments]
    assert "GOVERN-1.1" in ids
    assert "MAP-1.1" in ids


def test_assess_coverage_is_fraction():
    rmf = NistAiRmf()
    result = rmf.assess("Sys", "low", {"GOVERN-1.1": "Done"})
    assert 0.0 < result.coverage <= 1.0


def test_gaps_are_nist_controls():
    rmf = NistAiRmf()
    result = rmf.assess("Sys", "low", {"GOVERN-1.1": "Done"})
    for gap in result.gaps:
        assert isinstance(gap, NistControl)


def test_to_dict_contains_assessments():
    rmf = NistAiRmf()
    result = rmf.assess("Sys", "low", {"GOVERN-1.1": "Done"})
    d = result.to_dict()
    assert "assessments" in d
    assert isinstance(d["assessments"], list)


def test_to_dict_gaps_serialisable():
    rmf = NistAiRmf()
    result = rmf.assess("Sys", "low", {"GOVERN-1.1": "Done"})
    d = result.to_dict()
    for gap in d["gaps"]:
        assert isinstance(gap, dict)
        assert "id" in gap


# ---------------------------------------------------------------------------
# Import from comply package
# ---------------------------------------------------------------------------


def test_comply_package_imports():
    from pyaigov.comply import NistAiRmf as _NistAiRmf
    from pyaigov.comply import NistAssessmentResult as _NAR
    from pyaigov.comply import NistControl as _NC
    from pyaigov.comply import NistFunction as _NF

    assert _NistAiRmf is NistAiRmf
    assert _NAR is NistAssessmentResult
    assert _NC is NistControl
    assert _NF is NistFunction
