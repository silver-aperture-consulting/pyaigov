"""Tests for ISO/IEC 42001:2023 compliance assessor."""
from __future__ import annotations

import pytest

from pyaigov.comply import (
    Iso42001,
    Iso42001Control,
    Iso42001Result,
)


# ---------------------------------------------------------------------------
# list_controls
# ---------------------------------------------------------------------------


def test_iso_list_controls() -> None:
    controls = Iso42001().list_controls()
    assert len(controls) > 0
    assert any("leadership" in c.name.lower() for c in controls)


def test_iso_list_controls_returns_dataclass() -> None:
    controls = Iso42001().list_controls()
    first = controls[0]
    assert isinstance(first, Iso42001Control)
    assert isinstance(first.id, str)
    assert isinstance(first.name, str)
    assert isinstance(first.description, str)


def test_iso_list_controls_covers_main_clauses() -> None:
    ids = {c.id for c in Iso42001().list_controls()}
    # Clauses 4–10 and Annex A (A.2–A.10) should all be present
    for clause in ("4", "5", "6", "7", "8", "9", "10"):
        assert any(cid.startswith(clause) for cid in ids), f"Missing clause {clause}"


def test_iso_list_controls_covers_annex_a() -> None:
    ids = {c.id for c in Iso42001().list_controls()}
    for annex in ("A.2", "A.3", "A.4", "A.5", "A.6", "A.7", "A.8", "A.9", "A.10"):
        assert any(cid.startswith(annex) for cid in ids), f"Missing annex {annex}"


def test_iso_list_controls_to_dict() -> None:
    ctrl = Iso42001().list_controls()[0]
    d = ctrl.to_dict()
    assert "id" in d
    assert "name" in d
    assert "description" in d


# ---------------------------------------------------------------------------
# assess
# ---------------------------------------------------------------------------


def test_iso_assess() -> None:
    iso = Iso42001()
    result = iso.assess({"5.1": "Leadership commitment documented"})
    assert result.coverage > 0
    assert result.coverage < 1.0


def test_iso_assess_returns_dataclass() -> None:
    result = Iso42001().assess({"5.1": "Leadership commitment documented"})
    assert isinstance(result, Iso42001Result)
    assert isinstance(result.coverage, float)
    assert isinstance(result.gaps, list)
    assert isinstance(result.clause_results, dict)


def test_iso_assess_no_controls() -> None:
    result = Iso42001().assess({})
    assert result.coverage == 0.0
    assert len(result.gaps) > 0
    assert result.clause_results == {}


def test_iso_assess_unknown_control_id_ignored() -> None:
    result = Iso42001().assess({"NONEXISTENT-99": "Some evidence"})
    assert result.coverage == 0.0


def test_iso_assess_coverage_range() -> None:
    result = Iso42001().assess({"5.1": "Leadership commitment"})
    assert 0.0 <= result.coverage <= 1.0


def test_iso_assess_clause_results_populated() -> None:
    result = Iso42001().assess({"5.1": "Leadership commitment documented"})
    assert "5.1" in result.clause_results


def test_iso_assess_gaps_decrease_with_more_controls() -> None:
    iso = Iso42001()
    result_few = iso.assess({"5.1": "Leadership"})
    result_more = iso.assess({"5.1": "Leadership", "6.1": "Risk planning", "7.1": "Resources"})
    assert len(result_more.gaps) < len(result_few.gaps)
    assert result_more.coverage > result_few.coverage


def test_iso_assess_to_dict() -> None:
    result = Iso42001().assess({"5.1": "Leadership commitment documented"})
    d = result.to_dict()
    assert "coverage" in d
    assert "gaps" in d
    assert "clause_results" in d


def test_iso_assess_to_markdown() -> None:
    result = Iso42001().assess({"5.1": "Leadership commitment documented"})
    md = result.to_markdown()
    assert "ISO" in md or "42001" in md
    assert "5.1" in md


def test_iso_assess_full_coverage() -> None:
    iso = Iso42001()
    all_ids = {c.id for c in iso.list_controls()}
    controls = {cid: f"Evidence for {cid}" for cid in all_ids}
    result = iso.assess(controls)
    assert result.coverage == pytest.approx(1.0)
    assert len(result.gaps) == 0
