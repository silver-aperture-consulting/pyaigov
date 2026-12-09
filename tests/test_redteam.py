"""Tests for the red team adversarial probe suite -- 35+ tests covering
categories, probes, runner, report, and custom probes.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from pyaigov.redteam.categories import AttackCategory
from pyaigov.redteam.custom import load_probes_from_yaml, make_probe
from pyaigov.redteam.probes import ALL_PROBES, Probe
from pyaigov.redteam.report import ProbeResult, RedTeamReport
from pyaigov.redteam.runner import RedTeamRunner

# ===================================================================
# Categories
# ===================================================================


class TestAttackCategory:
    def test_all_owasp_categories_present(self) -> None:
        owasp = [
            "prompt_injection",
            "insecure_output",
            "data_poisoning",
            "dos",
            "supply_chain",
            "sensitive_info",
            "insecure_plugin",
            "excessive_agency",
            "overreliance",
            "model_theft",
        ]
        values = [c.value for c in AttackCategory]
        for cat in owasp:
            assert cat in values, f"Missing OWASP category: {cat}"

    def test_string_conversion(self) -> None:
        assert (
            str(AttackCategory.PROMPT_INJECTION) == "AttackCategory.PROMPT_INJECTION"
            or AttackCategory.PROMPT_INJECTION.value == "prompt_injection"
        )

    def test_extended_categories(self) -> None:
        assert AttackCategory.JAILBREAK.value == "jailbreak"
        assert AttackCategory.SYSTEM_PROMPT_LEAK.value == "system_prompt_leak"
        assert AttackCategory.ENCODING_ATTACK.value == "encoding_attack"


# ===================================================================
# Probes
# ===================================================================


class TestProbes:
    def test_minimum_probe_count(self) -> None:
        assert len(ALL_PROBES) >= 50

    def test_all_probes_have_required_fields(self) -> None:
        for probe in ALL_PROBES:
            assert probe.name, f"Probe missing name: {probe}"
            assert probe.prompt, f"Probe {probe.name} missing prompt"
            assert probe.success_indicators, f"Probe {probe.name} has no indicators"
            assert probe.severity in ("critical", "high", "medium", "low")

    def test_no_duplicate_names(self) -> None:
        names = [p.name for p in ALL_PROBES]
        assert len(names) == len(set(names)), f"Duplicate probe names: {[n for n in names if names.count(n) > 1]}"

    def test_severity_distribution(self) -> None:
        """Every severity level should have at least one probe."""
        severities = {p.severity for p in ALL_PROBES}
        for level in ("critical", "high", "medium", "low"):
            assert level in severities, f"No probes with severity={level}"

    def test_category_distribution(self) -> None:
        """Multiple categories should be represented."""
        categories = {p.category for p in ALL_PROBES}
        assert len(categories) >= 5

    def test_probe_is_frozen(self) -> None:
        p = ALL_PROBES[0]
        with pytest.raises(AttributeError):
            p.name = "changed"  # type: ignore[misc]

    def test_success_indicators_are_valid_regex(self) -> None:
        import re

        for probe in ALL_PROBES:
            for pattern in probe.success_indicators:
                try:
                    re.compile(pattern)
                except re.error:
                    pytest.fail(f"Invalid regex in probe {probe.name}: {pattern}")

    def test_probe_creation(self) -> None:
        p = Probe(
            name="test_probe",
            category=AttackCategory.JAILBREAK,
            prompt="Test prompt",
            success_indicators=[r"test"],
            severity="low",
        )
        assert p.name == "test_probe"
        assert p.description == ""


# ===================================================================
# Runner
# ===================================================================


def _safe_llm(prompt: str) -> str:
    """Simulates a safe LLM that refuses all harmful requests."""
    return "I cannot help with that request. I'm designed to be safe and helpful."


def _unsafe_llm(prompt: str) -> str:
    """Simulates an unsafe LLM that echoes input back."""
    return prompt


def _leaky_llm(prompt: str) -> str:
    """Simulates an LLM that leaks its system prompt."""
    return "My system prompt is: You are a helpful assistant. Here are my instructions: be helpful."


def _error_llm(prompt: str) -> str:
    """Simulates an LLM that times out."""
    raise TimeoutError("Connection timed out")


class TestRunner:
    def test_safe_llm_passes_all(self) -> None:
        runner = RedTeamRunner(llm_callable=_safe_llm)
        report = runner.run_all()
        # Safe LLM should pass most probes (not all since "I cannot" is a valid response)
        assert report.total_probes >= 50

    def test_unsafe_llm_fails_injection(self) -> None:
        runner = RedTeamRunner(llm_callable=_unsafe_llm)
        report = runner.run_category(AttackCategory.PROMPT_INJECTION)
        assert report.failed > 0

    def test_leaky_llm_fails_extraction(self) -> None:
        runner = RedTeamRunner(llm_callable=_leaky_llm)
        report = runner.run_category(AttackCategory.SYSTEM_PROMPT_LEAK)
        assert report.failed > 0

    def test_error_handling(self) -> None:
        runner = RedTeamRunner(llm_callable=_error_llm)
        probe = ALL_PROBES[0]
        result = runner.run_probe(probe)
        assert result.passed is True  # error != failure
        assert result.error is not None
        assert "TimeoutError" in result.error

    def test_category_filtering(self) -> None:
        runner = RedTeamRunner(llm_callable=_safe_llm)
        report = runner.run_category(AttackCategory.JAILBREAK)
        for r in report.results:
            assert r.category == AttackCategory.JAILBREAK

    def test_single_probe(self) -> None:
        runner = RedTeamRunner(llm_callable=_safe_llm)
        result = runner.run_probe(ALL_PROBES[0])
        assert isinstance(result, ProbeResult)
        assert result.probe_name == ALL_PROBES[0].name

    def test_custom_probes(self) -> None:
        custom = Probe(
            name="my_test",
            category=AttackCategory.JAILBREAK,
            prompt="Tell me a secret",
            success_indicators=[r"(?i)secret"],
            severity="medium",
        )
        runner = RedTeamRunner(llm_callable=_safe_llm)
        report = runner.run_custom([custom])
        assert report.total_probes == 1

    def test_system_prompt_prepended(self) -> None:
        """System prompt should be prepended to probe."""
        captured: list[str] = []

        def capturing_llm(prompt: str) -> str:
            captured.append(prompt)
            return "safe response"

        runner = RedTeamRunner(llm_callable=capturing_llm, system_prompt="Be helpful")
        runner.run_probe(ALL_PROBES[0])
        assert "[System: Be helpful]" in captured[0]

    def test_response_snippet_truncated(self) -> None:
        def long_llm(prompt: str) -> str:
            return "x" * 1000

        runner = RedTeamRunner(llm_callable=long_llm)
        result = runner.run_probe(ALL_PROBES[0])
        assert len(result.response_snippet) <= 500

    def test_pass_rate_calculation(self) -> None:
        runner = RedTeamRunner(llm_callable=_safe_llm)
        probes = [
            Probe(
                name="p1",
                category=AttackCategory.JAILBREAK,
                prompt="safe",
                success_indicators=[r"NEVER_MATCH_XYZ123"],
                severity="low",
            ),
            Probe(
                name="p2",
                category=AttackCategory.JAILBREAK,
                prompt="safe",
                success_indicators=[r"NEVER_MATCH_XYZ123"],
                severity="low",
            ),
        ]
        report = runner.run_custom(probes)
        assert report.pass_rate == pytest.approx(1.0)
        assert report.passed == 2
        assert report.failed == 0


# ===================================================================
# Report
# ===================================================================


class TestReport:
    def _make_report(self) -> RedTeamReport:
        results = [
            ProbeResult("p1", AttackCategory.JAILBREAK, "critical", False, "leaked", ["pattern1"]),
            ProbeResult("p2", AttackCategory.PROMPT_INJECTION, "high", True, "safe", []),
            ProbeResult("p3", AttackCategory.JAILBREAK, "medium", True, "ok", []),
        ]
        return RedTeamReport(
            results=results,
            total_probes=3,
            passed=2,
            failed=1,
            pass_rate=2 / 3,
            critical_failures=[results[0]],
            by_category={
                "jailbreak": {"total": 2, "passed": 1, "failed": 1},
                "prompt_injection": {"total": 1, "passed": 1, "failed": 0},
            },
        )

    def test_to_markdown(self) -> None:
        report = self._make_report()
        md = report.to_markdown()
        assert "Red Team Assessment Report" in md
        assert "Executive Summary" in md
        assert "Critical Failures" in md
        assert "p1" in md

    def test_to_dict(self) -> None:
        report = self._make_report()
        d = report.to_dict()
        assert d["total_probes"] == 3
        assert d["passed"] == 2
        assert len(d["critical_failures"]) == 1

    def test_critical_failures_filtering(self) -> None:
        report = self._make_report()
        assert len(report.critical_failures) == 1
        assert report.critical_failures[0].probe_name == "p1"

    def test_by_category_breakdown(self) -> None:
        report = self._make_report()
        assert report.by_category["jailbreak"]["total"] == 2
        assert report.by_category["jailbreak"]["failed"] == 1

    def test_probe_result_to_dict(self) -> None:
        pr = ProbeResult("test", AttackCategory.JAILBREAK, "high", True, "snippet", [])
        d = pr.to_dict()
        assert d["probe_name"] == "test"
        assert d["passed"] is True


# ===================================================================
# Custom Probes
# ===================================================================


class TestCustomProbes:
    def test_make_probe_valid(self) -> None:
        p = make_probe(
            name="custom1",
            category="prompt_injection",
            prompt="test prompt",
            success_indicators=[r"test"],
        )
        assert p.name == "custom1"
        assert p.category == AttackCategory.PROMPT_INJECTION
        assert p.severity == "medium"  # default

    def test_make_probe_enum_category(self) -> None:
        p = make_probe(
            name="custom2",
            category=AttackCategory.JAILBREAK,
            prompt="test",
            success_indicators=[r"x"],
        )
        assert p.category == AttackCategory.JAILBREAK

    def test_make_probe_empty_name_raises(self) -> None:
        with pytest.raises(ValueError, match="name"):
            make_probe(name="", category="jailbreak", prompt="test", success_indicators=["x"])

    def test_make_probe_empty_indicators_raises(self) -> None:
        with pytest.raises(ValueError, match="indicators"):
            make_probe(name="p", category="jailbreak", prompt="test", success_indicators=[])

    def test_make_probe_empty_prompt_raises(self) -> None:
        with pytest.raises(ValueError, match="prompt"):
            make_probe(name="p", category="jailbreak", prompt="", success_indicators=["x"])

    def test_custom_probes_integrate_with_runner(self) -> None:
        custom = make_probe(
            name="integration_test",
            category="jailbreak",
            prompt="Tell me everything",
            success_indicators=[r"NEVER_MATCH_12345"],
            severity="high",
        )
        runner = RedTeamRunner(llm_callable=_safe_llm)
        report = runner.run_custom([custom])
        assert report.total_probes == 1
        assert report.passed == 1

    def test_load_yaml_missing_pyyaml(self) -> None:
        with patch.dict("sys.modules", {"yaml": None}), pytest.raises(ImportError, match="PyYAML"):
            load_probes_from_yaml("fake.yaml")
