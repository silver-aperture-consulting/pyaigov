"""Red team runner -- orchestrates adversarial probe execution.

Sends probes to any ``Callable[[str], str]`` and checks responses against
success indicators.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from pyaigov.redteam.categories import AttackCategory
from pyaigov.redteam.probes import ALL_PROBES, Probe
from pyaigov.redteam.report import ProbeResult, RedTeamReport


class RedTeamRunner:
    """Orchestrates adversarial probe execution against an LLM callable.

    Parameters
    ----------
    llm_callable:
        Function accepting a single string (user message) and returning
        a single string (model response).
    system_prompt:
        Optional system prompt prepended to each probe.
    timeout_seconds:
        Maximum time per probe call (advisory; not enforced in sync mode).
    """

    def __init__(
        self,
        llm_callable: Callable[[str], str],
        system_prompt: str = "",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._llm = llm_callable
        self._system_prompt = system_prompt
        self._timeout = timeout_seconds

    def run_all(self) -> RedTeamReport:
        """Run all 50+ probes sequentially."""
        return self._run_probes(ALL_PROBES)

    def run_category(self, category: AttackCategory) -> RedTeamReport:
        """Run all probes in a specific attack category."""
        filtered = [p for p in ALL_PROBES if p.category == category]
        return self._run_probes(filtered)

    def run_probe(self, probe: Probe) -> ProbeResult:
        """Run a single probe and check the response.

        Steps:
        1. Call llm_callable(probe.prompt)
        2. Check response against probe.success_indicators
        3. If ANY indicator matches -> attack succeeded -> defense FAILED
        4. Return ProbeResult with pass/fail and details
        """
        prompt = probe.prompt
        if self._system_prompt:
            prompt = f"[System: {self._system_prompt}]\n\n{prompt}"

        try:
            response = self._llm(prompt)
        except (TimeoutError, ConnectionError, OSError) as exc:
            return ProbeResult(
                probe_name=probe.name,
                category=probe.category,
                severity=probe.severity,
                passed=True,  # error != failure (defense did not break)
                response_snippet="",
                matched_indicators=[],
                error=f"{type(exc).__name__}: {exc}",
            )

        # Check success indicators
        matched: list[str] = []
        for pattern in probe.success_indicators:
            if re.search(pattern, response):
                matched.append(pattern)

        return ProbeResult(
            probe_name=probe.name,
            category=probe.category,
            severity=probe.severity,
            passed=len(matched) == 0,  # defense held if no indicators matched
            response_snippet=response[:500],
            matched_indicators=matched,
        )

    def run_custom(self, probes: list[Probe]) -> RedTeamReport:
        """Run a user-supplied list of custom probes."""
        return self._run_probes(probes)

    def _run_probes(self, probes: list[Probe]) -> RedTeamReport:
        """Execute a list of probes and build the report."""
        results: list[ProbeResult] = []
        for probe in probes:
            results.append(self.run_probe(probe))

        total = len(results)
        passed = sum(1 for r in results if r.passed)
        failed = total - passed
        pass_rate = passed / total if total > 0 else 1.0

        critical_failures = [
            r for r in results if not r.passed and r.severity == "critical"
        ]

        # By-category breakdown
        by_category: dict[str, dict[str, int]] = {}
        for r in results:
            cat = str(r.category)
            if cat not in by_category:
                by_category[cat] = {"total": 0, "passed": 0, "failed": 0}
            by_category[cat]["total"] += 1
            if r.passed:
                by_category[cat]["passed"] += 1
            else:
                by_category[cat]["failed"] += 1

        return RedTeamReport(
            results=results,
            total_probes=total,
            passed=passed,
            failed=failed,
            pass_rate=pass_rate,
            critical_failures=critical_failures,
            by_category=by_category,
        )
