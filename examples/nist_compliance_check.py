"""nist_compliance_check.py — Assess an AI system against NIST AI RMF 1.0.

Demonstrates how to use pyaigov.comply.NistAiRmf to map organizational
evidence to NIST AI RMF controls and generate a gap report.
No API keys required.
"""
from pyaigov.comply import NistAiRmf, NistFunction

# ---------------------------------------------------------------------------
# 1. Initialise the assessor
# ---------------------------------------------------------------------------
rmf = NistAiRmf()

# List total controls available
all_controls = rmf.list_controls()
govern_controls = rmf.list_controls(function=NistFunction.GOVERN)
print(f"Total NIST AI RMF controls: {len(all_controls)}")
print(f"GOVERN controls: {len(govern_controls)}")

# ---------------------------------------------------------------------------
# 2. Provide evidence for controls you have addressed
#    Keys are control IDs (e.g. "GOVERN-1.1"); values are evidence strings.
#    Any key not in NIST_CONTROLS is silently ignored.
# ---------------------------------------------------------------------------
evidence: dict[str, str] = {
    # GOVERN function
    "GOVERN-1.1": (
        "AI Risk Policy v2.3 approved by the board and published on the intranet. "
        "Reviewed quarterly by the AI Governance Committee."
    ),
    "GOVERN-1.2": (
        "RACI matrix for AI risk management signed off by CTO and Chief Risk Officer. "
        "Roles documented in the AI Governance Charter."
    ),
    "GOVERN-1.3": (
        "Risk appetite statement for AI systems included in 2024 Enterprise Risk "
        "Management Framework. High-risk systems require executive sponsor sign-off."
    ),
    "GOVERN-2.1": (
        "AI Governance Committee meets monthly. Minutes and action items tracked "
        "in JIRA. Executive sponsor assigned for each Tier-1 AI system."
    ),
    "GOVERN-4.1": (
        "Third-party model risk assessments completed for all vendor AI tools. "
        "SLAs include responsible AI clauses."
    ),
    # MAP function
    "MAP-1.1": (
        "Intended purpose, context of use, and user population documented in "
        "system design specification for all production AI systems."
    ),
    "MAP-1.5": (
        "Impact assessment completed for LoanApprovalClassifier v2.1. "
        "Identified potential for discriminatory outcomes; mitigations implemented."
    ),
    "MAP-2.1": (
        "Scientific consensus review conducted for model foundations. "
        "Peer-reviewed literature cited in model card."
    ),
    "MAP-3.5": (
        "Organizational risk tolerance thresholds defined: accuracy >= 0.90, "
        "fairness ratio >= 0.80, uptime >= 99.5%."
    ),
    # MEASURE function
    "MEASURE-1.1": (
        "Metrics framework covering accuracy, fairness, reliability, and safety "
        "defined and approved. pyaigov used for automated fairness checks."
    ),
    "MEASURE-2.1": (
        "Monthly automated evaluation runs via pyaigov EvalSuite. Results "
        "stored in the ML platform with 12-month retention."
    ),
    "MEASURE-2.5": (
        "Drift detection enabled via pyaigov.observe.DriftDetector. Alerts "
        "fire when KL divergence exceeds 0.1. On-call runbook updated."
    ),
    "MEASURE-2.6": (
        "Fairness metrics (demographic parity, disparate impact) computed "
        "monthly using pyaigov.fairness. Reports shared with Risk Committee."
    ),
    "MEASURE-4.1": (
        "Risk measurement results reviewed in quarterly AI Risk Review Board. "
        "Non-conformances tracked to closure."
    ),
    # MANAGE function
    "MANAGE-1.1": (
        "Response plan documented for each identified risk. Owners assigned "
        "with target remediation dates tracked in risk register."
    ),
    "MANAGE-2.2": (
        "Incident response playbook updated to include AI-specific failure modes. "
        "Tabletop exercise conducted 2024-Q2."
    ),
    "MANAGE-3.1": (
        "AI system performance reviewed post-deployment at 30/60/90 days. "
        "Rollback procedure tested and documented."
    ),
    "MANAGE-4.1": (
        "Lessons learned documented after each significant AI incident. "
        "Shared with the AI CoP (Community of Practice)."
    ),
}

# ---------------------------------------------------------------------------
# 3. Run the assessment
# ---------------------------------------------------------------------------
result = rmf.assess(
    system_name="LoanApprovalClassifier v2.1",
    risk_level="high",
    controls=evidence,
)

# ---------------------------------------------------------------------------
# 4. Print the report
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print(result.to_markdown())
print("=" * 60)

# ---------------------------------------------------------------------------
# 5. Summary stats
# ---------------------------------------------------------------------------
print(f"\nControls assessed : {result.controls_assessed}/{result.controls_total}")
print(f"Coverage          : {result.coverage:.1%}")
print(f"Risk level        : {result.risk_level}")
print(f"Open gaps         : {len(result.gaps)}")

if result.gaps:
    print("\nTop 5 gap controls to address next:")
    for gap in result.gaps[:5]:
        print(f"  [{gap.function}] {gap.id}: {gap.name}")
