"""NIST AI RMF 1.0 compliance assessment for pyaigov.

Enumerates all controls from the NIST Artificial Intelligence Risk Management
Framework (AI RMF 1.0) across the four core functions: GOVERN, MAP, MEASURE,
and MANAGE.  The :class:`NistAiRmf` assessor accepts evidence strings keyed by
control ID and produces a :class:`NistAssessmentResult` with coverage metrics
and gap analysis.

References
----------
NIST AI RMF 1.0 (January 2023)
https://doi.org/10.6028/NIST.AI.100-1
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class NistFunction(StrEnum):
    """The four core functions of the NIST AI Risk Management Framework."""

    GOVERN = "GOVERN"
    MAP = "MAP"
    MEASURE = "MEASURE"
    MANAGE = "MANAGE"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NistControl:
    """A single NIST AI RMF control (category or sub-category).

    Parameters
    ----------
    id:
        Unique control identifier, e.g. ``"GOVERN-1.1"``.
    function:
        The AI RMF function this control belongs to.
    name:
        Short human-readable name from the published framework.
    description:
        Full description text from NIST AI RMF 1.0.
    """

    id: str
    function: NistFunction
    name: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)


@dataclass(frozen=True, slots=True)
class ControlAssessment:
    """Assessment record for a single NIST AI RMF control.

    Parameters
    ----------
    control_id:
        The control identifier, e.g. ``"GOVERN-1.1"``.
    status:
        One of ``"met"``, ``"not_met"``, ``"partial"``, or
        ``"not_applicable"``.
    evidence:
        Free-text description of the evidence supporting the status.
    """

    control_id: str
    status: str
    evidence: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)


@dataclass(frozen=True, slots=True)
class NistAssessmentResult:
    """Result of a NIST AI RMF compliance assessment.

    Parameters
    ----------
    system_name:
        Name of the AI system being assessed.
    risk_level:
        Self-declared or computed risk level (e.g. ``"high"``).
    coverage:
        Fraction of enumerated controls for which evidence was provided
        (0.0 – 1.0).
    controls_assessed:
        Number of controls with evidence supplied.
    controls_total:
        Total number of controls in the enumeration.
    gaps:
        Controls for which no evidence was provided.
    assessments:
        List of :class:`ControlAssessment` objects for assessed controls.
    """

    system_name: str
    risk_level: str
    coverage: float
    controls_assessed: int
    controls_total: int
    gaps: list[NistControl]
    assessments: list[ControlAssessment]

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation (fully recursive)."""
        return dataclasses.asdict(self)

    def to_markdown(self) -> str:
        """Return a Markdown-formatted summary of the assessment result."""
        pct = f"{self.coverage * 100:.1f}%"
        lines: list[str] = [
            f"## NIST AI RMF Assessment — {self.system_name}",
            "",
            f"- **Risk Level:** {self.risk_level}",
            f"- **Coverage:** {pct} ({self.controls_assessed}/{self.controls_total} controls)",
            "",
        ]

        if self.assessments:
            lines.append("### Controls Assessed")
            lines.append("")
            lines.append("| Control ID | Status | Evidence |")
            lines.append("| --- | --- | --- |")
            for a in self.assessments:
                lines.append(f"| {a.control_id} | {a.status} | {a.evidence} |")
            lines.append("")

        if self.gaps:
            lines.append("### Gaps (controls with no evidence)")
            lines.append("")
            lines.append("| Control ID | Function | Name |")
            lines.append("| --- | --- | --- |")
            for gap in self.gaps:
                lines.append(f"| {gap.id} | {gap.function} | {gap.name} |")
        else:
            lines.append("### Gaps")
            lines.append("")
            lines.append("No gaps — full coverage achieved.")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# NIST AI RMF 1.0 Control Catalogue
# ---------------------------------------------------------------------------
# Source: NIST AI 100-1, January 2023
# The framework is structured as four functions each containing numbered
# categories (e.g. GOVERN-1) and sub-categories (e.g. GOVERN-1.1).
# We enumerate sub-categories only (the leaf controls), which is consistent
# with how the framework is operationalised in practice.
# ---------------------------------------------------------------------------


def _c(
    cid: str,
    function: NistFunction,
    name: str,
    description: str,
) -> tuple[str, NistControl]:
    """Convenience factory used when building ``NIST_CONTROLS``."""
    return cid, NistControl(id=cid, function=function, name=name, description=description)


_G = NistFunction.GOVERN
_M = NistFunction.MAP
_ME = NistFunction.MEASURE
_MG = NistFunction.MANAGE

NIST_CONTROLS: dict[str, NistControl] = dict(
    [
        # ================================================================
        # GOVERN
        # ================================================================
        # GOVERN-1: Policies, processes, procedures, and practices across the
        # organization related to the mapping, measuring, and managing of AI
        # risks are in place, transparent, and implemented effectively.
        _c(
            "GOVERN-1.1",
            _G,
            "Organizational AI Risk Policies",
            "Policies, processes, procedures, and practices across the organization "
            "related to the mapping, measuring, and managing of AI risks are in place, "
            "transparent, and implemented effectively.",
        ),
        _c(
            "GOVERN-1.2",
            _G,
            "Accountability and Responsibility",
            "Accountability and responsibility for organizational roles and "
            "responsibilities related to AI risk management are clearly established "
            "and communicated across the organization.",
        ),
        _c(
            "GOVERN-1.3",
            _G,
            "Organizational Risk Tolerance",
            "Organizational risk tolerances for AI systems are established, communicated, "
            "and refined over time for AI risks, including transparency and accountability "
            "in the AI supply chain.",
        ),
        _c(
            "GOVERN-1.4",
            _G,
            "AI Risk Management Integration",
            "Organizational teams are committed to a culture that considers and "
            "communicates AI risk, and that risk management is integrated into broader "
            "organizational processes.",
        ),
        _c(
            "GOVERN-1.5",
            _G,
            "Organizational Risk Culture",
            "Organizational risk culture and enterprise risk management processes "
            "include AI risk management and are tailored to diverse AI-specific risk "
            "profiles, including those associated with third-party risk.",
        ),
        _c(
            "GOVERN-1.6",
            _G,
            "Risk Management Training",
            "Policies and procedures are established for organizational teams to "
            "manage AI risks; related processes are followed, tested, and "
            "documented, and staff are trained and capable.",
        ),
        _c(
            "GOVERN-1.7",
            _G,
            "AI Risk Monitoring",
            "Processes and procedures are in place for ongoing identification and "
            "monitoring of risks, including collecting, evaluating, and incorporating "
            "feedback from deployed systems and users.",
        ),
        # GOVERN-2: Accountability structures are in place so that the
        # appropriate teams and individuals are empowered, responsible, and
        # trained for mapping, measuring, and managing AI risks.
        _c(
            "GOVERN-2.1",
            _G,
            "Roles and Responsibilities for AI Risk",
            "Roles and responsibilities for AI risk management and oversight are "
            "designated within the organization and are communicated, documented, "
            "and supported through training.",
        ),
        _c(
            "GOVERN-2.2",
            _G,
            "Diverse AI Risk Management Teams",
            "The organization's personnel and partners receive AI risk management "
            "training to enable them to perform their respective tasks.",
        ),
        _c(
            "GOVERN-2.3",
            _G,
            "AI Workforce Competencies",
            "Organizational operations in AI risk management consider team "
            "diversity, including multidisciplinary perspectives and relevant domain "
            "expertise.",
        ),
        _c(
            "GOVERN-2.4",
            _G,
            "Organizational Culture of Responsibility",
            "Organizational teams are committed to and engaged with ensuring "
            "AI system trustworthiness, including transparency, accountability, "
            "fairness, bias mitigation, and privacy protection.",
        ),
        # GOVERN-3: Organizational teams are committed to a culture that considers
        # and communicates AI risk.
        _c(
            "GOVERN-3.1",
            _G,
            "AI Risk Communication Culture",
            "Decision-making related to mapping, measuring, and managing AI risk "
            "is informed by a diverse team that includes domain experts and those "
            "affected by AI system deployment.",
        ),
        _c(
            "GOVERN-3.2",
            _G,
            "Executive AI Risk Awareness",
            "Senior leadership, including executive management, are informed of "
            "and engaged in addressing AI risk management, and demonstrate "
            "commitment to responsible AI practice.",
        ),
        # GOVERN-4: Organizational teams are committed to a culture that considers
        # and communicates AI risk.
        _c(
            "GOVERN-4.1",
            _G,
            "Organizational Processes for AI Risk",
            "Organizational processes and controls for AI risk management are "
            "in place and are followed, documented, and tested on a regular basis.",
        ),
        _c(
            "GOVERN-4.2",
            _G,
            "AI Risk Management Plans",
            "Organizational risk management plans include AI-specific risk "
            "profiles and action plans for their mitigation.",
        ),
        # GOVERN-5: Organizational policies and practices reflect AI risk
        # management through engagement with external parties.
        _c(
            "GOVERN-5.1",
            _G,
            "External AI Risk Engagement",
            "Organizational policies and practices for AI risk management are "
            "communicated to external parties, including AI supply chain actors "
            "and affected communities.",
        ),
        _c(
            "GOVERN-5.2",
            _G,
            "AI Procurement and Third-Party Risk",
            "Policies and procedures for AI procurement include risk management "
            "requirements applied to vendors, third parties, and supply chain partners.",
        ),
        # GOVERN-6: Policies and procedures are in place to address AI risks
        # and impacts.
        _c(
            "GOVERN-6.1",
            _G,
            "Policies for Trustworthy AI",
            "Policies and procedures are in place to address AI system trustworthiness, "
            "including documentation, transparency, fairness, privacy, safety, and "
            "security requirements.",
        ),
        _c(
            "GOVERN-6.2",
            _G,
            "AI Incident Management Policies",
            "Policies and procedures for responding to and recovering from AI "
            "system incidents and failures are established and tested.",
        ),
        # ================================================================
        # MAP
        # ================================================================
        # MAP-1: Context is established for the AI risk assessment.
        _c(
            "MAP-1.1",
            _M,
            "Intended Purpose and Context",
            "The specific context in which AI systems are intended to be deployed "
            "is well-understood, including the intended purpose, beneficial uses, "
            "target users, and operational environment.",
        ),
        _c(
            "MAP-1.2",
            _M,
            "Scientific and Technical Basis",
            "The scientific and technical basis for AI system claims are understood "
            "and documented, including information about training data, model design "
            "choices, and known limitations.",
        ),
        _c(
            "MAP-1.3",
            _M,
            "AI Risk Categories",
            "AI risks and their likelihood and magnitude are understood and documented, "
            "including how risks from AI systems may compound or interact with "
            "other organizational risks.",
        ),
        _c(
            "MAP-1.4",
            _M,
            "Stakeholder Identification",
            "Stakeholders, including those who may be impacted by the AI system, "
            "are identified and their interests are considered during risk assessment.",
        ),
        _c(
            "MAP-1.5",
            _M,
            "Organizational Risk Mapping",
            "Organizational risk tolerance is applied to the AI system context and related risk assessment activities.",
        ),
        _c(
            "MAP-1.6",
            _M,
            "AI System Information Sources",
            "Sources of bias and variance in AI systems are identified, and "
            "relevant contextual factors are documented to support risk mapping.",
        ),
        # MAP-2: Scientific understanding of the AI lifecycle phases is applied.
        _c(
            "MAP-2.1",
            _M,
            "AI Lifecycle Risk Mapping",
            "Risk measurement approaches and metrics are identified and documented "
            "for each AI lifecycle phase, from design through deployment and "
            "post-deployment monitoring.",
        ),
        _c(
            "MAP-2.2",
            _M,
            "AI Deployment Context",
            "Deployment context is assessed and documented, including how the AI "
            "system will interact with people, processes, and other systems in "
            "its intended operational environment.",
        ),
        _c(
            "MAP-2.3",
            _M,
            "AI Benefits and Costs",
            "Potential benefits and costs of AI system deployment are identified "
            "and weighed against each other, and both are documented.",
        ),
        # MAP-3: AI risks and benefits are mapped to existing controls and processes.
        _c(
            "MAP-3.1",
            _M,
            "AI Risk and Benefit Trade-offs",
            "Potential impacts of AI systems to individuals, groups, communities, "
            "organizations, and society are understood and documented, including "
            "positive and negative impacts.",
        ),
        _c(
            "MAP-3.2",
            _M,
            "Risk Prioritization",
            "AI system risks are prioritized based on likelihood, magnitude, and "
            "organizational risk tolerance, and documented in organizational risk "
            "registers.",
        ),
        _c(
            "MAP-3.3",
            _M,
            "AI Use-Case Risk Profiles",
            "AI risk profiles are created for specific use cases and are updated "
            "as context evolves, incorporating lessons learned from deployed systems.",
        ),
        _c(
            "MAP-3.4",
            _M,
            "AI Risk Documentation",
            "Risks related to AI system design, development, deployment, and use "
            "are documented, including those that emerge from interactions with "
            "other systems, processes, and people.",
        ),
        _c(
            "MAP-3.5",
            _M,
            "Supply Chain AI Risk",
            "Risks related to third-party AI components, including hardware, "
            "software, data, and services, are mapped and documented.",
        ),
        # MAP-4: Risks are mapped by considering impacts on individuals, groups,
        # communities, organizations, and society.
        _c(
            "MAP-4.1",
            _M,
            "Human Impact Assessment",
            "Impacts of the AI system on human rights, civil liberties, and other "
            "values are considered, documented, and incorporated into the risk map.",
        ),
        _c(
            "MAP-4.2",
            _M,
            "AI Fairness and Bias Mapping",
            "AI system risks related to bias, fairness, and discriminatory impacts "
            "are identified, documented, and incorporated into the risk map.",
        ),
        # MAP-5: Likelihood and impact of risk is assessed.
        _c(
            "MAP-5.1",
            _M,
            "Likelihood and Severity Assessment",
            "The likelihood and magnitude of AI system risks are assessed using "
            "both qualitative and quantitative methods and documented for decision-making.",
        ),
        _c(
            "MAP-5.2",
            _M,
            "AI Risk Treatment Options",
            "Risk treatment options, including mitigation, transfer, avoidance, "
            "and acceptance, are identified and documented for each identified risk.",
        ),
        # ================================================================
        # MEASURE
        # ================================================================
        # MEASURE-1: AI risk measurement approaches are identified and applied.
        _c(
            "MEASURE-1.1",
            _ME,
            "AI Risk Measurement Plans",
            "AI risk measurement approaches, including metrics, methods, and tools, "
            "are identified, documented, and applied throughout the AI lifecycle.",
        ),
        _c(
            "MEASURE-1.2",
            _ME,
            "AI Risk Metrics",
            "Metrics for measuring AI risks are identified, documented, and "
            "applied in accordance with organizational risk tolerance and AI "
            "system context.",
        ),
        _c(
            "MEASURE-1.3",
            _ME,
            "Measurement Effectiveness Assessment",
            "The effectiveness of AI risk measurement approaches is assessed, "
            "documented, and updated as the AI system context evolves.",
        ),
        # MEASURE-2: AI systems are evaluated for trustworthy characteristics.
        _c(
            "MEASURE-2.1",
            _ME,
            "AI Trustworthiness Evaluation",
            "AI systems are evaluated for trustworthy characteristics, including "
            "accuracy, reliability, robustness, bias, explainability, privacy, "
            "safety, and security.",
        ),
        _c(
            "MEASURE-2.2",
            _ME,
            "AI System Testing",
            "AI systems are tested in representative contexts, including scenarios "
            "reflecting real deployment conditions, edge cases, and adversarial "
            "inputs.",
        ),
        _c(
            "MEASURE-2.3",
            _ME,
            "AI Bias and Fairness Evaluation",
            "AI system bias and fairness are evaluated using appropriate metrics "
            "and test data representative of the deployment population.",
        ),
        _c(
            "MEASURE-2.4",
            _ME,
            "AI Explainability and Interpretability",
            "AI system explainability and interpretability are evaluated, including "
            "the extent to which AI system decisions and outputs can be understood "
            "by intended users.",
        ),
        _c(
            "MEASURE-2.5",
            _ME,
            "AI Privacy Risk Evaluation",
            "Privacy risks associated with AI systems, including risks related to "
            "personal data, are identified and evaluated using appropriate methods.",
        ),
        _c(
            "MEASURE-2.6",
            _ME,
            "AI Security and Resilience Evaluation",
            "AI system security and resilience are evaluated, including risks "
            "related to adversarial attacks, data poisoning, and model theft.",
        ),
        _c(
            "MEASURE-2.7",
            _ME,
            "AI System Performance Monitoring",
            "AI system performance is monitored in deployment contexts, including "
            "detecting performance degradation, distributional shift, and "
            "unexpected behaviors.",
        ),
        _c(
            "MEASURE-2.8",
            _ME,
            "AI Impact Evaluation",
            "Impacts of the AI system on individuals, groups, communities, and "
            "society are evaluated, including intended and unintended consequences.",
        ),
        # MEASURE-3: AI risks and trustworthiness are evaluated and communicated.
        _c(
            "MEASURE-3.1",
            _ME,
            "AI Risk Reporting",
            "Identified AI risks are reported to appropriate personnel within "
            "the organization, documented in risk registers, and tracked over time.",
        ),
        _c(
            "MEASURE-3.2",
            _ME,
            "Trustworthiness Communication",
            "AI system trustworthiness, including known limitations and risks, "
            "is communicated to relevant stakeholders in accessible language.",
        ),
        _c(
            "MEASURE-3.3",
            _ME,
            "External AI Risk Reporting",
            "AI risk information is shared with external stakeholders, including "
            "affected communities and oversight bodies, as appropriate.",
        ),
        # MEASURE-4: Feedback is incorporated into the risk management process.
        _c(
            "MEASURE-4.1",
            _ME,
            "AI Feedback Integration",
            "Feedback from AI system users, operators, and affected communities "
            "is collected, documented, and incorporated into risk management "
            "processes.",
        ),
        _c(
            "MEASURE-4.2",
            _ME,
            "AI Measurement Improvement",
            "AI risk measurement approaches are improved based on lessons learned "
            "from deployed systems, evolving best practices, and stakeholder feedback.",
        ),
        # ================================================================
        # MANAGE
        # ================================================================
        # MANAGE-1: AI risks are prioritized and managed.
        _c(
            "MANAGE-1.1",
            _MG,
            "AI Risk Prioritization and Response",
            "AI risks are prioritized and responded to based on their likelihood "
            "and magnitude, using documented risk response plans.",
        ),
        _c(
            "MANAGE-1.2",
            _MG,
            "AI Risk Response Plans",
            "AI risk response plans are developed, documented, communicated, and "
            "implemented across relevant organizational teams.",
        ),
        _c(
            "MANAGE-1.3",
            _MG,
            "AI Risk Treatment Implementation",
            "AI risk treatment options are implemented, tracked, and evaluated for effectiveness on a regular basis.",
        ),
        _c(
            "MANAGE-1.4",
            _MG,
            "AI Risk Escalation",
            "Processes for escalating AI risks that cannot be adequately mitigated "
            "are established, documented, and followed.",
        ),
        # MANAGE-2: Strategies for managing AI risks and incidents are in place.
        _c(
            "MANAGE-2.1",
            _MG,
            "AI Incident Response",
            "Incident response plans for AI systems are established, tested, "
            "documented, and practiced, including procedures for containing, "
            "eradicating, and recovering from AI-related incidents.",
        ),
        _c(
            "MANAGE-2.2",
            _MG,
            "AI System Deactivation",
            "Processes for deactivating or rolling back AI systems that pose "
            "unacceptable risk are established, tested, and documented.",
        ),
        _c(
            "MANAGE-2.3",
            _MG,
            "AI Risk Notification",
            "Affected parties are notified of AI system incidents and failures in a timely and transparent manner.",
        ),
        _c(
            "MANAGE-2.4",
            _MG,
            "AI Post-Incident Review",
            "Post-incident reviews of AI system failures and near-misses are "
            "conducted, documented, and used to improve risk management practices.",
        ),
        # MANAGE-3: AI risks are managed across the AI lifecycle.
        _c(
            "MANAGE-3.1",
            _MG,
            "AI Lifecycle Risk Management",
            "AI risks are managed across all phases of the AI lifecycle, including "
            "design, development, deployment, and post-deployment, with appropriate "
            "controls at each phase.",
        ),
        _c(
            "MANAGE-3.2",
            _MG,
            "AI System Updates and Maintenance",
            "AI system updates, retraining, and maintenance activities are "
            "managed and documented, including assessment of the risk impact "
            "of proposed changes.",
        ),
        _c(
            "MANAGE-3.3",
            _MG,
            "AI Supply Chain Risk Management",
            "AI supply chain risks are managed, including risks from third-party data, models, hardware, and services.",
        ),
        # MANAGE-4: AI risks and benefits are continuously monitored.
        _c(
            "MANAGE-4.1",
            _MG,
            "AI System Continuous Monitoring",
            "AI systems are continuously monitored in deployment contexts to "
            "detect unexpected behaviors, performance degradation, and emerging "
            "risks.",
        ),
        _c(
            "MANAGE-4.2",
            _MG,
            "AI Benefit-Risk Reassessment",
            "Benefit-risk assessments for deployed AI systems are conducted on "
            "a regular basis and used to inform decisions about continued "
            "deployment, modification, or decommissioning.",
        ),
        _c(
            "MANAGE-4.3",
            _MG,
            "AI Risk Management Continuous Improvement",
            "AI risk management processes are continuously improved based on "
            "lessons learned, evolving threats, and emerging best practices.",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Assessor
# ---------------------------------------------------------------------------


class NistAiRmf:
    """NIST AI RMF 1.0 compliance assessor.

    Usage
    -----
    ::

        rmf = NistAiRmf()
        result = rmf.assess(
            system_name="Risk Scorer",
            risk_level="high",
            controls={
                "GOVERN-1.1": "AI governance board established",
                "MAP-1.1": "Intended purpose documented",
            },
        )
        print(result.coverage)          # fraction of controls assessed
        print(result.to_markdown())
    """

    def list_controls(
        self,
        function: NistFunction | None = None,
    ) -> list[NistControl]:
        """Return a list of all enumerated NIST AI RMF controls.

        Parameters
        ----------
        function:
            If provided, return only controls belonging to that function.
            If ``None`` (default), return all controls.
        """
        if function is None:
            return list(NIST_CONTROLS.values())
        return [c for c in NIST_CONTROLS.values() if c.function == function]

    def assess(
        self,
        system_name: str,
        risk_level: str,
        controls: dict[str, str],
    ) -> NistAssessmentResult:
        """Assess NIST AI RMF compliance for an AI system.

        Parameters
        ----------
        system_name:
            Human-readable name of the AI system being assessed.
        risk_level:
            Self-declared or computed risk level, e.g. ``"high"``.
        controls:
            Mapping of control ID → evidence string.  Control IDs not found
            in :data:`NIST_CONTROLS` are silently ignored.

        Returns
        -------
        NistAssessmentResult
            Immutable result containing coverage metrics, assessed controls,
            and gap list.
        """
        total = len(NIST_CONTROLS)
        assessments: list[ControlAssessment] = []

        for control_id, evidence in controls.items():
            if control_id not in NIST_CONTROLS:
                continue  # unknown IDs are ignored
            assessments.append(
                ControlAssessment(
                    control_id=control_id,
                    status="met",
                    evidence=evidence,
                )
            )

        assessed_ids = {a.control_id for a in assessments}
        gaps = [c for cid, c in NIST_CONTROLS.items() if cid not in assessed_ids]
        coverage = len(assessments) / total if total > 0 else 0.0

        return NistAssessmentResult(
            system_name=system_name,
            risk_level=risk_level,
            coverage=coverage,
            controls_assessed=len(assessments),
            controls_total=total,
            gaps=gaps,
            assessments=assessments,
        )
