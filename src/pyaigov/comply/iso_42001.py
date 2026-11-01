"""ISO/IEC 42001:2023 AI Management System compliance assessment for pyaigov.

Enumerates the clauses (4–10) and Annex A controls (A.2–A.10) from
ISO/IEC 42001:2023, the international standard for AI management systems.
The :class:`Iso42001` assessor accepts evidence strings keyed by clause/control
ID and produces an :class:`Iso42001Result` with coverage metrics and gap analysis.

References
----------
ISO/IEC 42001:2023 — Information technology — Artificial intelligence —
Management system.
https://www.iso.org/standard/81230.html
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Iso42001Control:
    """A single ISO/IEC 42001:2023 clause or Annex A control.

    Parameters
    ----------
    id:
        Unique control identifier, e.g. ``"5.1"`` or ``"A.3.2"``.
    name:
        Short human-readable name.
    description:
        Full description of the control's intent and requirements.
    """

    id: str
    name: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation."""
        return dataclasses.asdict(self)


@dataclass(frozen=True, slots=True)
class Iso42001Result:
    """Result of an ISO/IEC 42001:2023 compliance assessment.

    Parameters
    ----------
    coverage:
        Fraction of enumerated controls for which evidence was provided
        (0.0 – 1.0).
    gaps:
        List of :class:`Iso42001Control` objects for which no evidence was
        supplied.
    clause_results:
        Mapping of control ID → evidence string for assessed controls.
    """

    coverage: float
    gaps: list[Iso42001Control]
    clause_results: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain-dict representation (fully recursive)."""
        return {
            "coverage": self.coverage,
            "gaps": [dataclasses.asdict(g) for g in self.gaps],
            "clause_results": dict(self.clause_results),
        }

    def to_markdown(self) -> str:
        """Return a Markdown-formatted summary of the assessment result."""
        pct = f"{self.coverage * 100:.1f}%"
        total = len(self.clause_results) + len(self.gaps)
        lines: list[str] = [
            "## ISO/IEC 42001:2023 Assessment",
            "",
            f"- **Coverage:** {pct} ({len(self.clause_results)}/{total} controls)",
            "",
        ]

        if self.clause_results:
            lines.append("### Controls Assessed")
            lines.append("")
            lines.append("| Control ID | Evidence |")
            lines.append("| --- | --- |")
            for cid, evidence in self.clause_results.items():
                lines.append(f"| {cid} | {evidence} |")
            lines.append("")

        if self.gaps:
            lines.append("### Gaps (controls with no evidence)")
            lines.append("")
            lines.append("| Control ID | Name |")
            lines.append("| --- | --- |")
            for gap in self.gaps:
                lines.append(f"| {gap.id} | {gap.name} |")
        else:
            lines.append("### Gaps")
            lines.append("")
            lines.append("No gaps — full coverage achieved.")

        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ISO/IEC 42001:2023 Control Catalogue
# ---------------------------------------------------------------------------


def _c(cid: str, name: str, description: str) -> tuple[str, Iso42001Control]:
    """Convenience factory used when building ``ISO_42001_CONTROLS``."""
    return cid, Iso42001Control(id=cid, name=name, description=description)


ISO_42001_CONTROLS: dict[str, Iso42001Control] = dict(
    [
        # ================================================================
        # Clause 4 — Context of the Organization
        # ================================================================
        _c(
            "4.1",
            "Understanding the Organization and Its Context",
            "Determine external and internal issues relevant to the organization's "
            "purpose that affect the ability to achieve the intended outcome(s) of "
            "the AI management system.",
        ),
        _c(
            "4.2",
            "Understanding the Needs and Expectations of Interested Parties",
            "Determine interested parties relevant to the AI management system "
            "and their relevant requirements, including legal, regulatory, and "
            "contractual obligations.",
        ),
        _c(
            "4.3",
            "Determining the Scope of the AI Management System",
            "Determine the boundaries and applicability of the AI management system "
            "considering external and internal issues, interested party requirements, "
            "and AI systems developed or used by the organization.",
        ),
        _c(
            "4.4",
            "AI Management System",
            "Establish, implement, maintain, and continually improve the AI "
            "management system in accordance with the requirements of this document.",
        ),

        # ================================================================
        # Clause 5 — Leadership
        # ================================================================
        _c(
            "5.1",
            "Leadership and Commitment",
            "Top management shall demonstrate leadership and commitment with "
            "respect to the AI management system by taking accountability, "
            "ensuring policies and objectives are established, promoting continual "
            "improvement, and supporting other relevant management roles.",
        ),
        _c(
            "5.2",
            "AI Policy",
            "Top management shall establish an AI policy that is appropriate to "
            "the purpose of the organization, provides a framework for setting AI "
            "objectives, includes a commitment to satisfy applicable requirements "
            "and to continual improvement.",
        ),
        _c(
            "5.3",
            "Organizational Roles, Responsibilities and Authorities",
            "Top management shall ensure that responsibilities and authorities "
            "for relevant roles in the AI management system are assigned, "
            "communicated, and understood within the organization.",
        ),

        # ================================================================
        # Clause 6 — Planning
        # ================================================================
        _c(
            "6.1",
            "Actions to Address Risks and Opportunities",
            "Determine risks and opportunities considering organizational context "
            "and interested party requirements; plan actions to address them and "
            "integrate those actions into AI management system processes.",
        ),
        _c(
            "6.1.2",
            "AI Risk Assessment",
            "Apply the AI risk assessment process to produce consistent, valid, "
            "and comparable results; document and retain results as documented "
            "information.",
        ),
        _c(
            "6.1.3",
            "AI Risk Treatment",
            "Select appropriate risk treatment options considering risk assessment "
            "results; determine controls necessary to implement risk treatment "
            "and compare with Annex A controls.",
        ),
        _c(
            "6.2",
            "AI Objectives and Planning to Achieve Them",
            "Establish AI objectives at relevant functions and levels; objectives "
            "shall be consistent with the AI policy, measurable, monitored, "
            "communicated, and updated as appropriate.",
        ),

        # ================================================================
        # Clause 7 — Support
        # ================================================================
        _c(
            "7.1",
            "Resources",
            "Determine and provide resources needed for the establishment, "
            "implementation, maintenance, and continual improvement of the "
            "AI management system.",
        ),
        _c(
            "7.2",
            "Competence",
            "Determine necessary competence of persons doing work under the "
            "organization's control that affects AI system performance; ensure "
            "persons are competent and take actions to acquire necessary competence.",
        ),
        _c(
            "7.3",
            "Awareness",
            "Ensure persons doing work under the organization's control are "
            "aware of the AI policy, their contribution to the effectiveness "
            "of the AI management system, and implications of not conforming.",
        ),
        _c(
            "7.4",
            "Communication",
            "Determine internal and external communications relevant to the "
            "AI management system, including what, when, with whom, and how "
            "to communicate.",
        ),
        _c(
            "7.5",
            "Documented Information",
            "Maintain documented information required by this document and "
            "determined by the organization as necessary; control creation, "
            "update, and availability of documented information.",
        ),

        # ================================================================
        # Clause 8 — Operation
        # ================================================================
        _c(
            "8.1",
            "Operational Planning and Control",
            "Plan, implement, control, and maintain processes needed to meet "
            "requirements and implement actions identified in planning; control "
            "planned changes and review consequences of unintended changes.",
        ),
        _c(
            "8.2",
            "AI Risk Assessment (Operational)",
            "Perform AI risk assessments at planned intervals or when significant "
            "changes are proposed; retain results as documented information.",
        ),
        _c(
            "8.3",
            "AI Risk Treatment (Operational)",
            "Implement the AI risk treatment plan; retain results of risk treatment "
            "as documented information.",
        ),
        _c(
            "8.4",
            "AI System Impact Assessment",
            "Conduct impact assessments for AI systems to identify and evaluate "
            "potential impacts on individuals, groups, and society, including "
            "bias, fairness, and fundamental rights considerations.",
        ),

        # ================================================================
        # Clause 9 — Performance Evaluation
        # ================================================================
        _c(
            "9.1",
            "Monitoring, Measurement, Analysis and Evaluation",
            "Determine what needs to be monitored and measured, methods for "
            "monitoring and measurement, when analysis and evaluation shall "
            "be performed, and who shall analyse and evaluate.",
        ),
        _c(
            "9.2",
            "Internal Audit",
            "Conduct internal audits at planned intervals to provide information "
            "on whether the AI management system conforms to requirements and "
            "is effectively implemented and maintained.",
        ),
        _c(
            "9.3",
            "Management Review",
            "Top management shall review the AI management system at planned "
            "intervals to ensure its continuing suitability, adequacy, "
            "effectiveness, and alignment with the strategic direction.",
        ),

        # ================================================================
        # Clause 10 — Improvement
        # ================================================================
        _c(
            "10.1",
            "Nonconformity and Corrective Action",
            "React to nonconformities and take action to control and correct "
            "them and deal with consequences; determine root causes and implement "
            "actions to prevent recurrence.",
        ),
        _c(
            "10.2",
            "Continual Improvement",
            "Continually improve the suitability, adequacy, and effectiveness "
            "of the AI management system through use of AI policy, objectives, "
            "audit results, data analysis, and management reviews.",
        ),

        # ================================================================
        # Annex A — Reference Controls
        # A.2 — Policies related to AI
        # ================================================================
        _c(
            "A.2.1",
            "AI Policy (Annex)",
            "Establish, document, and communicate a policy for responsible AI "
            "development and use, aligned with organizational values and "
            "applicable legal requirements.",
        ),
        _c(
            "A.2.2",
            "AI-Specific Policies",
            "Establish and implement specific policies covering key AI risk areas "
            "such as data governance, fairness, transparency, and accountability.",
        ),

        # ================================================================
        # A.3 — Internal organization
        # ================================================================
        _c(
            "A.3.1",
            "Roles and Responsibilities for AI",
            "Assign clear roles and responsibilities for AI governance, including "
            "oversight of AI development, deployment, monitoring, and incident "
            "management.",
        ),
        _c(
            "A.3.2",
            "Reporting on AI Management Performance",
            "Establish processes for reporting on AI management system performance "
            "to top management and other relevant stakeholders.",
        ),

        # ================================================================
        # A.4 — Resources for AI systems
        # ================================================================
        _c(
            "A.4.1",
            "AI System Life Cycle",
            "Manage AI systems across their full lifecycle, including concept, "
            "design, development, testing, deployment, monitoring, and "
            "decommissioning.",
        ),
        _c(
            "A.4.2",
            "AI System Resources",
            "Identify and manage resources required for AI systems, including "
            "data, computing infrastructure, tooling, and human expertise.",
        ),
        _c(
            "A.4.3",
            "Responsible Acquisition of AI",
            "Apply due diligence and risk assessment when acquiring AI systems, "
            "components, or services from third parties.",
        ),

        # ================================================================
        # A.5 — AI system impact assessment
        # ================================================================
        _c(
            "A.5.1",
            "Impact Assessment for AI Systems",
            "Conduct and document impact assessments for AI systems before "
            "deployment and periodically thereafter, evaluating potential harms "
            "to individuals, groups, and society.",
        ),
        _c(
            "A.5.2",
            "Addressing Impact Assessment Findings",
            "Address and document findings from impact assessments; implement "
            "mitigations and monitor their effectiveness.",
        ),

        # ================================================================
        # A.6 — AI system data
        # ================================================================
        _c(
            "A.6.1",
            "Data for AI Systems",
            "Manage data used in AI systems with appropriate governance, ensuring "
            "data quality, representativeness, relevance, and compliance with "
            "data protection requirements.",
        ),
        _c(
            "A.6.2",
            "Data Acquisition and Collection",
            "Establish processes for responsible data acquisition and collection, "
            "including appropriate consent mechanisms and legal basis for processing.",
        ),

        # ================================================================
        # A.7 — Information for interested parties
        # ================================================================
        _c(
            "A.7.1",
            "AI System Documentation",
            "Create and maintain comprehensive documentation for AI systems, "
            "including intended purpose, capabilities, limitations, design "
            "decisions, and operational requirements.",
        ),
        _c(
            "A.7.2",
            "Transparency of AI Systems",
            "Ensure appropriate transparency about AI system operation, including "
            "disclosure to users that they are interacting with an AI system "
            "and explanation of relevant decisions.",
        ),
        _c(
            "A.7.3",
            "Communication with Interested Parties",
            "Communicate relevant information about AI systems to interested "
            "parties, including capabilities, limitations, risks, and how "
            "to seek redress.",
        ),

        # ================================================================
        # A.8 — Use of AI systems
        # ================================================================
        _c(
            "A.8.1",
            "Intended Use of AI Systems",
            "Ensure AI systems are deployed only for their intended purposes "
            "and that deployers understand the conditions of intended use.",
        ),
        _c(
            "A.8.2",
            "Human Oversight of AI Systems",
            "Implement human oversight mechanisms appropriate to the risk level "
            "of the AI system, enabling human review, intervention, and override.",
        ),
        _c(
            "A.8.3",
            "AI System Access Control",
            "Control access to AI systems and related resources to authorised "
            "persons only, with appropriate authentication and authorisation.",
        ),

        # ================================================================
        # A.9 — Additional controls for high impact AI systems
        # ================================================================
        _c(
            "A.9.1",
            "Technical and Organisational Measures for High Impact AI",
            "Implement additional technical and organisational measures for "
            "AI systems with potential for significant impact, including enhanced "
            "monitoring, testing, and governance controls.",
        ),
        _c(
            "A.9.2",
            "Incident Management for High Impact AI",
            "Establish robust incident detection, response, and recovery processes "
            "for high-impact AI systems, including clear escalation paths and "
            "stakeholder notification procedures.",
        ),

        # ================================================================
        # A.10 — Third-party and supply chain considerations
        # ================================================================
        _c(
            "A.10.1",
            "Third-Party AI System and Component Selection",
            "Evaluate and select third-party AI systems and components based "
            "on risk criteria, including assessments of provider trustworthiness, "
            "security practices, and compliance posture.",
        ),
        _c(
            "A.10.2",
            "Agreements with Third Parties",
            "Establish agreements with third-party AI providers covering data "
            "handling, security requirements, incident notification, audit rights, "
            "and liability allocation.",
        ),
        _c(
            "A.10.3",
            "Supply Chain Transparency for AI",
            "Maintain visibility into the AI supply chain, including provenance "
            "of data, models, and components used in AI systems.",
        ),
    ]
)


# ---------------------------------------------------------------------------
# Assessor
# ---------------------------------------------------------------------------


class Iso42001:
    """ISO/IEC 42001:2023 AI Management System compliance assessor.

    Usage
    -----
    ::

        iso = Iso42001()

        # List all controls
        controls = iso.list_controls()
        print(len(controls))         # total number of controls

        # Assess provided evidence
        result = iso.assess({
            "5.1": "AI governance board established with clear charter",
            "6.1": "Annual risk assessment process documented",
            "7.1": "Dedicated AI team with GPU compute allocated",
        })
        print(result.coverage)       # fraction of controls assessed
        print(result.to_markdown())
    """

    def list_controls(self) -> list[Iso42001Control]:
        """Return a list of all enumerated ISO/IEC 42001:2023 controls.

        Returns
        -------
        list[Iso42001Control]
            All clause and Annex A controls in catalogue order.
        """
        return list(ISO_42001_CONTROLS.values())

    def assess(
        self,
        controls: dict[str, str],
    ) -> Iso42001Result:
        """Assess ISO/IEC 42001:2023 compliance.

        Parameters
        ----------
        controls:
            Mapping of control ID → evidence string.  Control IDs not found
            in :data:`ISO_42001_CONTROLS` are silently ignored.

        Returns
        -------
        Iso42001Result
            Immutable result containing coverage metrics, assessed controls,
            and gap list.
        """
        total = len(ISO_42001_CONTROLS)
        clause_results: dict[str, str] = {}

        for control_id, evidence in controls.items():
            if control_id not in ISO_42001_CONTROLS:
                continue  # unknown IDs silently ignored
            clause_results[control_id] = evidence

        assessed_ids = set(clause_results)
        gaps = [c for cid, c in ISO_42001_CONTROLS.items() if cid not in assessed_ids]
        coverage = len(clause_results) / total if total > 0 else 0.0

        return Iso42001Result(
            coverage=coverage,
            gaps=gaps,
            clause_results=clause_results,
        )
