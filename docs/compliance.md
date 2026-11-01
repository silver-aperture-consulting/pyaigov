# Compliance

`pyaigov.comply` provides tools for assessing AI systems against established governance frameworks and generating structured documentation.

## Installation

```bash
pip install pyaigov
```

## NIST AI RMF

Assess an AI system against all 67 controls of the NIST AI Risk Management Framework 1.0, across the four core functions: GOVERN, MAP, MEASURE, MANAGE.

```python
from pyaigov.comply import NistAiRmf, NistFunction

rmf = NistAiRmf()

# List all controls (or filter by function)
all_controls = rmf.list_controls()
govern_only  = rmf.list_controls(function=NistFunction.GOVERN)

# Assess — provide evidence strings keyed by control ID
result = rmf.assess(
    system_name="LoanApprovalClassifier v2",
    risk_level="high",
    controls={
        "GOVERN-1.1": "AI Risk Policy v2.3 approved by the board.",
        "GOVERN-1.2": "RACI matrix signed off by CTO.",
        "MAP-1.1": "Intended purpose documented in design spec.",
        "MEASURE-2.6": "Fairness metrics computed monthly with pyaigov.",
        "MANAGE-1.1": "Response plan documented for each identified risk.",
    },
)

print(result.coverage)            # e.g. 0.269 (26.9% of 67 controls)
print(result.controls_assessed)   # 18
print(result.controls_total)      # 67
print(result.gaps[:3])            # first 3 gap controls
print(result.to_markdown())
```

### NistAssessmentResult fields

| Field | Description |
|---|---|
| `system_name` | Name of the system being assessed |
| `risk_level` | Declared risk level |
| `coverage` | Fraction of controls with evidence (0.0–1.0) |
| `controls_assessed` | Count of assessed controls |
| `controls_total` | Total controls in the framework |
| `gaps` | Controls with no evidence provided |
| `assessments` | List of ControlAssessment objects |

## EU AI Act

Classify a system's risk level and assess conformance with EU AI Act requirements.

```python
from pyaigov.comply import EuAiAct

act = EuAiAct()
result = act.assess(
    system_name="LoanApprovalClassifier",
    use_case="Consumer credit scoring",
    sector="financial_services",
    affects_fundamental_rights=True,
)
print(result.risk_level)         # e.g. "high"
print(result.applicable_articles)
print(result.to_markdown())
```

## ISO 42001

Assess conformance with ISO/IEC 42001:2023 (AI Management System).

```python
from pyaigov.comply import Iso42001

iso = Iso42001()
result = iso.assess(
    system_name="LoanApprovalClassifier",
    controls={
        "6.1": "Risk register maintained and reviewed quarterly.",
        "8.4": "AI impact assessment completed and approved.",
        "9.1": "Monthly metrics review with pyaigov EvalSuite.",
    },
)
print(result.coverage)
print(result.to_markdown())
```

## Model Card

Build a structured, machine-readable model card and save it as Markdown.

```python
from pyaigov.comply import ModelCard
from pyaigov.fairness import demographic_parity

fairness = demographic_parity(y_true, y_pred, groups)

card = ModelCard(
    name="LoanApprovalClassifier",
    description="Binary classifier for consumer loan approval.",
    version="2.1.0",
    metrics={"accuracy": 0.913, "f1_score": 0.887, "roc_auc": 0.954},
    limitations=[
        "Trained on US applicants only.",
        "Requires human review for edge cases.",
    ],
    fairness_results=fairness,
    intended_use="Internal underwriting decision support.",
    out_of_scope="Automated decisions without human review.",
    training_data="350,000 anonymised loan applications, 2018-2023.",
    eval_data="30,000 held-out applications, 2023.",
)

print(card.to_markdown())
card.save("model_card.md")
```

## Data Sheet

Document a dataset's provenance, collection methodology, and known limitations.

```python
from pyaigov.comply import DataSheet

sheet = DataSheet(
    name="LoanApplications2018-2023",
    description="Anonymised consumer loan application data.",
    source="Internal origination system",
    collection_method="Automated ETL with PII scrubbing via pyaigov",
    known_issues=["Underrepresentation of applicants aged 18-25"],
    intended_uses=["Model training", "Fairness auditing"],
)
print(sheet.to_markdown())
sheet.save("datasheet.md")
```

## Audit Trail

Immutable, append-only log of governance events with HMAC-based tamper detection.

```python
from pyaigov.comply import AuditTrail

trail = AuditTrail(system_name="LoanApprovalClassifier")

# Log governance events
trail.log(event="model_deployed", actor="ml-team", details={"version": "2.1.0"})
trail.log(event="fairness_check", actor="ci-pipeline", details={"ratio": 0.86})
trail.log(event="pii_scrub",     actor="pipeline",    details={"matches": 3})

# Verify integrity
print(trail.verify())   # True if no tampering detected

# Export
entries = trail.entries()
for entry in entries:
    print(entry.timestamp, entry.event, entry.actor)
```

## Examples

```bash
python examples/model_card_generator.py
python examples/nist_compliance_check.py
```

## Related

- [Regulatory Mapping](regulatory-mapping.md) — detailed control-to-module mapping
- [Fairness](fairness.md) — embed fairness results in model cards
