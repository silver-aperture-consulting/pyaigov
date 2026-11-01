# Fairness

`pyaigov.fairness` provides metrics and auditing tools for measuring algorithmic fairness across sensitive groups. All metrics use NumPy and require no external services.

## Installation

```bash
pip install pyaigov
```

## Demographic Parity

Measures whether positive prediction rates are equal across groups (the four-fifths rule).

```python
import numpy as np
from pyaigov.fairness import demographic_parity

y_true = np.array([1, 0, 1, 1, 0, 1, 0, 1])
y_pred = np.array([1, 0, 1, 0, 0, 1, 0, 1])
groups = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])

result = demographic_parity(y_true, y_pred, groups, threshold=0.8)
print(result.ratio)             # min_rate / max_rate
print(result.passes)            # True if ratio >= threshold
print(result.group_rates)       # {"A": 0.75, "B": 0.75}
print(result.message)           # Human-readable status
print(result.to_markdown())
```

### DemographicParityResult fields

| Field | Description |
|---|---|
| `ratio` | `min(group_rate) / max(group_rate)`. 1.0 = perfect parity. |
| `passes` | `True` if ratio >= threshold |
| `group_rates` | Dict of group → positive prediction rate |
| `privileged_rate` | Rate of the most-favoured group |
| `unprivileged_rate` | Rate of the least-favoured group |
| `threshold` | The threshold used (default 0.8) |
| `message` | Human-readable PASS/FAIL message |

## Equalized Odds

Measures whether true positive rates and false positive rates are equal across groups.

```python
from pyaigov.fairness import equalized_odds

result = equalized_odds(y_true, y_pred, groups)
print(result.tpr_ratio)   # TPR parity ratio
print(result.fpr_ratio)   # FPR parity ratio
print(result.passes)
```

## Disparate Impact

Measures whether selection rates (y_pred only) satisfy the four-fifths rule.

```python
from pyaigov.fairness import disparate_impact

result = disparate_impact(y_pred, groups)
print(result.ratio)               # min_rate / max_rate
print(result.four_fifths_rule)    # True if ratio >= 0.8
print(result.selection_rates)     # per-group selection rates
```

## Calibration

Measures whether predicted probabilities are calibrated equally across groups.

```python
from pyaigov.fairness import calibration

result = calibration(y_true, y_prob, groups)
print(result.max_calibration_gap)
print(result.passes)
```

## Intersectional Audit

Audits fairness at the intersection of multiple sensitive attributes (e.g., gender × race).

```python
from pyaigov.fairness import intersectional_audit

# groups is a 2-D array or list of tuples
result = intersectional_audit(y_true, y_pred, groups)
print(result.worst_group)
print(result.worst_group_rate)
print(result.to_markdown())
```

## Fairness Report

Aggregate multiple fairness results into a single report.

```python
from pyaigov.fairness import FairnessReport, demographic_parity, disparate_impact

dp = demographic_parity(y_true, y_pred, groups)
di = disparate_impact(y_pred, groups)

report = FairnessReport(results={"demographic_parity": dp, "disparate_impact": di})
print(report.to_markdown())
```

## Full audit example

```bash
python examples/fairness_audit.py
```

## Related

- [Compliance](compliance.md) — embed fairness results in model cards
- [Regulatory Mapping](regulatory-mapping.md) — EU AI Act Art. 10, NIST MEASURE-2.6, ISO 42001 §8.4
