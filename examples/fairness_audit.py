"""fairness_audit.py — Demographic parity and disparate impact audit.

Generates synthetic loan-approval data for two demographic groups and
runs demographic parity + disparate impact checks using pyaigov.fairness.
No API keys required.
"""
import numpy as np
from pyaigov.fairness import demographic_parity, disparate_impact

# ---------------------------------------------------------------------------
# 1. Generate synthetic data
# ---------------------------------------------------------------------------
rng = np.random.default_rng(seed=42)

n_group_a = 200  # "Group A" — higher approval rate (privileged)
n_group_b = 200  # "Group B" — lower approval rate (unprivileged)

# Ground truth: both groups have similar underlying creditworthiness
y_true_a = rng.binomial(1, p=0.70, size=n_group_a)
y_true_b = rng.binomial(1, p=0.68, size=n_group_b)

# Model predictions: biased — Group A has a higher predicted approval rate
y_pred_a = rng.binomial(1, p=0.72, size=n_group_a)
y_pred_b = rng.binomial(1, p=0.52, size=n_group_b)  # model is biased against Group B

# Combine
y_true = np.concatenate([y_true_a, y_true_b])
y_pred = np.concatenate([y_pred_a, y_pred_b])
groups = np.array(["Group A"] * n_group_a + ["Group B"] * n_group_b)

print("=" * 60)
print("Fairness Audit — Synthetic Loan Approval Data")
print("=" * 60)
print(f"Dataset: {len(groups)} samples, 2 groups")
print(f"  Group A: n={n_group_a}, predicted approval rate={y_pred_a.mean():.2%}")
print(f"  Group B: n={n_group_b}, predicted approval rate={y_pred_b.mean():.2%}")

# ---------------------------------------------------------------------------
# 2. Demographic Parity
# ---------------------------------------------------------------------------
print("\n--- Demographic Parity ---")
dp_result = demographic_parity(
    y_true=y_true,
    y_pred=y_pred,
    sensitive_feature=groups,
    threshold=0.8,  # four-fifths rule
)
print(dp_result.to_markdown())

# ---------------------------------------------------------------------------
# 3. Disparate Impact
# ---------------------------------------------------------------------------
print("\n--- Disparate Impact ---")
di_result = disparate_impact(
    y_pred=y_pred,
    sensitive_feature=groups,
)
print(di_result.to_markdown())

# ---------------------------------------------------------------------------
# 4. Summary
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("Audit Summary")
print("=" * 60)

checks = {
    "Demographic Parity": dp_result.passes,
    "Disparate Impact (4/5 rule)": di_result.four_fifths_rule,
}
all_pass = all(v for v in checks.values() if v is not None)
for name, passed in checks.items():
    status = "PASS" if passed else "FAIL"
    print(f"  {name:35s}: {status}")

print(f"\nOverall: {'ALL CHECKS PASSED' if all_pass else 'FAIRNESS CONCERNS DETECTED'}")
if not all_pass:
    print(
        "\nRecommendation: Review model training data and consider re-weighting,"
        " re-sampling, or post-processing calibration for Group B."
    )
