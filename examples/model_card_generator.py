"""model_card_generator.py — Build and save a model card.

Demonstrates building a fully populated ModelCard and saving it as a
Markdown file.  No API keys required.
"""
import os
import tempfile
from pyaigov.comply import ModelCard
from pyaigov.fairness import demographic_parity
import numpy as np

# ---------------------------------------------------------------------------
# 1. Run a quick fairness evaluation to embed in the card
# ---------------------------------------------------------------------------
rng = np.random.default_rng(seed=0)
y_true = np.concatenate([rng.binomial(1, 0.7, 300), rng.binomial(1, 0.68, 300)])
y_pred = np.concatenate([rng.binomial(1, 0.71, 300), rng.binomial(1, 0.60, 300)])
groups = np.array(["Group A"] * 300 + ["Group B"] * 300)
fairness = demographic_parity(y_true, y_pred, groups)

# ---------------------------------------------------------------------------
# 2. Build the ModelCard
# ---------------------------------------------------------------------------
card = ModelCard(
    name="LoanApprovalClassifier",
    description=(
        "A binary gradient-boosted classifier trained to predict loan "
        "approval for consumer credit applications. Intended for use by "
        "trained underwriting staff as a decision-support tool."
    ),
    version="2.1.0",
    metrics={
        "accuracy": 0.913,
        "f1_score": 0.887,
        "precision": 0.901,
        "recall": 0.874,
        "roc_auc": 0.954,
    },
    limitations=[
        "Trained on US applicants only; performance on non-US data is unknown.",
        "Does not account for macroeconomic regime shifts after 2023-Q4.",
        "Requires manual review for edge cases with credit score < 500.",
        "Should not be used as the sole basis for rejection without human review.",
    ],
    fairness_results=fairness,
    intended_use=(
        "Internal loan-approval decision support for trained underwriting staff. "
        "Outputs are advisory; all decisions require human sign-off."
    ),
    out_of_scope=(
        "Automated decisions without human review, non-consumer lending, "
        "jurisdictions outside the United States, credit limits above $500k."
    ),
    training_data=(
        "350,000 anonymised consumer loan applications from 2018–2023. "
        "PII removed via pyaigov.safety.PiiScrubber before training. "
        "Data sheet available at docs/datasheet.md."
    ),
    eval_data=(
        "30,000 held-out applications from 2023-Q1 to 2023-Q4, "
        "stratified by income decile and geographic region."
    ),
)

# ---------------------------------------------------------------------------
# 3. Print a preview
# ---------------------------------------------------------------------------
md = card.to_markdown()
print("=" * 60)
print("Model Card Preview (first 1000 chars)")
print("=" * 60)
print(md[:1000])
print("... [truncated] ...")

# ---------------------------------------------------------------------------
# 4. Save to a temp file (or a real path in production)
# ---------------------------------------------------------------------------
output_path = os.path.join(tempfile.gettempdir(), "loan_approval_model_card.md")
card.save(output_path)
print(f"\nModel card saved to: {output_path}")

# Also show the dict representation summary
d = card.to_dict()
print(f"\nDict keys: {list(d.keys())}")
print(f"Metrics: {d['metrics']}")
print(f"Fairness ratio: {d['fairness_results']['ratio']:.4f}")
