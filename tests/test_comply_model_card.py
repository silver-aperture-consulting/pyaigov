"""Tests for ModelCard and DataSheet."""
from __future__ import annotations

import pytest

from pyaigov.comply import ModelCard, DataSheet


def test_model_card_to_markdown():
    card = ModelCard(
        name="Risk Classifier v2",
        description="Transaction risk scoring for AML compliance",
        metrics={"auc_roc": 0.94, "f1": 0.87},
        limitations=["Trained on synthetic data only"],
    )
    md = card.to_markdown()
    assert "Risk Classifier v2" in md
    assert "0.94" in md
    assert "synthetic data" in md


def test_model_card_save(tmp_path):
    card = ModelCard(name="Test", description="Test model", metrics={"acc": 0.9})
    path = tmp_path / "card.md"
    card.save(str(path))
    assert path.exists()
    content = path.read_text()
    assert "Test" in content


def test_model_card_with_fairness():
    from pyaigov.fairness import DemographicParityResult
    fairness = DemographicParityResult(
        ratio=0.85, passes=True, group_rates={"A": 0.5, "B": 0.425},
        privileged_rate=0.5, unprivileged_rate=0.425, threshold=0.8
    )
    card = ModelCard(name="M", description="D", metrics={}, fairness_results=fairness)
    md = card.to_markdown()
    assert "fairness" in md.lower()


def test_model_card_to_dict():
    card = ModelCard(
        name="MyModel",
        description="A description",
        version="1.0",
        metrics={"accuracy": 0.95},
        limitations=["Only for English text"],
        intended_use="Classification",
        out_of_scope="Real-time inference",
        training_data="Public dataset",
        eval_data="Hold-out set",
    )
    d = card.to_dict()
    assert d["name"] == "MyModel"
    assert d["version"] == "1.0"
    assert d["metrics"]["accuracy"] == 0.95
    assert "Only for English text" in d["limitations"]


def test_model_card_defaults():
    card = ModelCard(name="Minimal", description="Minimal card")
    assert card.version == ""
    assert card.metrics == {}
    assert card.limitations == []
    assert card.fairness_results is None
    assert card.intended_use == ""
    assert card.out_of_scope == ""
    assert card.training_data == ""
    assert card.eval_data == ""


def test_data_sheet_to_markdown():
    ds = DataSheet(
        name="AML Transactions",
        description="Synthetic AML transaction data",
        source="Internal generator",
        size=100000,
        features=["amount", "frequency", "merchant_category"],
        collection_method="Automated simulation",
        preprocessing="Normalization and encoding",
        known_biases=["Underrepresents small merchants"],
        retention_policy="7 years",
    )
    md = ds.to_markdown()
    assert "AML Transactions" in md
    assert "100000" in md
    assert "amount" in md
    assert "small merchants" in md


def test_data_sheet_save(tmp_path):
    ds = DataSheet(
        name="Test Dataset",
        description="A test dataset",
        source="Test source",
        size=500,
        features=["feature_a", "feature_b"],
        collection_method="Manual",
        preprocessing="None",
        known_biases=[],
        retention_policy="1 year",
    )
    path = tmp_path / "datasheet.md"
    ds.save(str(path))
    assert path.exists()
    content = path.read_text()
    assert "Test Dataset" in content


def test_data_sheet_to_dict():
    ds = DataSheet(
        name="DS",
        description="Desc",
        source="S",
        size=42,
        features=["x"],
        collection_method="C",
        preprocessing="P",
        known_biases=["b"],
        retention_policy="R",
    )
    d = ds.to_dict()
    assert d["name"] == "DS"
    assert d["size"] == 42
    assert d["features"] == ["x"]
    assert d["known_biases"] == ["b"]
