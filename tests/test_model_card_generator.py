"""Tests for Model Card auto-generation.

Covers from_sklearn with mock models, from_dict with complete/partial info,
and graceful degradation without sklearn.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pyaigov.comply.model_card import ModelCard
from pyaigov.comply.model_card_generator import ModelCardGenerator

# ---------------------------------------------------------------------------
# Mock sklearn model helpers
# ---------------------------------------------------------------------------


def _make_mock_classifier(
    class_name: str = "LogisticRegression",
    predictions: Any = None,
) -> MagicMock:
    """Create a mock sklearn classifier."""
    model = MagicMock(spec=["predict", "get_params", "predict_proba", "__class__"])
    model.__class__ = type(class_name, (), {})
    model.__class__.__name__ = class_name
    model.get_params.return_value = {"C": 1.0, "max_iter": 100}
    if predictions is not None:
        model.predict.return_value = np.array(predictions)
    else:
        model.predict.return_value = np.array([0, 1, 1, 0, 1])
    return model


def _make_mock_regressor(
    class_name: str = "LinearRegression",
    predictions: Any = None,
) -> MagicMock:
    """Create a mock sklearn regressor."""
    model = MagicMock(spec=["predict", "get_params", "__class__"])
    model.__class__ = type(class_name, (), {})
    model.__class__.__name__ = class_name
    model.get_params.return_value = {"fit_intercept": True}
    if predictions is not None:
        model.predict.return_value = np.array(predictions)
    else:
        model.predict.return_value = np.array([1.1, 2.3, 3.0, 4.2, 5.1])
    return model


# ---------------------------------------------------------------------------
# Tests: from_sklearn
# ---------------------------------------------------------------------------


class TestFromSklearn:
    """Test ModelCardGenerator.from_sklearn with mock models."""

    def test_classifier_produces_classification_metrics(self) -> None:
        model = _make_mock_classifier(predictions=[0, 1, 1, 0, 1])
        X_train = np.random.rand(100, 4)
        y_train = np.random.randint(0, 2, 100)
        X_test = np.random.rand(5, 4)
        y_test = np.array([0, 1, 1, 0, 1])

        card = ModelCardGenerator.from_sklearn(
            model, X_train, y_train, X_test, y_test
        )

        assert isinstance(card, ModelCard)
        assert card.name == "LogisticRegression"
        assert "accuracy" in card.metrics
        assert "precision" in card.metrics
        assert "recall" in card.metrics
        assert "f1" in card.metrics
        assert card.metrics["accuracy"] == pytest.approx(1.0, abs=1e-6)

    def test_regressor_produces_regression_metrics(self) -> None:
        model = _make_mock_regressor(predictions=[1.0, 2.0, 3.0, 4.0, 5.0])
        X_train = np.random.rand(100, 3)
        y_train = np.random.rand(100)
        X_test = np.random.rand(5, 3)
        y_test = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        card = ModelCardGenerator.from_sklearn(
            model, X_train, y_train, X_test, y_test
        )

        assert "mse" in card.metrics
        assert "mae" in card.metrics
        assert "r2" in card.metrics
        assert card.metrics["mse"] == pytest.approx(0.0, abs=1e-6)
        assert card.metrics["r2"] == pytest.approx(1.0, abs=1e-6)

    def test_dataframe_input_extracts_feature_names(self) -> None:
        model = _make_mock_classifier(predictions=[0, 1, 1])

        # Mock pandas DataFrame
        df_train = MagicMock()
        df_train.columns = ["age", "income", "score"]
        df_train.__len__ = lambda self: 50
        df_train.shape = (50, 3)

        df_test = MagicMock()
        df_test.columns = ["age", "income", "score"]
        df_test.__len__ = lambda self: 3
        df_test.__getitem__ = lambda self, key: np.random.rand(1, 3)
        df_test.shape = (3, 3)

        y_train = np.random.randint(0, 2, 50)
        y_test = np.array([0, 1, 1])

        card = ModelCardGenerator.from_sklearn(
            model, df_train, y_train, df_test, y_test
        )

        assert "age" in card.training_data
        assert "income" in card.training_data
        assert "score" in card.training_data

    def test_numpy_input_uses_generic_feature_names(self) -> None:
        model = _make_mock_classifier(predictions=[0, 1])
        X_train = np.random.rand(50, 3)
        y_train = np.random.randint(0, 2, 50)
        X_test = np.random.rand(2, 3)
        y_test = np.array([0, 1])

        card = ModelCardGenerator.from_sklearn(
            model, X_train, y_train, X_test, y_test
        )

        assert "feature_0" in card.training_data
        assert "feature_1" in card.training_data

    def test_custom_metadata_kwargs(self) -> None:
        model = _make_mock_classifier(predictions=[1])
        X_train = np.random.rand(10, 2)
        y_train = np.random.randint(0, 2, 10)
        X_test = np.random.rand(1, 2)
        y_test = np.array([1])

        card = ModelCardGenerator.from_sklearn(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            name="My Custom Model",
            version="1.2.3",
            intended_use="Fraud detection",
            limitations="Only works on US data",
        )

        assert card.name == "My Custom Model"
        assert card.version == "1.2.3"
        assert card.intended_use == "Fraud detection"
        assert "Only works on US data" in card.limitations

    def test_empty_training_data_raises(self) -> None:
        model = _make_mock_classifier()
        X_train = np.array([]).reshape(0, 2)
        y_train = np.array([])
        X_test = np.random.rand(5, 2)
        y_test = np.array([0, 1, 0, 1, 0])

        with pytest.raises(ValueError, match="Training data"):
            ModelCardGenerator.from_sklearn(
                model, X_train, y_train, X_test, y_test
            )

    def test_empty_test_data_raises(self) -> None:
        model = _make_mock_classifier()
        X_train = np.random.rand(10, 2)
        y_train = np.random.randint(0, 2, 10)
        X_test = np.array([]).reshape(0, 2)
        y_test = np.array([])

        with pytest.raises(ValueError, match="Test data"):
            ModelCardGenerator.from_sklearn(
                model, X_train, y_train, X_test, y_test
            )

    def test_unfitted_model_raises_runtime_error(self) -> None:
        model = MagicMock(spec=["predict", "get_params", "__class__"])
        model.__class__.__name__ = "LogisticRegression"
        model.predict.side_effect = RuntimeError("Not fitted")

        X_train = np.random.rand(10, 2)
        y_train = np.random.randint(0, 2, 10)
        X_test = np.random.rand(5, 2)
        y_test = np.array([0, 1, 0, 1, 0])

        with pytest.raises(RuntimeError, match="fitted"):
            ModelCardGenerator.from_sklearn(
                model, X_train, y_train, X_test, y_test
            )

    def test_description_auto_generated(self) -> None:
        model = _make_mock_classifier(predictions=[0, 1])
        X_train = np.random.rand(20, 2)
        y_train = np.random.randint(0, 2, 20)
        X_test = np.random.rand(2, 2)
        y_test = np.array([0, 1])

        card = ModelCardGenerator.from_sklearn(
            model, X_train, y_train, X_test, y_test
        )

        assert "LogisticRegression" in card.description
        assert "classification" in card.description


# ---------------------------------------------------------------------------
# Tests: from_dict
# ---------------------------------------------------------------------------


class TestFromDict:
    """Test ModelCardGenerator.from_dict."""

    def test_complete_dict_populates_all_fields(self) -> None:
        info = {
            "name": "My Model",
            "description": "A test model",
            "version": "2.0",
            "metrics": {"accuracy": 0.95, "f1": 0.93},
            "limitations": ["English only", "Requires GPU"],
            "intended_use": "Text classification",
            "out_of_scope": "Medical advice",
            "training_data": "IMDB reviews",
            "eval_data": "SST-2 test split",
        }
        card = ModelCardGenerator.from_dict(info)
        assert card.name == "My Model"
        assert card.description == "A test model"
        assert card.version == "2.0"
        assert card.metrics["accuracy"] == pytest.approx(0.95)
        assert len(card.limitations) == 2
        assert card.intended_use == "Text classification"
        assert card.out_of_scope == "Medical advice"

    def test_partial_dict_uses_defaults(self) -> None:
        info = {"name": "Sparse Model"}
        card = ModelCardGenerator.from_dict(info)
        assert card.name == "Sparse Model"
        assert card.description == ""
        assert card.version == ""
        assert card.metrics == {}
        assert card.limitations == []

    def test_empty_dict_uses_all_defaults(self) -> None:
        card = ModelCardGenerator.from_dict({})
        assert card.name == "Unknown Model"
        assert card.description == ""

    def test_limitations_as_string(self) -> None:
        info = {"name": "M", "limitations": "Only works on English text"}
        card = ModelCardGenerator.from_dict(info)
        assert card.limitations == ["Only works on English text"]

    def test_limitations_as_empty_string(self) -> None:
        info = {"name": "M", "limitations": ""}
        card = ModelCardGenerator.from_dict(info)
        assert card.limitations == []

    def test_to_dict_roundtrip(self) -> None:
        info = {
            "name": "RoundTrip",
            "metrics": {"acc": 0.9},
            "limitations": ["limit1"],
        }
        card = ModelCardGenerator.from_dict(info)
        d = card.to_dict()
        assert d["name"] == "RoundTrip"
        assert d["metrics"]["acc"] == pytest.approx(0.9)


# ---------------------------------------------------------------------------
# Tests: sklearn import guard
# ---------------------------------------------------------------------------


class TestSklearnImportGuard:
    """Test graceful degradation without sklearn."""

    def test_import_error_without_sklearn(self) -> None:
        with patch(
            "pyaigov.comply.model_card_generator._HAS_SKLEARN", False
        ), pytest.raises(ImportError, match="scikit-learn"):
            ModelCardGenerator.from_sklearn(
                model=MagicMock(),
                X_train=np.random.rand(10, 2),
                y_train=np.random.randint(0, 2, 10),
                X_test=np.random.rand(5, 2),
                y_test=np.array([0, 1, 0, 1, 0]),
            )
