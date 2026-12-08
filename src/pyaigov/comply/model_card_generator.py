"""Model Card auto-generation from training artifacts.

Provides ``ModelCardGenerator`` with static methods to auto-populate
:class:`~pyaigov.comply.model_card.ModelCard` from scikit-learn models
or plain dictionaries.
"""

from __future__ import annotations

import logging
from typing import Any

from pyaigov.comply.model_card import ModelCard

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Import guards
# ---------------------------------------------------------------------------

try:
    from sklearn.metrics import (  # type: ignore[import-untyped]
        accuracy_score,
        f1_score,
        mean_absolute_error,
        mean_squared_error,
        precision_score,
        r2_score,
        recall_score,
    )

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False


def _require_sklearn() -> None:
    if not _HAS_SKLEARN:
        msg = (
            "scikit-learn is required for from_sklearn(). "
            "Install it with: pip install 'pyaigov[sklearn]'"
        )
        raise ImportError(msg)


# ---------------------------------------------------------------------------
# Known classifier / regressor names for auto-detection
# ---------------------------------------------------------------------------

_CLASSIFIER_NAMES: frozenset[str] = frozenset(
    {
        "LogisticRegression",
        "RandomForestClassifier",
        "GradientBoostingClassifier",
        "SVC",
        "DecisionTreeClassifier",
        "KNeighborsClassifier",
        "AdaBoostClassifier",
        "ExtraTreesClassifier",
        "BaggingClassifier",
        "SGDClassifier",
        "MLPClassifier",
        "GaussianNB",
        "MultinomialNB",
        "BernoulliNB",
        "XGBClassifier",
        "LGBMClassifier",
    }
)

_REGRESSOR_NAMES: frozenset[str] = frozenset(
    {
        "LinearRegression",
        "RandomForestRegressor",
        "GradientBoostingRegressor",
        "SVR",
        "DecisionTreeRegressor",
        "KNeighborsRegressor",
        "Ridge",
        "Lasso",
        "ElasticNet",
        "AdaBoostRegressor",
        "ExtraTreesRegressor",
        "BaggingRegressor",
        "SGDRegressor",
        "MLPRegressor",
        "XGBRegressor",
        "LGBMRegressor",
    }
)


def _is_classifier(model: Any) -> bool:
    """Detect whether *model* is a classifier (vs regressor)."""
    class_name = model.__class__.__name__
    if class_name in _CLASSIFIER_NAMES:
        return True
    if class_name in _REGRESSOR_NAMES:
        return False
    # Fallback: check for predict_proba (classifier heuristic)
    return hasattr(model, "predict_proba")


class ModelCardGenerator:
    """Auto-generates ModelCard instances from training artifacts.

    Each static method inspects a different artifact type and populates
    as many ModelCard fields as possible automatically.
    """

    @staticmethod
    def from_sklearn(
        model: Any,
        X_train: Any,
        y_train: Any,
        X_test: Any,
        y_test: Any,
        *,
        name: str = "",
        description: str = "",
        version: str = "",
        intended_use: str = "",
        limitations: str = "",
    ) -> ModelCard:
        """Generate a ModelCard from a fitted sklearn estimator.

        Parameters
        ----------
        model:
            A fitted scikit-learn estimator (duck-typed).
        X_train:
            Training features (numpy array or pandas DataFrame).
        y_train:
            Training labels (numpy array or pandas Series).
        X_test:
            Test features.
        y_test:
            Test labels.
        name:
            Model name override.
        description:
            Model description override.
        version:
            Model version string.
        intended_use:
            Intended use case description.
        limitations:
            Known limitations description.

        Returns
        -------
        ModelCard
            Populated model card with auto-extracted fields.

        Raises
        ------
        ImportError
            If scikit-learn is not installed.
        ValueError
            If training data is empty.
        RuntimeError
            If the model is not fitted.
        """
        _require_sklearn()

        # Validate inputs
        train_len = len(X_train) if hasattr(X_train, "__len__") else 0
        test_len = len(X_test) if hasattr(X_test, "__len__") else 0
        if train_len == 0:
            msg = "Training data (X_train) must not be empty."
            raise ValueError(msg)
        if test_len == 0:
            msg = "Test data (X_test) must not be empty."
            raise ValueError(msg)

        # Check if model is fitted
        try:
            model.predict(X_test[:1])
        except Exception as exc:  # noqa: BLE001 — model.predict can raise any sklearn exception on unfitted model
            msg = f"Model does not appear to be fitted: {exc}"
            raise RuntimeError(msg) from exc

        class_name = model.__class__.__name__
        model_name = name or class_name

        # Extract hyperparameters
        params: dict[str, Any] = {}
        if hasattr(model, "get_params"):
            params = model.get_params()

        # Extract feature names
        feature_names: list[str] = []
        if hasattr(X_train, "columns"):
            feature_names = list(X_train.columns)
        elif hasattr(X_train, "shape") and len(X_train.shape) > 1:
            feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

        # Compute metrics
        y_pred = model.predict(X_test)
        metrics: dict[str, float] = {}

        is_clf = _is_classifier(model)
        if is_clf:
            metrics["accuracy"] = float(accuracy_score(y_test, y_pred))
            # Use weighted average for multiclass
            metrics["precision"] = float(
                precision_score(y_test, y_pred, average="weighted", zero_division=0)
            )
            metrics["recall"] = float(
                recall_score(y_test, y_pred, average="weighted", zero_division=0)
            )
            metrics["f1"] = float(
                f1_score(y_test, y_pred, average="weighted", zero_division=0)
            )
        else:
            metrics["mse"] = float(mean_squared_error(y_test, y_pred))
            metrics["mae"] = float(mean_absolute_error(y_test, y_pred))
            metrics["r2"] = float(r2_score(y_test, y_pred))

        # Build training data description
        training_data_desc = (
            f"Training set size: {train_len} samples. "
            f"Test set size: {test_len} samples."
        )
        if feature_names:
            training_data_desc += f" Features: {', '.join(feature_names[:20])}"
            if len(feature_names) > 20:
                training_data_desc += f" (and {len(feature_names) - 20} more)"
            training_data_desc += "."

        # Build description
        task_type = "classification" if is_clf else "regression"
        model_desc = description or (
            f"{class_name} model for {task_type}. "
            f"Hyperparameters: {params}."
        )

        limitation_list: list[str] = []
        if limitations:
            limitation_list.append(limitations)

        return ModelCard(
            name=model_name,
            description=model_desc,
            version=version,
            metrics=metrics,
            limitations=limitation_list,
            intended_use=intended_use,
            training_data=training_data_desc,
            eval_data=f"Test set: {test_len} samples.",
        )

    @staticmethod
    def from_dict(
        training_info: dict[str, Any],
    ) -> ModelCard:
        """Generate a ModelCard from a plain dictionary.

        Parameters
        ----------
        training_info:
            Dictionary with any of the following keys:
            name, description, version, metrics, limitations,
            intended_use, out_of_scope, training_data, eval_data.
            Missing keys result in default (empty) values.

        Returns
        -------
        ModelCard
            Populated model card.
        """
        limitations_raw = training_info.get("limitations", [])
        if isinstance(limitations_raw, str):
            limitations_list = [limitations_raw] if limitations_raw else []
        else:
            limitations_list = list(limitations_raw)

        return ModelCard(
            name=training_info.get("name", "Unknown Model"),
            description=training_info.get("description", ""),
            version=training_info.get("version", ""),
            metrics=dict(training_info.get("metrics", {})),
            limitations=limitations_list,
            intended_use=training_info.get("intended_use", ""),
            out_of_scope=training_info.get("out_of_scope", ""),
            training_data=training_info.get("training_data", ""),
            eval_data=training_info.get("eval_data", ""),
        )
