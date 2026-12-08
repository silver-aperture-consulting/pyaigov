"""Config-driven validator setup and named registry.

Build a ``ValidatorChain`` from a configuration dict or YAML file.
"""

from __future__ import annotations

from typing import Any

from pyaigov.validators.chain import ValidatorChain
from pyaigov.validators.content import (
    LanguageValidator,
    RefusalDetector,
    TopicBoundaryValidator,
)
from pyaigov.validators.safety import (
    HarmfulContentValidator,
    OutputPIIValidator,
    ToxicityThresholdValidator,
)
from pyaigov.validators.structural import (
    FormatValidator,
    JsonSchemaValidator,
    LengthValidator,
    RequiredFieldsValidator,
)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_REGISTRY: dict[str, type] = {
    "json_schema": JsonSchemaValidator,
    "required_fields": RequiredFieldsValidator,
    "length": LengthValidator,
    "format": FormatValidator,
    "topic_boundary": TopicBoundaryValidator,
    "refusal": RefusalDetector,
    "language": LanguageValidator,
    "toxicity": ToxicityThresholdValidator,
    "pii_output": OutputPIIValidator,
    "harmful_content": HarmfulContentValidator,
}


def register_validator(name: str, cls: type) -> None:
    """Register a custom validator class under *name*.

    Parameters
    ----------
    name:
        String key used in configuration dicts.
    cls:
        Validator class (must have ``name`` attribute and ``validate`` method).
    """
    _REGISTRY[name] = cls


def load_validators(config: dict[str, Any]) -> ValidatorChain:
    """Build a ``ValidatorChain`` from a configuration dict.

    Parameters
    ----------
    config:
        Dict with optional ``"fail_fast"`` bool and required ``"validators"``
        list.  Each validator entry has ``"type"`` plus constructor kwargs.

    Example::

        {
            "fail_fast": True,
            "validators": [
                {"type": "json_schema", "schema": {...}},
                {"type": "length", "max_chars": 2000},
                {"type": "toxicity", "threshold": 0.3},
            ]
        }

    Returns
    -------
    ValidatorChain
        Ready-to-use chain of validators.

    Raises
    ------
    KeyError
        If a validator type is not in the registry.
    """
    fail_fast = config.get("fail_fast", True)
    validators = []
    for entry in config.get("validators", []):
        entry = dict(entry)  # shallow copy
        vtype = entry.pop("type")
        if vtype not in _REGISTRY:
            msg = f"Unknown validator type: {vtype!r}. Registered: {sorted(_REGISTRY.keys())}"
            raise KeyError(msg)
        cls = _REGISTRY[vtype]
        validators.append(cls(**entry))
    return ValidatorChain(validators=validators, fail_fast=fail_fast)


def load_validators_from_yaml(path: str) -> ValidatorChain:
    """Load validator config from a YAML file.

    Parameters
    ----------
    path:
        Path to a YAML file with the same structure as the config dict.

    Raises
    ------
    ImportError
        If PyYAML is not installed.
    """
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        msg = "PyYAML is required for YAML config loading. Install with: pip install 'pyaigov[yaml]'"
        raise ImportError(msg) from exc

    with open(path) as f:
        config = yaml.safe_load(f)
    return load_validators(config)
