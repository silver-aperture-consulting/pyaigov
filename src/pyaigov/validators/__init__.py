"""Guardrails-style input/output validators for AI pipelines.

Composable, protocol-based validators that work post-hoc on any LLM output
with zero infrastructure requirements.  Validators are combined via
``ValidatorChain`` and can be loaded from configuration dicts or YAML files
via the registry.
"""

from pyaigov.validators.base import ValidationResult, Validator
from pyaigov.validators.chain import ValidatorChain
from pyaigov.validators.content import (
    LanguageValidator,
    RefusalDetector,
    TopicBoundaryValidator,
)
from pyaigov.validators.registry import (
    load_validators,
    register_validator,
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

__all__ = [
    # base
    "ValidationResult",
    "Validator",
    # chain
    "ValidatorChain",
    # structural
    "JsonSchemaValidator",
    "RequiredFieldsValidator",
    "LengthValidator",
    "FormatValidator",
    # content
    "TopicBoundaryValidator",
    "RefusalDetector",
    "LanguageValidator",
    # safety
    "ToxicityThresholdValidator",
    "OutputPIIValidator",
    "HarmfulContentValidator",
    # registry
    "load_validators",
    "register_validator",
]
