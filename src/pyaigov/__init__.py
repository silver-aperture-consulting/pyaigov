"""pyaigov — Production-grade AI governance for Python."""

__version__ = "0.1.0"

from pyaigov.config import GovernanceConfig
from pyaigov.exceptions import (
    ConfigError,
    IntegrationError,
    PyAiGovError,
    ValidationError,
)
from pyaigov.types import (
    Flag,
    GovernanceResult,
    MetricResult,
    Severity,
)

__all__ = [
    "__version__",
    # types
    "Severity",
    "Flag",
    "GovernanceResult",
    "MetricResult",
    # config
    "GovernanceConfig",
    # exceptions
    "PyAiGovError",
    "ConfigError",
    "ValidationError",
    "IntegrationError",
]
