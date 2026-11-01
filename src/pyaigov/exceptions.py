"""Exception hierarchy for pyaigov."""


class PyAiGovError(Exception):
    """Base exception for all pyaigov errors."""


class ConfigError(PyAiGovError):
    """Raised when configuration is invalid or missing."""


class ValidationError(PyAiGovError):
    """Raised when input data fails governance validation."""


class IntegrationError(PyAiGovError):
    """Raised when an external integration call fails."""
