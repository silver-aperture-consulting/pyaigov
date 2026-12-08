"""Configuration for pyaigov.

GovernanceConfig can be instantiated directly with keyword arguments
or loaded from environment variables via `GovernanceConfig.from_env()`.

Environment variables:
- PYAIGOV_STRICT  — "true"/"1"/"yes" to enable strict mode (default: false)
- PYAIGOV_THRESHOLD — float default threshold (default: 0.8)
- PYAIGOV_LOG_LEVEL — log level string (default: "INFO")
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from pyaigov.exceptions import ConfigError


@dataclass(frozen=True)
class GovernanceConfig:
    """Runtime configuration for pyaigov.

    This is a frozen dataclass — instances are immutable after creation.
    Use ``dataclasses.replace(config, strict_mode=True)`` to derive a
    modified copy.
    """

    strict_mode: bool = False
    default_threshold: float = 0.8
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> GovernanceConfig:
        """Create a GovernanceConfig by reading environment variables.

        Raises:
            ConfigError: if any env var value is invalid.
        """
        strict_raw = os.environ.get("PYAIGOV_STRICT", "false").lower().strip()
        strict_mode = strict_raw in {"true", "1", "yes"}

        threshold_raw = os.environ.get("PYAIGOV_THRESHOLD", "0.8").strip()
        try:
            default_threshold = float(threshold_raw)
        except ValueError as exc:
            raise ConfigError(f"PYAIGOV_THRESHOLD must be a float, got: {threshold_raw!r}") from exc

        log_level = os.environ.get("PYAIGOV_LOG_LEVEL", "INFO").strip().upper()

        return cls(
            strict_mode=strict_mode,
            default_threshold=default_threshold,
            log_level=log_level,
        )
