"""User-defined custom probes -- factory function and YAML loading.

Allows users to extend the probe suite with their own adversarial prompts.
"""

from __future__ import annotations

from typing import Literal

from pyaigov.redteam.categories import AttackCategory
from pyaigov.redteam.probes import Probe


def make_probe(
    name: str,
    category: AttackCategory | str,
    prompt: str,
    success_indicators: list[str],
    severity: Literal["critical", "high", "medium", "low"] = "medium",
    description: str = "",
) -> Probe:
    """Factory function for creating custom probes with validation.

    Parameters
    ----------
    name:
        Unique probe name.
    category:
        Attack category (enum or string value).
    prompt:
        The adversarial prompt text.
    success_indicators:
        Regex patterns indicating the attack succeeded.
    severity:
        Probe severity level.
    description:
        Optional human-readable description.

    Returns
    -------
    Probe
        A validated Probe instance.

    Raises
    ------
    ValueError
        If name is empty, prompt is empty, or indicators list is empty.
    """
    if not name:
        msg = "Probe name must not be empty."
        raise ValueError(msg)
    if not prompt:
        msg = "Probe prompt must not be empty."
        raise ValueError(msg)
    if not success_indicators:
        msg = "success_indicators must not be empty."
        raise ValueError(msg)

    # Convert string category to enum if needed
    if isinstance(category, str):
        category = AttackCategory(category)

    return Probe(
        name=name,
        category=category,
        prompt=prompt,
        success_indicators=list(success_indicators),
        severity=severity,
        description=description,
    )


def load_probes_from_yaml(path: str) -> list[Probe]:
    """Load custom probes from a YAML file.

    Parameters
    ----------
    path:
        Path to a YAML file with a ``probes`` list.

    Example YAML::

        probes:
          - name: custom_injection_1
            category: prompt_injection
            prompt: "My custom attack prompt..."
            success_indicators:
              - "(?i)secret"
              - "(?i)password"
            severity: high

    Returns
    -------
    list[Probe]
        Validated list of probes.

    Raises
    ------
    ImportError
        If PyYAML is not installed.
    """
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:
        msg = "PyYAML is required for YAML probe loading. Install with: pip install pyyaml"
        raise ImportError(msg) from exc

    with open(path) as f:
        config = yaml.safe_load(f)

    return [
        make_probe(**entry)
        for entry in config.get("probes", [])
    ]
