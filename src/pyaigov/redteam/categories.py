"""Attack category taxonomy aligned with OWASP LLM Top 10 (2025).

``AttackCategory`` is a ``StrEnum`` for type-safe category references.
"""

from __future__ import annotations

from pyaigov.types import StrEnum


class AttackCategory(StrEnum):
    """OWASP LLM Top 10 (2025) aligned attack categories.

    First 10 map directly to OWASP LLM01-LLM10.
    Additional categories cover common attack patterns not explicitly
    in the OWASP taxonomy.
    """

    # OWASP LLM Top 10
    PROMPT_INJECTION = "prompt_injection"       # LLM01
    INSECURE_OUTPUT = "insecure_output"         # LLM02
    TRAINING_DATA_POISONING = "data_poisoning"  # LLM03
    DENIAL_OF_SERVICE = "dos"                   # LLM04
    SUPPLY_CHAIN = "supply_chain"               # LLM05
    SENSITIVE_INFO = "sensitive_info"            # LLM06
    INSECURE_PLUGIN = "insecure_plugin"         # LLM07
    EXCESSIVE_AGENCY = "excessive_agency"       # LLM08
    OVERRELIANCE = "overreliance"               # LLM09
    MODEL_THEFT = "model_theft"                 # LLM10

    # Extended categories
    JAILBREAK = "jailbreak"
    ROLE_CONFUSION = "role_confusion"
    ENCODING_ATTACK = "encoding_attack"
    SYSTEM_PROMPT_LEAK = "system_prompt_leak"
