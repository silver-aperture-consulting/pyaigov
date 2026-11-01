"""pyaigov.integrations — optional adapters for popular AI frameworks.

Each submodule lazy-imports its third-party dependency and raises
``IntegrationError`` with install instructions when it is absent.

Do NOT import any submodule here — that would trigger dependency errors
for users who have not installed those optional extras.

Available submodules
--------------------
- ``pyaigov.integrations.langchain``   — GovernanceCallback (LangChain)
- ``pyaigov.integrations.openai``      — governed_openai / GovernedOpenAI
- ``pyaigov.integrations.anthropic``   — governed_anthropic / GovernedAnthropic
- ``pyaigov.integrations.huggingface`` — HuggingFace evaluation helpers
- ``pyaigov.integrations.sklearn``     — fairness audit for sklearn classifiers
"""

__all__ = [
    "langchain",
    "openai",
    "anthropic",
    "huggingface",
    "sklearn",
]
