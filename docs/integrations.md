# Integrations

`pyaigov.integrations` provides drop-in wrappers for popular ML frameworks. Each integration is an optional extra — install only what you need.

## LangChain

Attach governance guardrails and cost tracking to any LangChain LLM chain.

```bash
pip install "pyaigov[langchain]"
```

```python
from langchain_openai import ChatOpenAI
from pyaigov.integrations.langchain import GovernanceCallback
from pyaigov.observe import CostTracker
from pyaigov.safety import GuardrailPipeline

# Create the callback
tracker = CostTracker()
callback = GovernanceCallback(
    guardrails=GuardrailPipeline.default(),
    cost_tracker=tracker,
    feature="my-app",
)

# Attach to any LangChain LLM
llm = ChatOpenAI(model="gpt-4o", callbacks=[callback])

# Safe prompts pass through; injections raise ValueError before the API call
response = llm.invoke("Summarise the quarterly earnings report.")

# After several calls, inspect costs
summary = tracker.summary()
print(f"Total cost: ${summary.total_cost:.4f}")
```

### GovernanceCallback behaviour

| Event | Action |
|---|---|
| `on_llm_start` | Runs `PromptGuard` and `GuardrailPipeline.check_input()` on each prompt. Raises `ValueError` if blocked or flagged. |
| `on_llm_end` | Records token usage in `CostTracker` if one was provided. |

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `guardrails` | `GuardrailPipeline.default()` | Pipeline to run on every prompt |
| `cost_tracker` | `None` | CostTracker to record token usage |
| `feature` | `"langchain"` | Label for cost attribution |

## OpenAI

Wrap the OpenAI client to add automatic PII scrubbing and cost tracking.

```bash
pip install "pyaigov[openai]"
```

```python
import openai
from pyaigov.integrations.openai import GovernedOpenAI
from pyaigov.observe import CostTracker

tracker = CostTracker()
client = GovernedOpenAI(
    client=openai.OpenAI(),
    cost_tracker=tracker,
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "What is 2+2?"}],
)
```

## Anthropic

```bash
pip install "pyaigov[anthropic]"
```

```python
import anthropic
from pyaigov.integrations.anthropic import GovernedAnthropic
from pyaigov.observe import CostTracker

tracker = CostTracker()
client = GovernedAnthropic(
    client=anthropic.Anthropic(),
    cost_tracker=tracker,
)
```

## HuggingFace

```bash
pip install "pyaigov[huggingface]"
```

```python
from pyaigov.integrations.huggingface import GovernedPipeline

pipeline = GovernedPipeline(
    task="text-generation",
    model="gpt2",
)
output = pipeline("Once upon a time")
```

## scikit-learn

```bash
pip install "pyaigov[sklearn]"
```

```python
from sklearn.ensemble import GradientBoostingClassifier
from pyaigov.integrations.sklearn import GovernedClassifier
from pyaigov.fairness import demographic_parity

clf = GovernedClassifier(
    estimator=GradientBoostingClassifier(),
    fairness_metric=demographic_parity,
    sensitive_feature=groups_train,
)
clf.fit(X_train, y_train)

# Fairness check runs automatically after fitting
print(clf.fairness_result_.passes)
```

## Example

```bash
python examples/langchain_governance.py
```

## Related

- [Safety](safety.md) — GuardrailPipeline and PromptGuard
- [Observability](observability.md) — CostTracker details
