# Observability

`pyaigov.observe` provides cost tracking, latency monitoring, distributional drift detection, and anomaly detection for AI pipelines.

## Installation

```bash
pip install pyaigov
```

## Cost Tracker

Track token usage and compute costs across LLM API calls. Includes built-in pricing for OpenAI, Anthropic, Google, and open-source models.

```python
from pyaigov.observe import CostTracker

tracker = CostTracker()   # uses built-in pricing

# Record a call
entry = tracker.track(
    model="gpt-4o",
    prompt_tokens=1_200,
    completion_tokens=350,
    feature="summarisation",
)
print(f"Cost: ${entry.cost:.6f}")   # → Cost: $0.006500

# Multiple calls
tracker.track("claude-3-5-sonnet-20241022", 2_800, 250, feature="rag-qa")
tracker.track("gpt-4o-mini", 150, 10, feature="classification")

# Aggregate summary
summary = tracker.summary()
print(f"Total: ${summary.total_cost:.4f}")
print(summary.by_model)    # dict: model → cost
print(summary.by_feature)  # dict: feature → cost
print(summary.to_markdown())

# Reset between experiments
tracker.reset()
```

### CostEntry fields

| Field | Description |
|---|---|
| `model` | Model name |
| `provider` | Inferred provider (openai, anthropic, google, open-source, unknown) |
| `prompt_tokens` | Input tokens |
| `completion_tokens` | Output tokens |
| `cost` | Cost in USD |
| `feature` | Label for cost attribution |
| `timestamp` | UTC datetime of the call |

### Supported models (built-in pricing)

OpenAI: `gpt-4o`, `gpt-4o-mini`, `gpt-4-turbo`, `gpt-4`, `gpt-3.5-turbo`
Anthropic: `claude-3-5-sonnet-20241022`, `claude-3-5-haiku-20241022`, `claude-3-opus-20240229`, `claude-3-haiku-20240307`
Google: `gemini-1.5-pro`, `gemini-1.5-flash`, `gemini-1.0-pro`
Open-source: `llama-3-70b`, `llama-3-8b`, `mixtral-8x7b`

Unknown models return `cost=0.0` without raising an error.

### Custom pricing

```python
tracker = CostTracker(pricing={
    "my-model": (0.001, 0.002),   # (prompt_per_1k, completion_per_1k) USD
})
```

## Latency Monitor

Track and analyse LLM call latency.

```python
from pyaigov.observe import LatencyMonitor
import time

monitor = LatencyMonitor()

# Use as a context manager
with monitor.measure(model="gpt-4o", feature="summarisation"):
    time.sleep(0.12)  # simulate API call

stats = monitor.stats()
print(stats.mean_ms, stats.p95_ms, stats.p99_ms)
```

## Drift Detector

Detect distributional shift between a reference dataset and new production data.

```python
import numpy as np
from pyaigov.observe import DriftDetector

reference = np.random.normal(0, 1, 1000)
detector = DriftDetector(reference=reference)

# Check new data for drift
new_data = np.random.normal(0.3, 1.2, 200)  # shifted distribution
result = detector.detect(new_data)
print(result.drift_detected)   # True
print(result.statistic)        # KL divergence or KS statistic
print(result.threshold)
print(result.to_markdown())
```

## Anomaly Detector

Detect point anomalies in a stream of numeric values (e.g. response times, error rates).

```python
import numpy as np
from pyaigov.observe import AnomalyDetector

detector = AnomalyDetector()
values = np.array([1.0, 1.1, 0.9, 1.2, 8.5, 1.0, 0.8])  # 8.5 is anomalous

result = detector.detect(values)
print(result.anomalies)         # indices of anomalous points
print(result.anomaly_scores)    # score per value
```

## Example

```bash
python examples/cost_tracking.py
```

## Related

- [Integrations](integrations.md) — automatic cost tracking via LangChain/OpenAI callbacks
- [Regulatory Mapping](regulatory-mapping.md) — NIST MANAGE, ISO 42001 §9.1
