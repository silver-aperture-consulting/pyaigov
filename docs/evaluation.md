# Evaluation

`pyaigov.eval` provides text-quality metrics, a RAG evaluator, an LLM judge, and a benchmark harness — all using pure Python with no ML model downloads required for core metrics.

## Installation

```bash
pip install pyaigov
```

## Text metrics

```python
from pyaigov.eval import rouge_score, bleu_score, f1_score, compute_metrics

prediction = "Paris is the capital city of France."
reference  = "The capital of France is Paris."

print(rouge_score(prediction, reference))   # float
print(bleu_score(prediction, reference))    # float
print(f1_score(prediction, reference))      # float

# Compute several metrics at once
metrics = compute_metrics(prediction, reference, metrics=["rouge", "bleu", "f1"])
for name, result in metrics.items():
    print(f"{name}: {result.value:.4f}")
```

## EvalSuite

Collect test cases and run metrics across the entire dataset, getting averaged summary scores.

```python
from pyaigov.eval import EvalSuite

suite = EvalSuite(name="qa-v1")

suite.add_case(
    input="What is the capital of France?",
    expected="The capital of France is Paris.",
    actual="Paris is the capital city of France.",
)
suite.add_case(
    input="Who invented the telephone?",
    expected="Alexander Graham Bell invented the telephone.",
    actual="The telephone was invented by Alexander Graham Bell.",
)

report = suite.run(metrics=["rouge", "bleu", "f1"])
print(report.suite_name)      # "qa-v1"
print(report.summary)         # {"rouge": 0.62, "bleu": 0.18, "f1": 0.74}
print(len(report.results))    # 2 (per-case metric dicts)
```

### EvalReport fields

| Field | Description |
|---|---|
| `suite_name` | Name passed to `EvalSuite()` |
| `results` | List of per-case metric dicts |
| `summary` | Averaged metrics across all cases |

## RAG Evaluator

Evaluates RAG pipeline outputs using token-overlap heuristics (no LLM calls).

```python
from pyaigov.eval import RagEvaluator

evaluator = RagEvaluator()

result = evaluator.evaluate(
    question="What is photosynthesis?",
    answer="Plants convert sunlight and CO2 into glucose using chlorophyll.",
    contexts=[
        "Photosynthesis uses chlorophyll to capture light energy.",
        "Carbon dioxide is fixed into sugars during photosynthesis.",
        "Animals use cellular respiration, not photosynthesis.",
    ],
)

print(result.faithfulness)        # fraction of answer grounded in context
print(result.relevance)           # fraction of contexts relevant to question
print(result.context_precision)   # AP-style rank-aware precision
print(result.to_markdown())
```

### Metric definitions

| Metric | Definition |
|---|---|
| `faithfulness` | Fraction of answer sentences supported by at least one context chunk (token overlap > 50%) |
| `relevance` | Fraction of retrieved context chunks that are relevant to the question |
| `context_precision` | Average precision of relevant contexts that appear before the first irrelevant one |

## LLM Judge

Use an LLM-as-judge to score outputs for quality, relevance, or custom criteria.

```python
from pyaigov.eval import LlmJudge

# Requires an LLM client — see integrations docs
judge = LlmJudge(client=your_llm_client)
result = judge.score(
    question="What is the capital of France?",
    answer="Paris.",
    criteria="Correctness and completeness",
)
print(result.score, result.reasoning)
```

## Example

```bash
python examples/evaluate_rag.py
```

## Related

- [Safety](safety.md) — guard inputs before evaluation
- [Regulatory Mapping](regulatory-mapping.md) — NIST MEASURE-2.1, ISO 42001 §9.1
