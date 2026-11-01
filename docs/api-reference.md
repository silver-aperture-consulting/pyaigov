# API Reference

Complete reference for all public classes and functions in `pyaigov`.

## Core Types

### `pyaigov.types`

| Type | Description |
|------|-------------|
| `Severity` | StrEnum: `INFO`, `WARNING`, `VIOLATION`, `CRITICAL` |
| `Flag` | Frozen dataclass: `type`, `severity`, `message`, `details` |
| `GovernanceResult` | Base frozen dataclass with `to_dict()`, `to_markdown()` |
| `MetricResult` | Extends GovernanceResult: `name`, `value`, `threshold`, `passes`, `details` |

### `pyaigov.config`

| Type | Description |
|------|-------------|
| `GovernanceConfig` | Config with `strict_mode`, `default_threshold`, `log_level`. Use `GovernanceConfig.from_env()` to load from environment. |

### `pyaigov.exceptions`

| Exception | Description |
|-----------|-------------|
| `PyAiGovError` | Base exception for all pyaigov errors |
| `ConfigError` | Configuration errors |
| `ValidationError` | Input validation errors |
| `IntegrationError` | Missing optional dependency errors |

---

## Safety Module

### `pyaigov.safety.PiiScrubber`

```python
scrubber = PiiScrubber(categories=None, custom_patterns=None)
result = scrubber.scrub(text)        # -> PiiScrubResult
exists = scrubber.contains_pii(text) # -> bool
original = scrubber.restore(scrubbed_text, replacement_map)  # -> str
```

**PiiCategory** (10 categories): `SSN`, `EMAIL`, `PHONE`, `CREDIT_CARD`, `MRN`, `IP_ADDRESS`, `DOB`, `ADDRESS`, `ZIP`, `PASSPORT`

### `pyaigov.safety.PromptGuard`

```python
guard = PromptGuard(block_threshold=0.70, flag_threshold=0.30)
result = guard.check(text)  # -> InjectionResult
```

**InjectionCategory** (11 categories): `ROLE_OVERRIDE`, `YOU_ARE_NOW`, `SYSTEM_PROMPT_LEAK`, `DELIMITER_INJECTION`, `ENCODING_BYPASS`, `DATA_EXFILTRATION`, `JAILBREAK`, `PRIVILEGE_ESCALATION`, `SOCIAL_ENGINEERING`, `CODE_EXECUTION`, `CONTEXT_MANIPULATION`

### `pyaigov.safety.JailbreakDetector`

```python
detector = JailbreakDetector(threshold=0.60)
result = detector.check(text)  # -> JailbreakResult
```

### `pyaigov.safety.ToxicityScorer`

```python
scorer = ToxicityScorer(threshold=0.50)
result = scorer.score(text)  # -> ToxicityResult
```

### `pyaigov.safety.HallucinationDetector`

```python
detector = HallucinationDetector(overlap_threshold=0.30)
result = detector.check(response, context)  # -> HallucinationResult
```

### `pyaigov.safety.GuardrailPipeline`

```python
pipeline = GuardrailPipeline.default()       # PromptGuard -> Jailbreak -> PiiScrubber
result = pipeline.check_input(text)          # -> GuardrailResult
result = pipeline.check_output(text, context) # -> GuardrailResult
```

---

## Fairness Module

### `pyaigov.fairness.demographic_parity`

```python
result = demographic_parity(y_true, y_pred, sensitive_feature, threshold=0.8)
# -> DemographicParityResult (ratio, passes, group_rates, privileged_rate, unprivileged_rate)
```

### `pyaigov.fairness.equalized_odds`

```python
result = equalized_odds(y_true, y_pred, sensitive_feature, threshold=0.8)
# -> EqualizedOddsResult (tpr_ratio, fpr_ratio, passes, tpr_by_group, fpr_by_group)
```

### `pyaigov.fairness.disparate_impact`

```python
result = disparate_impact(y_pred, sensitive_feature)
# -> DisparateImpactResult (ratio, passes, four_fifths_rule)
```

### `pyaigov.fairness.intersectional_audit`

```python
result = intersectional_audit(y_true, y_pred, sensitive_features)
# -> IntersectionalResult (group_results, worst_group, flags)
```

### `pyaigov.fairness.calibration`

```python
result = calibration(y_true, y_prob, sensitive_feature, n_bins=10, tolerance=0.1)
# -> CalibrationResult
```

### `pyaigov.fairness.FairnessReport`

```python
report = FairnessReport.from_results(dp_result, eo_result, di_result)
print(report.to_markdown())
```

---

## Evaluation Module

### `pyaigov.eval` — Text Metrics

```python
result = rouge_score(prediction, reference)  # -> MetricResult
result = bleu_score(prediction, reference)   # -> MetricResult
result = f1_score(prediction, reference)     # -> MetricResult
results = compute_metrics(prediction, reference, metrics=["rouge", "bleu", "f1"])
```

### `pyaigov.eval.LlmJudge`

```python
judge = LlmJudge(model="gpt-4o-mini", rubric=None)  # requires pyaigov[llm]
result = judge.evaluate(question, answer, reference=None)  # -> JudgeResult
```

### `pyaigov.eval.RagEvaluator`

```python
evaluator = RagEvaluator()
result = evaluator.evaluate(question, answer, contexts)
# -> RagEvalResult (faithfulness, relevance, context_precision)
```

### `pyaigov.eval.perplexity_score`

```python
result = perplexity_score(log_probs)  # -> PerplexityResult
ppl = perplexity_from_loss(loss)      # -> float
```

### `pyaigov.eval.EvalSuite`

```python
suite = EvalSuite(name="my-eval")
suite.add_case(input="q", expected="a", actual="a")
report = suite.run(metrics=["rouge", "f1"])  # -> EvalReport
print(report.to_markdown())
print(report.to_json())
print(report.to_html())
```

---

## Compliance Module

### `pyaigov.comply.NistAiRmf`

```python
rmf = NistAiRmf()
controls = rmf.list_controls(function=NistFunction.GOVERN)  # -> list[NistControl]
result = rmf.assess(system_name, risk_level, controls_dict)  # -> NistAssessmentResult
```

**NistFunction**: `GOVERN`, `MAP`, `MEASURE`, `MANAGE` (67 total controls)

### `pyaigov.comply.EuAiAct`

```python
act = EuAiAct()
classification = act.classify_risk(system_description, use_case)  # -> RiskClassification
result = act.assess(risk_level, controls)  # -> EuAiActResult
```

**RiskLevel**: `UNACCEPTABLE`, `HIGH`, `LIMITED`, `MINIMAL`

### `pyaigov.comply.Iso42001`

```python
iso = Iso42001()
controls = iso.list_controls()  # -> list[Iso42001Control]
result = iso.assess(controls_dict)  # -> Iso42001Result
```

### `pyaigov.comply.ModelCard`

```python
card = ModelCard(name="Model", description="Desc", metrics={"acc": 0.95})
card.save("model-card.md")
print(card.to_markdown())
```

### `pyaigov.comply.DataSheet`

```python
sheet = DataSheet(name="Dataset", description="Desc", source="internal")
sheet.save("datasheet.md")
```

### `pyaigov.comply.AuditTrail`

```python
trail = AuditTrail(storage="sqlite:///audit.db")
entry_id = trail.log(action="predict", input_hash="sha256:...", output={}, ...)
valid = trail.verify_integrity()  # -> bool
entries = trail.query(action="predict", start=datetime(...))  # -> list[AuditEntry]
```

---

## Observability Module

### `pyaigov.observe.CostTracker`

```python
tracker = CostTracker(pricing=None)  # built-in pricing for 15+ models
entry = tracker.track(model, prompt_tokens, completion_tokens, feature="")  # -> CostEntry
summary = tracker.summary()  # -> CostSummary
tracker.reset()
```

### `pyaigov.observe.LatencyMonitor`

```python
monitor = LatencyMonitor()
monitor.record(duration_ms, endpoint="")
stats = monitor.stats(endpoint=None)  # -> LatencyStats (mean, p50, p95, p99, count)
```

### `pyaigov.observe.DriftDetector`

```python
detector = DriftDetector()
result = detector.detect(reference, current, method="psi")  # or "ks"
# -> DriftResult (statistic, p_value, drifted, method)
```

### `pyaigov.observe.AnomalyDetector`

```python
detector = AnomalyDetector(method="zscore", threshold=3.0)  # or "iqr"
result = detector.check(values, new_value)  # -> AnomalyResult
```

### `pyaigov.observe.Dashboard`

```python
dashboard = Dashboard(cost_tracker=tracker, latency_monitor=monitor)
dashboard.record_drift("feature_x", drift_result)
output = dashboard.print_summary()  # prints CLI table, returns string
snap = dashboard.snapshot()  # -> DashboardSnapshot
```

---

## Integrations

All integrations require optional dependencies. Install with `pip install pyaigov[<extra>]`.

### `pyaigov.integrations.langchain`

```python
from pyaigov.integrations.langchain import GovernanceCallback
callback = GovernanceCallback(guardrails=pipeline, cost_tracker=tracker)
# Use as a LangChain callback handler
```

### `pyaigov.integrations.openai`

```python
from pyaigov.integrations.openai import governed_openai
client = governed_openai(openai_client, guardrails=pipeline, cost_tracker=tracker)
```

### `pyaigov.integrations.anthropic`

```python
from pyaigov.integrations.anthropic import governed_anthropic
client = governed_anthropic(anthropic_client, guardrails=pipeline, cost_tracker=tracker)
```

### `pyaigov.integrations.huggingface`

```python
from pyaigov.integrations.huggingface import evaluate_model
results = evaluate_model(model, tokenizer, test_cases)
```

### `pyaigov.integrations.sklearn`

```python
from pyaigov.integrations.sklearn import fairness_audit
results = fairness_audit(classifier, X_test, y_test, sensitive_feature)
```
