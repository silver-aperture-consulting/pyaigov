# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] — 2026-11-01

Initial release of `pyaigov`.

### Added

#### Core

- `pyaigov.config.GovernanceConfig` — centralised configuration with environment-variable overrides
- `pyaigov.types` — shared types: `Severity`, `Flag`, `GovernanceResult`, `MetricResult`
- `pyaigov.exceptions` — `PyAiGovError`, `ConfigError`, `ValidationError`, `IntegrationError`

#### Safety (`pyaigov.safety`)

- `PiiScrubber` — detects and redacts 10 PII categories (SSN, EMAIL, PHONE, CREDIT_CARD, MRN, IP_ADDRESS, DOB, ADDRESS, ZIP, PASSPORT) using stdlib `re`; supports custom patterns and value restoration
- `PromptGuard` — detects prompt injection attacks using 15 weighted regex patterns across 11 attack categories; configurable block/flag thresholds
- `JailbreakDetector` — identifies jailbreak attempts using role-override and restriction-bypass patterns
- `ToxicityScorer` — scores text toxicity with configurable threshold
- `HallucinationDetector` — detects factual inconsistencies between a claim and a reference context
- `GuardrailPipeline` — composable pipeline combining PII scrubber, prompt guard, jailbreak detector, and toxicity scorer; `GuardrailPipeline.default()` factory

#### Fairness (`pyaigov.fairness`)

- `demographic_parity` — computes min/max group positive prediction rate ratio with four-fifths rule support
- `equalized_odds` — measures TPR and FPR parity across groups
- `disparate_impact` — selection-rate ratio with explicit four-fifths rule flag
- `calibration` — per-group probability calibration assessment
- `intersectional_audit` — fairness audit at intersections of multiple sensitive attributes
- `FairnessReport` — aggregates multiple fairness results into a single report

#### Evaluation (`pyaigov.eval`)

- `rouge_score` — ROUGE-L recall-based text overlap
- `bleu_score` — BLEU n-gram precision
- `f1_score` — token-level F1
- `compute_metrics` — compute multiple metrics in one call
- `EvalSuite` — named collection of test cases with `run()` producing aggregated `EvalReport`
- `RagEvaluator` — evaluates RAG pipelines on faithfulness, relevance, and context precision using pure-Python token overlap
- `LlmJudge` — LLM-as-judge scoring with configurable criteria
- `EvalReport` — structured evaluation report with per-case and summary metrics

#### Compliance (`pyaigov.comply`)

- `NistAiRmf` — enumerates all 67 NIST AI RMF 1.0 controls; `assess()` produces gap analysis and coverage metrics
- `EuAiAct` — EU AI Act risk classification and article-level assessment
- `Iso42001` — ISO/IEC 42001:2023 clause assessment with coverage metrics
- `ModelCard` — structured model card with metrics, limitations, fairness results; `save()` exports Markdown
- `DataSheet` — dataset documentation following Gebru et al. format; `save()` exports Markdown
- `AuditTrail` — immutable, append-only audit log with SHA-256 hash chain-based tamper detection

#### Observability (`pyaigov.observe`)

- `CostTracker` — tracks LLM token usage with built-in pricing for OpenAI, Anthropic, Google, and open-source models; per-model and per-feature cost attribution
- `LatencyMonitor` — records call latency with p50/p95/p99 statistics
- `DriftDetector` — detects distributional shift between reference and production data using KL divergence / KS test
- `AnomalyDetector` — detects point anomalies in numeric streams using z-score / IQR methods

#### Integrations (`pyaigov.integrations`)

- `langchain.GovernanceCallback` — LangChain `BaseCallbackHandler` that enforces guardrails on `on_llm_start` and tracks costs on `on_llm_end`
- `openai.GovernedOpenAI` — OpenAI client wrapper with PII scrubbing and cost tracking
- `anthropic.GovernedAnthropic` — Anthropic client wrapper with PII scrubbing and cost tracking
- `huggingface.evaluate_model` — HuggingFace model evaluation with guardrails and cost tracking
- `sklearn.fairness_audit` — scikit-learn classifier fairness audit with disparate impact analysis

#### Documentation & Examples

- Full `README.md` with badges, Quick Start, feature table, regulatory mapping, and installation instructions
- MkDocs Material documentation site (`docs/`)
- 8 runnable example scripts in `examples/`
- `CONTRIBUTING.md` — dev setup, tests, lint, type check, PR process
- `CHANGELOG.md` — this file

---

[0.1.0]: https://github.com/silver-aperture-consulting/pyaigov/releases/tag/v0.1.0
