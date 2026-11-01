# Regulatory Mapping

This page maps `pyaigov` modules and classes to specific controls in the three major AI governance frameworks: NIST AI RMF 1.0, EU AI Act, and ISO/IEC 42001:2023.

## NIST AI RMF 1.0

| NIST Function | Control ID | Control Name | pyaigov Component |
|---|---|---|---|
| GOVERN | GOVERN-1.1 | Organizational AI Risk Policies | `comply.NistAiRmf` |
| GOVERN | GOVERN-1.2 | Accountability and Responsibility | `comply.NistAiRmf`, `comply.AuditTrail` |
| GOVERN | GOVERN-1.3 | Organizational Risk Tolerance | `comply.NistAiRmf` |
| GOVERN | GOVERN-1.6 | Risk Management Training | `comply.NistAiRmf` |
| GOVERN | GOVERN-1.7 | AI Risk Monitoring | `observe.DriftDetector`, `observe.AnomalyDetector` |
| GOVERN | GOVERN-4.1 | Third-party Risk | `comply.NistAiRmf` |
| MAP | MAP-1.1 | Intended Purpose Documentation | `comply.ModelCard`, `comply.DataSheet` |
| MAP | MAP-1.5 | AI Impact Assessment | `comply.NistAiRmf`, `comply.EuAiAct` |
| MAP | MAP-2.1 | Scientific and Technical Basis | `comply.ModelCard` |
| MAP | MAP-4.1 | Human Impact Assessment | `comply.NistAiRmf` |
| MAP | MAP-4.2 | AI Fairness and Bias Mapping | `fairness.demographic_parity`, `fairness.disparate_impact` |
| MEASURE | MEASURE-1.1 | AI Risk Metrics Framework | `eval.EvalSuite`, `fairness` |
| MEASURE | MEASURE-2.1 | AI System Testing | `eval.EvalSuite`, `eval.RagEvaluator` |
| MEASURE | MEASURE-2.3 | AI Bias and Fairness Evaluation | `fairness.demographic_parity`, `fairness.equalized_odds`, `fairness.intersectional_audit` |
| MEASURE | MEASURE-2.4 | Explainability and Interpretability | `comply.ModelCard` |
| MEASURE | MEASURE-2.5 | Drift Detection | `observe.DriftDetector` |
| MEASURE | MEASURE-2.6 | Fairness Metrics | `fairness`, `comply.ModelCard` |
| MEASURE | MEASURE-2.7 | System Performance Monitoring | `observe.LatencyMonitor`, `observe.CostTracker` |
| MEASURE | MEASURE-2.8 | AI Impact Evaluation | `comply.NistAiRmf` |
| MANAGE | MANAGE-1.1 | Risk Response Plans | `comply.NistAiRmf` |
| MANAGE | MANAGE-2.1 | Incident Response | `comply.AuditTrail` |
| MANAGE | MANAGE-3.1 | System Updates and Maintenance | `observe.DriftDetector`, `comply.AuditTrail` |
| MANAGE | MANAGE-4.1 | Lessons Learned | `comply.AuditTrail` |

---

## EU AI Act

| Article | Title | pyaigov Component |
|---|---|---|
| Art. 9 | Risk management system | `comply.EuAiAct`, `comply.NistAiRmf` |
| Art. 10 | Data and data governance | `comply.DataSheet`, `safety.PiiScrubber` |
| Art. 11 | Technical documentation | `comply.ModelCard`, `comply.DataSheet` |
| Art. 12 | Record-keeping and logging | `comply.AuditTrail` |
| Art. 13 | Transparency and information provision | `comply.ModelCard` |
| Art. 14 | Human oversight | `comply.ModelCard` (intended_use, out_of_scope) |
| Art. 15 | Accuracy, robustness, and cybersecurity | `eval.EvalSuite`, `safety.PromptGuard`, `safety.JailbreakDetector` |
| Art. 26 | Obligations for deployers | `comply.AuditTrail`, `observe.DriftDetector` |
| Art. 72 | Post-market monitoring | `observe.DriftDetector`, `observe.AnomalyDetector` |

### Risk levels (EU AI Act)

| Risk Level | Examples | pyaigov support |
|---|---|---|
| Unacceptable | Social scoring, real-time biometric surveillance | `comply.EuAiAct` classifies and blocks |
| High | Credit scoring, employment, education selection | `comply.EuAiAct`, `fairness`, `comply.ModelCard` |
| Limited | Chatbots, emotion recognition | `safety.PromptGuard`, `comply.ModelCard` |
| Minimal | Spam filters, AI in games | Core metrics only required |

---

## ISO/IEC 42001:2023

| Clause | Title | pyaigov Component |
|---|---|---|
| 4.1 | Understanding the organization and its context | `comply.Iso42001` |
| 4.2 | Understanding the needs of interested parties | `comply.Iso42001` |
| 5.2 | AI Policy | `comply.Iso42001` |
| 6.1 | Actions to address risks and opportunities | `comply.Iso42001`, `comply.NistAiRmf` |
| 6.1.2 | AI risk assessment | `comply.Iso42001`, `comply.EuAiAct` |
| 8.2 | AI system impact assessment | `fairness`, `comply.ModelCard` |
| 8.4 | AI system design and development | `comply.ModelCard`, `comply.DataSheet` |
| 8.6 | AI system operation and monitoring | `observe.DriftDetector`, `observe.CostTracker` |
| 9.1 | Monitoring, measurement, analysis and evaluation | `eval.EvalSuite`, `observe` |
| 9.2 | Internal audit | `comply.AuditTrail` |
| 9.3 | Management review | `comply.Iso42001` |
| 10.1 | Continual improvement | `comply.Iso42001` |
| 10.2 | Nonconformity and corrective action | `comply.AuditTrail` |

---

## Quick reference: which module for which regulation?

| pyaigov Module | NIST AI RMF | EU AI Act | ISO 42001 |
|---|---|---|---|
| `safety.PiiScrubber` | MEASURE-2.3 | Art. 10 | 8.4 |
| `safety.PromptGuard` | MEASURE-2.3 | Art. 15 | 8.4 |
| `safety.GuardrailPipeline` | MEASURE-2.3 | Art. 15 | 8.6 |
| `fairness.demographic_parity` | MEASURE-2.6, MAP-4.2 | Art. 10 | 8.2 |
| `fairness.disparate_impact` | MEASURE-2.6, MAP-4.2 | Art. 10 | 8.2 |
| `fairness.equalized_odds` | MEASURE-2.6 | Art. 10 | 8.2 |
| `fairness.intersectional_audit` | MEASURE-2.6 | Art. 10 | 8.2 |
| `eval.EvalSuite` | MEASURE-2.1 | Art. 15 | 9.1 |
| `eval.RagEvaluator` | MEASURE-2.1 | Art. 15 | 9.1 |
| `comply.NistAiRmf` | All 67 controls | — | — |
| `comply.EuAiAct` | MAP-1.5 | Art. 9 | 6.1.2 |
| `comply.Iso42001` | — | — | All clauses |
| `comply.ModelCard` | MAP-1.1, MEASURE-2.4 | Art. 11, 13 | 8.4 |
| `comply.DataSheet` | MAP-1.1 | Art. 10, 11 | 8.4 |
| `comply.AuditTrail` | GOVERN-1.2, MANAGE-4.1 | Art. 12, 26 | 9.2, 10.2 |
| `observe.CostTracker` | MEASURE-2.7 | — | 9.1 |
| `observe.DriftDetector` | MEASURE-2.5, MANAGE-3.1 | Art. 26, 72 | 8.6 |
| `observe.AnomalyDetector` | GOVERN-1.7 | Art. 72 | 8.6 |
| `integrations.langchain.GovernanceCallback` | MEASURE-2.3 | Art. 15 | 8.6 |
