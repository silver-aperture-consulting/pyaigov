# pyaigov

**Production-grade AI governance for Python.**

`pyaigov` is a pure-Python toolkit that makes it practical to ship responsible AI systems. It covers safety guardrails, fairness auditing, LLM evaluation, regulatory compliance, and observability — with no mandatory external dependencies beyond NumPy.

## Modules

| Module | Purpose |
|---|---|
| [`pyaigov.safety`](safety.md) | PII scrubbing, prompt injection, jailbreak detection, toxicity, hallucination, guardrails |
| [`pyaigov.fairness`](fairness.md) | Demographic parity, equalized odds, disparate impact, intersectional audit |
| [`pyaigov.eval`](evaluation.md) | ROUGE, BLEU, F1, RAG evaluation, benchmark harness |
| [`pyaigov.comply`](compliance.md) | NIST AI RMF, EU AI Act, ISO 42001, model cards, data sheets, audit trail |
| [`pyaigov.observe`](observability.md) | Cost tracking, latency monitoring, drift detection, anomaly detection |
| [`pyaigov.integrations`](integrations.md) | LangChain, OpenAI, Anthropic, HuggingFace, sklearn wrappers |

## Install

```bash
pip install pyaigov
```

See the [Quick Start](quickstart.md) to get up and running in minutes.

## Design principles

- **No API keys for core features** — safety, fairness, and eval metrics use only stdlib + NumPy.
- **Framework-agnostic** — works with any LLM provider via optional integration extras.
- **Regulatory-ready** — controls map directly to NIST AI RMF, EU AI Act, and ISO 42001.
- **Composable** — every component returns a structured result with `to_dict()` and `to_markdown()`.
