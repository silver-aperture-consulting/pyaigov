"""cost_tracking.py — Track LLM costs across multiple mock API calls.

Demonstrates pyaigov.observe.CostTracker by simulating multiple LLM calls
across different models and features, then printing a cost summary.
No API keys required — costs are computed from a built-in pricing table.
"""
from pyaigov.observe import CostTracker

# ---------------------------------------------------------------------------
# 1. Create a tracker (uses built-in pricing)
# ---------------------------------------------------------------------------
tracker = CostTracker()

# ---------------------------------------------------------------------------
# 2. Simulate API calls across different models and features
# ---------------------------------------------------------------------------

# Feature: document summarisation
tracker.track(model="gpt-4o",           prompt_tokens=1_200, completion_tokens=350,  feature="summarisation")
tracker.track(model="gpt-4o",           prompt_tokens=2_100, completion_tokens=420,  feature="summarisation")
tracker.track(model="gpt-4o-mini",      prompt_tokens=800,   completion_tokens=200,  feature="summarisation")

# Feature: question answering (RAG)
tracker.track(model="gpt-4o",           prompt_tokens=3_500, completion_tokens=180,  feature="rag-qa")
tracker.track(model="claude-3-5-sonnet-20241022", prompt_tokens=2_800, completion_tokens=250, feature="rag-qa")
tracker.track(model="claude-3-5-sonnet-20241022", prompt_tokens=1_900, completion_tokens=300, feature="rag-qa")

# Feature: code generation
tracker.track(model="gpt-4o",           prompt_tokens=500,   completion_tokens=900,  feature="code-gen")
tracker.track(model="gpt-4-turbo",      prompt_tokens=600,   completion_tokens=1_200, feature="code-gen")

# Feature: classification (high volume, cheap model)
for _ in range(20):
    tracker.track(model="gpt-4o-mini",  prompt_tokens=150,   completion_tokens=10,   feature="classification")

# Feature: embedding-style call (completion tokens = 0, should not error)
tracker.track(model="gpt-3.5-turbo",    prompt_tokens=500,   completion_tokens=0,    feature="embedding-proxy")

# Unknown model — cost will be 0.0 (no error)
tracker.track(model="my-custom-model",  prompt_tokens=1_000, completion_tokens=500,  feature="custom")

# ---------------------------------------------------------------------------
# 3. Get the summary
# ---------------------------------------------------------------------------
summary = tracker.summary()

print("=" * 60)
print("LLM Cost Tracking Summary")
print("=" * 60)
print(f"Total calls tracked : {len(summary.entries)}")
print(f"Total cost          : ${summary.total_cost:.6f}")

print("\n--- Cost by Model ---")
for model, cost in sorted(summary.by_model.items(), key=lambda x: -x[1]):
    # Find total tokens for this model
    model_entries = [e for e in summary.entries if e.model == model]
    total_prompt = sum(e.prompt_tokens for e in model_entries)
    total_completion = sum(e.completion_tokens for e in model_entries)
    print(
        f"  {model:<40s}  ${cost:.6f}  "
        f"(calls={len(model_entries)}, "
        f"in={total_prompt:,}, out={total_completion:,} tokens)"
    )

print("\n--- Cost by Feature ---")
for feature, cost in sorted(summary.by_feature.items(), key=lambda x: -x[1]):
    feature_entries = [e for e in summary.entries if e.feature == feature]
    print(f"  {feature or '(none)':<25s}  ${cost:.6f}  (calls={len(feature_entries)})")

print("\n--- Markdown Report ---")
print(summary.to_markdown())

# ---------------------------------------------------------------------------
# 4. Show individual entries
# ---------------------------------------------------------------------------
print("\n--- First 5 entries ---")
for entry in summary.entries[:5]:
    print(
        f"  [{entry.feature}] {entry.model} — "
        f"in={entry.prompt_tokens}, out={entry.completion_tokens}, "
        f"cost=${entry.cost:.6f}"
    )

# ---------------------------------------------------------------------------
# 5. Reset and verify
# ---------------------------------------------------------------------------
tracker.reset()
summary_after_reset = tracker.summary()
print(f"\nAfter reset: {len(summary_after_reset.entries)} entries, "
      f"total cost=${summary_after_reset.total_cost:.6f}")
