"""evaluate_rag.py — Evaluate a RAG pipeline with pyaigov.

Creates test cases, runs an EvalSuite over text metrics, and also evaluates
faithfulness / relevance / context precision using RagEvaluator.
No API keys required — uses pure-Python token-overlap metrics.
"""
from pyaigov.eval import EvalSuite, RagEvaluator

# ---------------------------------------------------------------------------
# 1. Build an EvalSuite from ground-truth Q&A pairs
# ---------------------------------------------------------------------------
suite = EvalSuite(name="rag-qa-v1")

test_cases = [
    {
        "input": "What is the capital of France?",
        "expected": "The capital of France is Paris.",
        "actual": "Paris is the capital city of France.",
    },
    {
        "input": "Who invented the telephone?",
        "expected": "Alexander Graham Bell invented the telephone in 1876.",
        "actual": "The telephone was invented by Alexander Graham Bell.",
    },
    {
        "input": "What is photosynthesis?",
        "expected": (
            "Photosynthesis is the process by which plants convert sunlight, "
            "water, and carbon dioxide into glucose and oxygen."
        ),
        "actual": (
            "Plants use photosynthesis to turn sunlight and carbon dioxide "
            "into food, producing oxygen as a byproduct."
        ),
    },
    {
        "input": "What is the boiling point of water?",
        "expected": "Water boils at 100 degrees Celsius at sea level.",
        "actual": "At standard pressure, water boils at 100°C.",
    },
]

for case in test_cases:
    suite.add_case(
        input=case["input"],
        expected=case["expected"],
        actual=case["actual"],
    )

# 2. Run the suite and print the report
report = suite.run(metrics=["rouge", "bleu", "f1"])
print("=" * 60)
print(f"EvalSuite: {report.suite_name}")
print("=" * 60)
print(f"Cases evaluated: {len(report.results)}")
print("\nSummary metrics (averaged):")
for metric, score in report.summary.items():
    print(f"  {metric:10s}: {score:.4f}")

# ---------------------------------------------------------------------------
# 3. RAG-specific evaluation — faithfulness, relevance, context precision
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("RAG Evaluator — per-question evaluation")
print("=" * 60)

rag = RagEvaluator()

rag_cases = [
    {
        "question": "What is the capital of France?",
        "answer": "The capital of France is Paris.",
        "contexts": [
            "France is a country in Western Europe. Its capital is Paris.",
            "Paris has been the capital of France since the 10th century.",
            "Germany's capital is Berlin.",
        ],
    },
    {
        "question": "How does photosynthesis work?",
        "answer": (
            "Plants convert sunlight and carbon dioxide into glucose "
            "using chlorophyll in their leaves."
        ),
        "contexts": [
            "Photosynthesis occurs in plant cells using chlorophyll to capture sunlight.",
            "Carbon dioxide from the air is fixed into sugars during photosynthesis.",
            "The mitochondria produce ATP via cellular respiration.",
        ],
    },
]

for case in rag_cases:
    result = rag.evaluate(
        question=case["question"],
        answer=case["answer"],
        contexts=case["contexts"],
    )
    print(f"\nQuestion: {case['question']}")
    print(f"  Faithfulness:      {result.faithfulness:.4f}")
    print(f"  Relevance:         {result.relevance:.4f}")
    print(f"  Context Precision: {result.context_precision:.4f}")

print("\nDone.")
