"""Tests for RagEvaluator."""
import pytest

from pyaigov.eval.rag_eval import RagEvaluator


def test_rag_faithfulness_high():
    evaluator = RagEvaluator()
    result = evaluator.evaluate(
        question="What is Python?",
        answer="Python is a programming language created by Guido van Rossum.",
        contexts=["Python is a programming language. It was created by Guido van Rossum in 1991."]
    )
    assert result.faithfulness > 0.5


def test_rag_faithfulness_zero():
    evaluator = RagEvaluator()
    result = evaluator.evaluate(
        question="What is Python?",
        answer="Bananas are yellow and grow in tropical climates.",
        contexts=["Python is a programming language created by Guido van Rossum."]
    )
    assert result.faithfulness == 0.0


def test_rag_result_fields():
    evaluator = RagEvaluator()
    result = evaluator.evaluate(
        question="What is AI?",
        answer="AI is artificial intelligence.",
        contexts=["Artificial intelligence is the simulation of human intelligence."]
    )
    assert 0.0 <= result.faithfulness <= 1.0
    assert 0.0 <= result.relevance <= 1.0
    assert 0.0 <= result.context_precision <= 1.0


def test_rag_result_to_dict():
    evaluator = RagEvaluator()
    result = evaluator.evaluate(
        question="What is AI?",
        answer="AI is artificial intelligence.",
        contexts=["Artificial intelligence is the simulation of human intelligence."]
    )
    d = result.to_dict()
    assert "faithfulness" in d
    assert "relevance" in d
    assert "context_precision" in d


def test_rag_result_to_markdown():
    evaluator = RagEvaluator()
    result = evaluator.evaluate(
        question="What is AI?",
        answer="AI is artificial intelligence.",
        contexts=["Artificial intelligence."]
    )
    md = result.to_markdown()
    assert "faithfulness" in md.lower()


def test_rag_perfect_context():
    evaluator = RagEvaluator()
    result = evaluator.evaluate(
        question="What is Python?",
        answer="Python is a programming language.",
        contexts=["Python is a programming language.", "Python is widely used."]
    )
    assert result.faithfulness > 0.0
