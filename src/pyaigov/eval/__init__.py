"""Eval module for pyaigov — text metrics, LLM judge, RAG evaluator, benchmark suite."""

from pyaigov.eval.metrics import rouge_score, bleu_score, f1_score, compute_metrics
from pyaigov.eval.llm_judge import LlmJudge, JudgeResult
from pyaigov.eval.rag_eval import RagEvaluator, RagEvalResult
from pyaigov.eval.benchmark import EvalSuite
from pyaigov.eval.report import EvalReport

__all__ = [
    "rouge_score",
    "bleu_score",
    "f1_score",
    "compute_metrics",
    "LlmJudge",
    "JudgeResult",
    "RagEvaluator",
    "RagEvalResult",
    "EvalSuite",
    "EvalReport",
]
