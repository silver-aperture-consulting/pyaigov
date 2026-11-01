"""Eval module for pyaigov — text metrics, LLM judge, RAG evaluator, benchmark suite."""

from pyaigov.eval.benchmark import EvalSuite
from pyaigov.eval.llm_judge import JudgeResult, LlmJudge
from pyaigov.eval.metrics import bleu_score, compute_metrics, f1_score, rouge_score
from pyaigov.eval.perplexity import PerplexityResult, as_metric_result, perplexity_from_loss, perplexity_score
from pyaigov.eval.rag_eval import RagEvalResult, RagEvaluator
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
    "perplexity_score",
    "perplexity_from_loss",
    "PerplexityResult",
    "as_metric_result",
]
