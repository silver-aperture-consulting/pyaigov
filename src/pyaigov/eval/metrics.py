"""Pure-Python text metrics: ROUGE, BLEU, token-level F1.

No external NLP libraries required — stdlib only.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any

from pyaigov.types import MetricResult


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on whitespace — no external deps."""
    return text.lower().split()


def _ngrams(tokens: list[str], n: int) -> Counter:
    """Return a Counter of n-grams from a token list."""
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _precision_recall_f1(
    pred_counts: Counter, ref_counts: Counter
) -> tuple[float, float, float]:
    """Compute precision, recall, F1 from two n-gram counters."""
    overlap = sum((pred_counts & ref_counts).values())
    pred_total = sum(pred_counts.values())
    ref_total = sum(ref_counts.values())

    precision = overlap / pred_total if pred_total else 0.0
    recall = overlap / ref_total if ref_total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return precision, recall, f1


def _lcs_length(a: list[str], b: list[str]) -> int:
    """Compute the length of the longest common subsequence."""
    m, n = len(a), len(b)
    # Space-optimised DP (two rows)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        for j in range(1, n + 1):
            if a[i - 1] == b[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = max(curr[j - 1], prev[j])
        prev = curr
    return prev[n]


def rouge_score(prediction: str, reference: str) -> MetricResult:
    """Compute ROUGE-1, ROUGE-2, and ROUGE-L; return the ROUGE-L F1 as value.

    Args:
        prediction: The generated text.
        reference: The reference text.

    Returns:
        MetricResult with name="rouge", value=ROUGE-L F1, details containing
        rouge1, rouge2, rougeL sub-scores.
    """
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)

    # ROUGE-1
    _, _, r1_f1 = _precision_recall_f1(
        _ngrams(pred_tokens, 1), _ngrams(ref_tokens, 1)
    )

    # ROUGE-2
    _, _, r2_f1 = _precision_recall_f1(
        _ngrams(pred_tokens, 2), _ngrams(ref_tokens, 2)
    )

    # ROUGE-L
    lcs = _lcs_length(pred_tokens, ref_tokens)
    pred_len = len(pred_tokens)
    ref_len = len(ref_tokens)
    rl_precision = lcs / pred_len if pred_len else 0.0
    rl_recall = lcs / ref_len if ref_len else 0.0
    rl_f1 = (
        2 * rl_precision * rl_recall / (rl_precision + rl_recall)
        if (rl_precision + rl_recall) > 0
        else 0.0
    )

    details: dict[str, Any] = {
        "rouge1": round(r1_f1, 4),
        "rouge2": round(r2_f1, 4),
        "rougeL": round(rl_f1, 4),
    }

    return MetricResult(
        name="rouge",
        value=round(rl_f1, 4),
        threshold=None,
        passes=None,
        details=details,
    )


def bleu_score(prediction: str, reference: str, max_n: int = 4) -> MetricResult:
    """Compute a simplified BLEU score (up to max_n-gram).

    Uses modified n-gram precision with a brevity penalty.

    Args:
        prediction: The generated text.
        reference: The reference text.
        max_n: Maximum n-gram order (default 4).

    Returns:
        MetricResult with name="bleu".
    """
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)

    if not pred_tokens:
        return MetricResult(
            name="bleu", value=0.0, threshold=None, passes=None,
            details={"brevity_penalty": 0.0, "precisions": []}
        )

    # Cap max_n to the length of the shorter sequence so short sentences work.
    effective_n = min(max_n, len(pred_tokens), len(ref_tokens))
    if effective_n == 0:
        return MetricResult(
            name="bleu", value=0.0, threshold=None, passes=None,
            details={"brevity_penalty": 0.0, "precisions": []}
        )

    precisions: list[float] = []
    for n in range(1, effective_n + 1):
        pred_ng = _ngrams(pred_tokens, n)
        ref_ng = _ngrams(ref_tokens, n)
        if not pred_ng:
            precisions.append(0.0)
        else:
            overlap = sum((pred_ng & ref_ng).values())
            total = sum(pred_ng.values())
            precisions.append(overlap / total if total else 0.0)

    # If any precision is 0, BLEU is 0
    if any(p == 0.0 for p in precisions):
        bp = 1.0
        value = 0.0
    else:
        # Brevity penalty
        bp = math.exp(min(0.0, 1 - len(ref_tokens) / len(pred_tokens)))
        log_avg = sum(math.log(p) for p in precisions) / len(precisions)
        value = bp * math.exp(log_avg)

    return MetricResult(
        name="bleu",
        value=round(value, 4),
        threshold=None,
        passes=None,
        details={
            "brevity_penalty": round(bp, 4),
            "precisions": [round(p, 4) for p in precisions],
        },
    )


def f1_score(prediction: str, reference: str) -> MetricResult:
    """Compute token-level F1 using set intersection (bag-of-words).

    Args:
        prediction: The generated text.
        reference: The reference text.

    Returns:
        MetricResult with name="f1".
    """
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)

    precision, recall, f1 = _precision_recall_f1(pred_counts, ref_counts)

    return MetricResult(
        name="f1",
        value=round(f1, 4),
        threshold=None,
        passes=None,
        details={
            "precision": round(precision, 4),
            "recall": round(recall, 4),
        },
    )


def compute_metrics(
    prediction: str,
    reference: str,
    metrics: list[str] | None = None,
) -> dict[str, MetricResult]:
    """Run all (or selected) metrics on a prediction/reference pair.

    Args:
        prediction: The generated text.
        reference: The reference / ground-truth text.
        metrics: Subset of ["rouge", "bleu", "f1"]. Defaults to all three.

    Returns:
        Mapping of metric name to MetricResult.
    """
    _all = {"rouge": rouge_score, "bleu": bleu_score, "f1": f1_score}
    selected = metrics if metrics is not None else list(_all.keys())
    return {name: _all[name](prediction, reference) for name in selected if name in _all}
