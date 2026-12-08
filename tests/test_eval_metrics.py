"""Tests for text metrics: rouge, bleu, f1, compute_metrics."""

from pyaigov.eval.metrics import bleu_score, compute_metrics, f1_score, rouge_score


def test_rouge_perfect_match():
    result = rouge_score("the cat sat on the mat", "the cat sat on the mat")
    assert result.value == 1.0
    assert result.name == "rouge"


def test_rouge_no_overlap():
    result = rouge_score("hello world", "foo bar baz")
    assert result.value == 0.0


def test_rouge_partial_overlap():
    result = rouge_score("the cat sat", "the cat sat on the mat")
    assert 0.0 < result.value < 1.0


def test_rouge_has_details():
    result = rouge_score("the cat sat", "the cat sat")
    assert "rouge1" in result.details
    assert "rouge2" in result.details
    assert "rougeL" in result.details


def test_bleu_perfect():
    result = bleu_score("the cat sat", "the cat sat")
    assert result.value == 1.0


def test_bleu_no_overlap():
    result = bleu_score("hello world", "foo bar baz")
    assert result.value == 0.0


def test_bleu_name():
    result = bleu_score("the cat sat", "the cat sat")
    assert result.name == "bleu"


def test_f1_perfect():
    result = f1_score("the cat sat on the mat", "the cat sat on the mat")
    assert result.value == 1.0


def test_f1_partial_overlap():
    result = f1_score("the cat sat on mat", "the cat sat on the mat")
    assert 0.5 < result.value < 1.0


def test_f1_no_overlap():
    result = f1_score("hello world", "foo bar baz")
    assert result.value == 0.0


def test_f1_name():
    result = f1_score("the cat", "the cat")
    assert result.name == "f1"


def test_compute_metrics_default():
    results = compute_metrics("the cat sat", "the cat sat")
    assert "rouge" in results
    assert "bleu" in results
    assert "f1" in results
    assert all(r.value == 1.0 for r in results.values())


def test_compute_metrics_selected():
    results = compute_metrics("the cat sat", "the cat sat", metrics=["rouge", "f1"])
    assert "rouge" in results
    assert "f1" in results
    assert "bleu" not in results


def test_metric_result_has_to_dict():
    result = rouge_score("the cat", "the cat")
    d = result.to_dict()
    assert d["name"] == "rouge"
    assert d["value"] == 1.0


def test_metric_result_has_to_markdown():
    result = rouge_score("the cat", "the cat")
    md = result.to_markdown()
    assert "rouge" in md


def test_bleu_empty_input():
    result = bleu_score("", "reference")
    assert result.value == 0.0


def test_rouge_empty_input():
    result = rouge_score("", "reference")
    assert result.details["rouge1"] == 0.0
    assert result.details["rougeL"] == 0.0


def test_f1_empty_input():
    result = f1_score("", "reference")
    assert result.value == 0.0
