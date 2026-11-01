"""Tests for EvalSuite and EvalReport."""
import json
import pytest

from pyaigov.eval.benchmark import EvalSuite
from pyaigov.eval.report import EvalReport


def test_eval_suite_run():
    suite = EvalSuite(name="demo")
    suite.add_case(input="q1", expected="the cat", actual="the cat")
    suite.add_case(input="q2", expected="the dog", actual="a dog")
    report = suite.run(metrics=["rouge", "f1"])
    assert report.suite_name == "demo"
    assert len(report.results) == 2
    assert "rouge" in report.summary


def test_eval_suite_all_pass():
    suite = EvalSuite(name="perfect")
    suite.add_case(input="q1", expected="the cat sat", actual="the cat sat")
    report = suite.run(metrics=["rouge", "bleu", "f1"])
    assert report.summary["rouge"] == 1.0
    assert report.summary["bleu"] == 1.0
    assert report.summary["f1"] == 1.0


def test_eval_report_to_markdown():
    suite = EvalSuite(name="md_test")
    suite.add_case(input="q1", expected="cat", actual="cat")
    report = suite.run(metrics=["rouge"])
    md = report.to_markdown()
    assert "md_test" in md
    assert "rouge" in md.lower()


def test_eval_report_to_json():
    suite = EvalSuite(name="json_test")
    suite.add_case(input="q1", expected="cat", actual="cat")
    report = suite.run(metrics=["f1"])
    json_str = report.to_json()
    data = json.loads(json_str)
    assert data["suite_name"] == "json_test"
    assert "summary" in data


def test_eval_report_to_html():
    suite = EvalSuite(name="html_test")
    suite.add_case(input="q1", expected="cat", actual="cat")
    report = suite.run(metrics=["rouge"])
    html = report.to_html()
    assert "<table" in html.lower() or "<html" in html.lower() or "<div" in html.lower()


def test_eval_report_to_dict():
    suite = EvalSuite(name="dict_test")
    suite.add_case(input="q1", expected="cat", actual="cat")
    report = suite.run(metrics=["bleu"])
    d = report.to_dict()
    assert d["suite_name"] == "dict_test"
    assert "summary" in d
    assert "results" in d


def test_eval_suite_empty_run():
    suite = EvalSuite(name="empty")
    report = suite.run(metrics=["rouge"])
    assert report.suite_name == "empty"
    assert len(report.results) == 0
    assert report.summary == {}


def test_eval_suite_default_metrics():
    suite = EvalSuite(name="defaults")
    suite.add_case(input="q1", expected="the cat", actual="the cat")
    report = suite.run()
    assert "rouge" in report.summary
    assert "bleu" in report.summary
    assert "f1" in report.summary
