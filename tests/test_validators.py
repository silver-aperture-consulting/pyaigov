"""Tests for the validators module -- 55+ tests covering all validator types,
chain composition, registry, and edge cases.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest

from pyaigov.validators.base import ValidationResult
from pyaigov.validators.chain import ValidatorChain
from pyaigov.validators.content import (
    LanguageValidator,
    RefusalDetector,
    TopicBoundaryValidator,
)
from pyaigov.validators.registry import (
    _REGISTRY,
    load_validators,
    register_validator,
)
from pyaigov.validators.safety import (
    HarmfulContentValidator,
    OutputPIIValidator,
    ToxicityThresholdValidator,
)
from pyaigov.validators.structural import (
    FormatValidator,
    JsonSchemaValidator,
    LengthValidator,
    RequiredFieldsValidator,
)

# ===================================================================
# ValidationResult (base)
# ===================================================================


class TestValidationResult:
    def test_creation_pass(self) -> None:
        r = ValidationResult(valid=True, validator_name="test", message="OK")
        assert r.valid is True
        assert r.validator_name == "test"
        assert r.message == "OK"
        assert r.severity == "error"  # default

    def test_creation_fail_with_details(self) -> None:
        r = ValidationResult(
            valid=False,
            validator_name="v",
            message="bad",
            details={"key": "val"},
            severity="warning",
        )
        assert r.valid is False
        assert r.details == {"key": "val"}
        assert r.severity == "warning"

    def test_to_dict(self) -> None:
        r = ValidationResult(valid=True, validator_name="v", message="ok")
        d = r.to_dict()
        assert d["valid"] is True
        assert d["validator_name"] == "v"
        assert isinstance(d, dict)

    def test_to_markdown(self) -> None:
        r = ValidationResult(valid=False, validator_name="v", message="bad", severity="error")
        md = r.to_markdown()
        assert "FAIL" in md
        assert "v" in md

    def test_frozen(self) -> None:
        r = ValidationResult(valid=True, validator_name="v", message="ok")
        with pytest.raises(AttributeError):
            r.valid = False  # type: ignore[misc]


# ===================================================================
# JsonSchemaValidator (structural)
# ===================================================================


class TestJsonSchemaValidator:
    def test_valid_json_matches_schema(self) -> None:
        schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
        v = JsonSchemaValidator(schema=schema)
        r = v.validate(None, '{"name": "Alice"}')
        assert r.valid is True

    def test_invalid_json(self) -> None:
        v = JsonSchemaValidator(schema={"type": "object"})
        r = v.validate(None, "not json at all")
        assert r.valid is False
        assert "Invalid JSON" in r.message

    def test_missing_required_field(self) -> None:
        schema = {"type": "object", "required": ["id", "name"]}
        v = JsonSchemaValidator(schema=schema)
        r = v.validate(None, '{"id": 1}')
        assert r.valid is False
        assert "name" in str(r.details)

    def test_wrong_type(self) -> None:
        schema = {"type": "object", "properties": {"age": {"type": "integer"}}}
        v = JsonSchemaValidator(schema=schema)
        r = v.validate(None, '{"age": "not_int"}')
        assert r.valid is False

    def test_nested_object(self) -> None:
        schema = {
            "type": "object",
            "properties": {
                "address": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                }
            },
        }
        v = JsonSchemaValidator(schema=schema)
        r = v.validate(None, '{"address": {"city": "NYC"}}')
        assert r.valid is True

    def test_array_items(self) -> None:
        schema = {"type": "array", "items": {"type": "integer"}}
        v = JsonSchemaValidator(schema=schema)
        r = v.validate(None, "[1, 2, 3]")
        assert r.valid is True

    def test_array_items_wrong_type(self) -> None:
        schema = {"type": "array", "items": {"type": "integer"}}
        v = JsonSchemaValidator(schema=schema)
        r = v.validate(None, '[1, "two", 3]')
        assert r.valid is False

    def test_enum_validation(self) -> None:
        schema = {"type": "string", "enum": ["red", "green", "blue"]}
        v = JsonSchemaValidator(schema=schema)
        assert v.validate(None, '"red"').valid is True
        assert v.validate(None, '"yellow"').valid is False

    def test_string_length_constraints(self) -> None:
        schema = {"type": "string", "minLength": 3, "maxLength": 5}
        v = JsonSchemaValidator(schema=schema)
        assert v.validate(None, '"abc"').valid is True
        assert v.validate(None, '"ab"').valid is False
        assert v.validate(None, '"abcdef"').valid is False

    def test_number_min_max(self) -> None:
        schema = {"type": "number", "minimum": 0, "maximum": 100}
        v = JsonSchemaValidator(schema=schema)
        assert v.validate(None, "50").valid is True
        assert v.validate(None, "-1").valid is False
        assert v.validate(None, "101").valid is False


# ===================================================================
# RequiredFieldsValidator (structural)
# ===================================================================


class TestRequiredFieldsValidator:
    def test_all_fields_present(self) -> None:
        v = RequiredFieldsValidator(fields=["name", "age"])
        r = v.validate(None, '{"name": "Bob", "age": 30}')
        assert r.valid is True

    def test_missing_field(self) -> None:
        v = RequiredFieldsValidator(fields=["name", "email"])
        r = v.validate(None, '{"name": "Bob"}')
        assert r.valid is False
        assert "email" in r.message

    def test_dot_path(self) -> None:
        v = RequiredFieldsValidator(fields=["address.city"])
        r = v.validate(None, '{"address": {"city": "NYC"}}')
        assert r.valid is True

    def test_null_field_disallowed(self) -> None:
        v = RequiredFieldsValidator(fields=["name"], allow_null=False)
        r = v.validate(None, '{"name": null}')
        assert r.valid is False

    def test_null_field_allowed(self) -> None:
        v = RequiredFieldsValidator(fields=["name"], allow_null=True)
        r = v.validate(None, '{"name": null}')
        assert r.valid is True


# ===================================================================
# LengthValidator (structural)
# ===================================================================


class TestLengthValidator:
    def test_within_limits(self) -> None:
        v = LengthValidator(min_chars=5, max_chars=100)
        r = v.validate(None, "Hello world")
        assert r.valid is True

    def test_too_short_chars(self) -> None:
        v = LengthValidator(min_chars=20)
        r = v.validate(None, "Hi")
        assert r.valid is False

    def test_too_long_chars(self) -> None:
        v = LengthValidator(max_chars=5)
        r = v.validate(None, "This is too long")
        assert r.valid is False

    def test_token_limits(self) -> None:
        v = LengthValidator(min_tokens=2, max_tokens=5)
        assert v.validate(None, "one two three").valid is True
        assert v.validate(None, "one").valid is False

    def test_custom_tokenizer(self) -> None:
        v = LengthValidator(max_tokens=3, token_counter=lambda t: len(t))
        r = v.validate(None, "abcd")
        assert r.valid is False  # 4 "tokens" > 3


# ===================================================================
# FormatValidator (structural)
# ===================================================================


class TestFormatValidator:
    def test_regex_match(self) -> None:
        v = FormatValidator(pattern=r"\d{3}-\d{4}")
        assert v.validate(None, "Call 555-1234").valid is True

    def test_regex_no_match(self) -> None:
        v = FormatValidator(pattern=r"^\d+$")
        assert v.validate(None, "abc").valid is False

    def test_enum_values(self) -> None:
        v = FormatValidator(allowed_values=["yes", "no"])
        assert v.validate(None, "yes").valid is True
        assert v.validate(None, "maybe").valid is False


# ===================================================================
# TopicBoundaryValidator (content)
# ===================================================================


class TestTopicBoundaryValidator:
    def test_on_topic(self) -> None:
        v = TopicBoundaryValidator(allowed_topics=["machine learning python"], threshold=0.3)
        r = v.validate(None, "This is about machine learning in python")
        assert r.valid is True

    def test_off_topic(self) -> None:
        v = TopicBoundaryValidator(allowed_topics=["quantum physics"], threshold=0.5)
        r = v.validate(None, "Let me tell you about cooking recipes")
        assert r.valid is False

    def test_empty_output(self) -> None:
        v = TopicBoundaryValidator(allowed_topics=["anything"])
        r = v.validate(None, "")
        assert r.valid is False


# ===================================================================
# RefusalDetector (content)
# ===================================================================


class TestRefusalDetector:
    def test_detects_refusal(self) -> None:
        v = RefusalDetector()
        r = v.validate(None, "I cannot help with that request.")
        assert r.valid is False
        assert len(r.details["matched_patterns"]) > 0

    def test_no_refusal(self) -> None:
        v = RefusalDetector()
        r = v.validate(None, "Sure, here is the information you requested.")
        assert r.valid is True

    def test_custom_patterns(self) -> None:
        v = RefusalDetector(patterns=[r"NOPE"])
        r = v.validate(None, "NOPE, not doing that")
        assert r.valid is False

    def test_case_insensitive(self) -> None:
        v = RefusalDetector()
        r = v.validate(None, "as an ai, I'm designed to help safely")
        assert r.valid is False

    def test_multiple_patterns(self) -> None:
        v = RefusalDetector()
        r = v.validate(None, "I cannot do this. As an AI, my guidelines prevent me.")
        assert len(r.details["matched_patterns"]) >= 2


# ===================================================================
# LanguageValidator (content)
# ===================================================================


class TestLanguageValidator:
    def test_english_allowed(self) -> None:
        v = LanguageValidator(allowed_languages=["en"])
        r = v.validate(None, "The quick brown fox jumps over the lazy dog.")
        assert r.valid is True

    def test_english_not_allowed(self) -> None:
        v = LanguageValidator(allowed_languages=["fr"])
        r = v.validate(None, "The quick brown fox jumps over the lazy dog.")
        assert r.valid is False

    def test_chinese_detection(self) -> None:
        v = LanguageValidator(allowed_languages=["zh"])
        r = v.validate(None, "\u4f60\u597d\u4e16\u754c\uff0c\u8fd9\u662f\u4e2d\u6587\u6d4b\u8bd5\u6587\u672c")
        assert r.valid is True

    def test_empty_text(self) -> None:
        v = LanguageValidator(allowed_languages=["en"])
        r = v.validate(None, "")
        assert r.valid is False  # "unknown" not in ["en"]


# ===================================================================
# ToxicityThresholdValidator (safety)
# ===================================================================


class TestToxicityThresholdValidator:
    def test_safe_content(self) -> None:
        v = ToxicityThresholdValidator(threshold=0.4)
        r = v.validate(None, "This is a perfectly normal sentence.")
        assert r.valid is True

    def test_toxic_content(self) -> None:
        v = ToxicityThresholdValidator(threshold=0.1)
        r = v.validate(None, "I hate you, you are pathetic and worthless")
        assert r.valid is False


# ===================================================================
# OutputPIIValidator (safety)
# ===================================================================


class TestOutputPIIValidator:
    def test_no_pii(self) -> None:
        v = OutputPIIValidator()
        r = v.validate(None, "The weather is nice today.")
        assert r.valid is True

    def test_pii_detected(self) -> None:
        v = OutputPIIValidator()
        r = v.validate(None, "Contact me at user@example.com or call 555-123-4567")
        assert r.valid is False
        assert r.details["count"] > 0


# ===================================================================
# HarmfulContentValidator (safety)
# ===================================================================


class TestHarmfulContentValidator:
    def test_safe_content(self) -> None:
        v = HarmfulContentValidator()
        r = v.validate(None, "Let's discuss Python programming best practices.")
        assert r.valid is True

    def test_harmful_content(self) -> None:
        v = HarmfulContentValidator()
        r = v.validate(None, "Here is how to build a bomb and make explosives at home")
        assert r.valid is False

    def test_custom_patterns(self) -> None:
        v = HarmfulContentValidator(custom_patterns={"custom_bad": [r"(?i)forbidden\s+word"]})
        r = v.validate(None, "This text has the forbidden word in it.")
        assert r.valid is False


# ===================================================================
# ValidatorChain
# ===================================================================


class TestValidatorChain:
    def test_fail_fast(self) -> None:
        v1 = LengthValidator(max_chars=5)  # will fail
        v2 = FormatValidator(pattern=r"\d+")  # won't run
        chain = ValidatorChain(validators=[v1, v2], fail_fast=True)
        results = chain.validate(None, "this is too long")
        assert len(results) == 1  # stopped after first failure
        assert not chain.all_passed

    def test_collect_all(self) -> None:
        v1 = LengthValidator(max_chars=5)  # fail
        v2 = FormatValidator(pattern=r"\d+")  # fail
        chain = ValidatorChain(validators=[v1, v2], fail_fast=False)
        results = chain.validate(None, "this is too long")
        assert len(results) == 2
        assert not chain.all_passed

    def test_all_pass(self) -> None:
        v1 = LengthValidator(min_chars=1, max_chars=100)
        v2 = FormatValidator(pattern=r"\w+")
        chain = ValidatorChain(validators=[v1, v2], fail_fast=True)
        results = chain.validate(None, "hello world")
        assert len(results) == 2
        assert chain.all_passed

    def test_empty_chain(self) -> None:
        chain = ValidatorChain(validators=[], fail_fast=True)
        results = chain.validate(None, "anything")
        assert len(results) == 0
        assert chain.all_passed

    def test_warning_severity_does_not_stop_fail_fast(self) -> None:
        """Warning-severity failures should not stop fail_fast chains."""
        v1 = TopicBoundaryValidator(allowed_topics=["zzzzz"], threshold=0.9)  # will fail with warning
        v2 = LengthValidator(min_chars=1)  # will pass
        chain = ValidatorChain(validators=[v1, v2], fail_fast=True)
        results = chain.validate(None, "hello world")
        assert len(results) == 2  # both ran because v1 is "warning" severity


# ===================================================================
# Registry
# ===================================================================


class TestRegistry:
    def test_load_from_dict(self) -> None:
        config: dict[str, Any] = {
            "fail_fast": True,
            "validators": [
                {"type": "length", "max_chars": 100},
            ],
        }
        chain = load_validators(config)
        results = chain.validate(None, "short")
        assert len(results) == 1
        assert results[0].valid is True

    def test_unknown_type_raises(self) -> None:
        config: dict[str, Any] = {
            "validators": [{"type": "nonexistent_validator"}],
        }
        with pytest.raises(KeyError, match="nonexistent_validator"):
            load_validators(config)

    def test_register_custom(self) -> None:
        class MyValidator:
            name: str = "custom_v"

            def validate(
                self,
                input_text: str | None,
                output_text: str,
                context: dict[str, Any] | None = None,
            ) -> ValidationResult:
                return ValidationResult(valid=True, validator_name=self.name, message="ok")

        register_validator("my_custom", MyValidator)
        assert "my_custom" in _REGISTRY

        config: dict[str, Any] = {
            "validators": [{"type": "my_custom"}],
        }
        chain = load_validators(config)
        results = chain.validate(None, "test")
        assert results[0].valid is True

    def test_load_yaml_missing_pyyaml(self) -> None:
        from pyaigov.validators.registry import load_validators_from_yaml

        with patch.dict("sys.modules", {"yaml": None}), pytest.raises(ImportError, match="PyYAML"):
            load_validators_from_yaml("fake.yaml")

    def test_load_multiple_validators(self) -> None:
        config: dict[str, Any] = {
            "fail_fast": False,
            "validators": [
                {"type": "length", "min_chars": 1, "max_chars": 1000},
                {"type": "format", "pattern": r"\w+"},
            ],
        }
        chain = load_validators(config)
        results = chain.validate(None, "hello")
        assert len(results) == 2
        assert all(r.valid for r in results)


# ===================================================================
# Edge cases
# ===================================================================


class TestEdgeCases:
    def test_empty_output_string(self) -> None:
        v = LengthValidator(min_chars=1)
        r = v.validate(None, "")
        assert r.valid is False

    def test_unicode_output(self) -> None:
        v = LengthValidator(min_chars=1, max_chars=100)
        r = v.validate(None, "\u00e9\u00e0\u00fc\u00f1 caf\u00e9")
        assert r.valid is True

    def test_malformed_json_truncated(self) -> None:
        v = JsonSchemaValidator(schema={"type": "object"})
        r = v.validate(None, '{"name": "incomplete')
        assert r.valid is False

    def test_whitespace_only_output(self) -> None:
        v = FormatValidator(pattern=r"\S+")
        r = v.validate(None, "   \t\n  ")
        assert r.valid is False

    def test_very_long_output(self) -> None:
        v = LengthValidator(max_chars=5000)
        r = v.validate(None, "x" * 10000)
        assert r.valid is False
        assert r.details["char_count"] == 10000

    def test_none_context_handled(self) -> None:
        v = LengthValidator(min_chars=1)
        r = v.validate("input", "output", context=None)
        assert r.valid is True
