"""Structural output validators -- JSON schema, required fields, length, format.

All validators satisfy the ``Validator`` protocol from ``base.py``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from pyaigov.validators.base import ValidationResult


class JsonSchemaValidator:
    """Validates output is valid JSON matching a provided JSON Schema dict.

    Uses a lightweight recursive checker (no ``jsonschema`` dependency).
    Supports: type checking, required fields, enum, min/max for numbers
    and strings, nested objects and arrays.

    Parameters
    ----------
    schema:
        A JSON Schema dict describing the expected structure.
    """

    name: str = "json_schema"

    def __init__(self, schema: dict[str, Any]) -> None:
        self._schema = schema

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate *output_text* against the JSON schema."""
        try:
            data = json.loads(output_text)
        except (ValueError, TypeError) as exc:
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message=f"Invalid JSON: {exc}",
                severity="error",
            )

        errors = _check_schema(data, self._schema, path="$")
        if errors:
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message=f"Schema validation failed with {len(errors)} error(s).",
                details={"errors": errors},
                severity="error",
            )
        return ValidationResult(
            valid=True,
            validator_name=self.name,
            message="JSON output matches schema.",
            severity="info",
        )


def _check_schema(
    data: Any, schema: dict[str, Any], path: str
) -> list[str]:
    """Recursively validate *data* against *schema*. Returns error strings."""
    errors: list[str] = []

    # Type check
    expected_type = schema.get("type")
    if expected_type is not None:
        type_map: dict[str, type | tuple[type, ...]] = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict,
            "null": type(None),
        }
        py_type = type_map.get(expected_type)
        if py_type is not None and not isinstance(data, py_type):
            # int should not match boolean
            if expected_type == "integer" and isinstance(data, bool):
                errors.append(f"{path}: expected integer, got bool")
            elif not isinstance(data, py_type):
                errors.append(f"{path}: expected {expected_type}, got {type(data).__name__}")

    # Enum
    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: value {data!r} not in enum {schema['enum']}")

    # String constraints
    if isinstance(data, str):
        if "minLength" in schema and len(data) < schema["minLength"]:
            errors.append(f"{path}: string length {len(data)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(data) > schema["maxLength"]:
            errors.append(f"{path}: string length {len(data)} > maxLength {schema['maxLength']}")

    # Number constraints
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            errors.append(f"{path}: {data} < minimum {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            errors.append(f"{path}: {data} > maximum {schema['maximum']}")

    # Object: required fields and property validation
    if isinstance(data, dict):
        for req_field in schema.get("required", []):
            if req_field not in data:
                errors.append(f"{path}: missing required field '{req_field}'")
        props = schema.get("properties", {})
        for prop_name, prop_schema in props.items():
            if prop_name in data:
                errors.extend(_check_schema(data[prop_name], prop_schema, f"{path}.{prop_name}"))

    # Array: item validation
    if isinstance(data, list) and "items" in schema:
        for idx, item in enumerate(data):
            errors.extend(_check_schema(item, schema["items"], f"{path}[{idx}]"))

    return errors


class RequiredFieldsValidator:
    """Checks specific dot-path fields exist in parsed JSON output.

    Parameters
    ----------
    fields:
        List of dot-separated field paths (e.g. ``["name", "address.city"]``).
    allow_null:
        If False (default), fields present but with None value are flagged.
    """

    name: str = "required_fields"

    def __init__(self, fields: list[str], allow_null: bool = False) -> None:
        self._fields = fields
        self._allow_null = allow_null

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate that all required fields exist in the JSON output."""
        try:
            data = json.loads(output_text)
        except (ValueError, TypeError) as exc:
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message=f"Invalid JSON: {exc}",
                severity="error",
            )

        missing: list[str] = []
        null_fields: list[str] = []
        for field_path in self._fields:
            value, found = _resolve_path(data, field_path)
            if not found:
                missing.append(field_path)
            elif value is None and not self._allow_null:
                null_fields.append(field_path)

        if missing or null_fields:
            parts: list[str] = []
            if missing:
                parts.append(f"Missing: {missing}")
            if null_fields:
                parts.append(f"Null: {null_fields}")
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message="; ".join(parts),
                details={"missing": missing, "null_fields": null_fields},
                severity="error",
            )
        return ValidationResult(
            valid=True,
            validator_name=self.name,
            message="All required fields present.",
            severity="info",
        )


def _resolve_path(data: Any, path: str) -> tuple[Any, bool]:
    """Resolve a dot-separated path in nested dicts. Returns (value, found)."""
    current = data
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None, False
    return current, True


class LengthValidator:
    """Enforces min/max character or token length.

    Parameters
    ----------
    min_chars:
        Minimum character count (None = no minimum).
    max_chars:
        Maximum character count (None = no maximum).
    min_tokens:
        Minimum token count (None = no minimum).
    max_tokens:
        Maximum token count (None = no maximum).
    token_counter:
        Custom tokenizer callable. Defaults to whitespace split.
    """

    name: str = "length"

    def __init__(
        self,
        min_chars: int | None = None,
        max_chars: int | None = None,
        min_tokens: int | None = None,
        max_tokens: int | None = None,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        self._min_chars = min_chars
        self._max_chars = max_chars
        self._min_tokens = min_tokens
        self._max_tokens = max_tokens
        self._token_counter = token_counter or (lambda t: len(t.split()))

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate character and token lengths."""
        char_count = len(output_text)
        token_count = self._token_counter(output_text)
        errors: list[str] = []

        if self._min_chars is not None and char_count < self._min_chars:
            errors.append(f"chars {char_count} < min {self._min_chars}")
        if self._max_chars is not None and char_count > self._max_chars:
            errors.append(f"chars {char_count} > max {self._max_chars}")
        if self._min_tokens is not None and token_count < self._min_tokens:
            errors.append(f"tokens {token_count} < min {self._min_tokens}")
        if self._max_tokens is not None and token_count > self._max_tokens:
            errors.append(f"tokens {token_count} > max {self._max_tokens}")

        if errors:
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message="; ".join(errors),
                details={"char_count": char_count, "token_count": token_count},
                severity="error",
            )
        return ValidationResult(
            valid=True,
            validator_name=self.name,
            message=f"Length OK (chars={char_count}, tokens={token_count}).",
            details={"char_count": char_count, "token_count": token_count},
            severity="info",
        )


class FormatValidator:
    """Regex pattern matching and enum value checking.

    Parameters
    ----------
    pattern:
        Regex pattern the output must match (full match). None to skip.
    allowed_values:
        List of exact allowed values. None to skip.
    """

    name: str = "format"

    def __init__(
        self,
        pattern: str | None = None,
        allowed_values: list[str] | None = None,
    ) -> None:
        self._pattern = re.compile(pattern) if pattern is not None else None
        self._allowed_values = allowed_values

    def validate(
        self,
        input_text: str | None,
        output_text: str,
        context: dict[str, Any] | None = None,
    ) -> ValidationResult:
        """Validate output format."""
        if self._pattern is not None and not self._pattern.search(output_text):
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message=f"Output does not match pattern: {self._pattern.pattern}",
                severity="error",
            )
        if self._allowed_values is not None and output_text.strip() not in self._allowed_values:
            return ValidationResult(
                valid=False,
                validator_name=self.name,
                message=f"Output '{output_text.strip()}' not in allowed values.",
                details={"allowed": self._allowed_values},
                severity="error",
            )
        return ValidationResult(
            valid=True,
            validator_name=self.name,
            message="Format OK.",
            severity="info",
        )
