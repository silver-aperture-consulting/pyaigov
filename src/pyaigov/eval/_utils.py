"""Shared utilities for the eval subpackage."""

from __future__ import annotations


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on whitespace -- no external deps."""
    return text.lower().split()
