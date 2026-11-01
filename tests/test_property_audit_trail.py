"""Property-based tests for AuditTrail using hypothesis.

Properties verified:
- verify_integrity always True after arbitrary sequence of log() calls
- query returns all logged entries when unfiltered
- entry IDs are unique
- chain hashes are unique
"""

from __future__ import annotations

import contextlib
import os
import tempfile

from hypothesis import given, settings
from hypothesis import strategies as st

from pyaigov.comply import AuditTrail

# Strategy for log entries — keep alphabet simple to avoid encoding issues
log_entry = st.fixed_dictionaries(
    {
        "action": st.text(min_size=1, max_size=20, alphabet="abcdefghijklmnopqrstuvwxyz0123456789"),
        "input_hash": st.text(min_size=1, max_size=20, alphabet="abcdef0123456789"),
        "model_version": st.text(min_size=1, max_size=10, alphabet="v0123456789."),
        "explanation": st.text(min_size=0, max_size=50, alphabet="abcdefghijklmnopqrstuvwxyz "),
        "user_id": st.text(min_size=1, max_size=10, alphabet="abcdefghijklmnopqrstuvwxyz0123456789"),
    }
)


def _make_trail() -> tuple[AuditTrail, str]:
    """Create an AuditTrail with a temp file that the caller manages."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    trail = AuditTrail(storage=f"sqlite:///{path}")
    return trail, path


def _cleanup(path: str) -> None:
    """Best-effort cleanup of the temp database."""
    with contextlib.suppress(OSError):
        os.unlink(path)


@given(entries=st.lists(log_entry, min_size=1, max_size=10))
@settings(max_examples=30, deadline=None)
def test_integrity_always_holds(entries: list[dict[str, str]]) -> None:
    """verify_integrity() must return True after any sequence of valid log() calls."""
    trail, path = _make_trail()
    try:
        for entry in entries:
            trail.log(
                action=entry["action"],
                input_hash=entry["input_hash"],
                output={"data": "value"},
                model_version=entry["model_version"],
                explanation=entry["explanation"],
                user_id=entry["user_id"],
            )
        assert trail.verify_integrity() is True
    finally:
        _cleanup(path)


@given(entries=st.lists(log_entry, min_size=1, max_size=10))
@settings(max_examples=30, deadline=None)
def test_query_returns_all_entries(entries: list[dict[str, str]]) -> None:
    """Unfiltered query must return exactly as many entries as were logged."""
    trail, path = _make_trail()
    try:
        for entry in entries:
            trail.log(
                action=entry["action"],
                input_hash=entry["input_hash"],
                output={},
                model_version=entry["model_version"],
                explanation=entry["explanation"],
                user_id=entry["user_id"],
            )
        results = trail.query()
        assert len(results) == len(entries)
    finally:
        _cleanup(path)


@given(entries=st.lists(log_entry, min_size=2, max_size=10))
@settings(max_examples=30, deadline=None)
def test_entry_ids_are_unique(entries: list[dict[str, str]]) -> None:
    """Every entry must have a unique ID."""
    trail, path = _make_trail()
    try:
        ids = []
        for entry in entries:
            eid = trail.log(
                action=entry["action"],
                input_hash=entry["input_hash"],
                output={},
                model_version=entry["model_version"],
                explanation=entry["explanation"],
                user_id=entry["user_id"],
            )
            ids.append(eid)
        assert len(set(ids)) == len(ids)
    finally:
        _cleanup(path)


@given(entries=st.lists(log_entry, min_size=2, max_size=10))
@settings(max_examples=30, deadline=None)
def test_chain_hashes_are_unique(entries: list[dict[str, str]]) -> None:
    """Every entry must have a unique chain hash."""
    trail, path = _make_trail()
    try:
        for entry in entries:
            trail.log(
                action=entry["action"],
                input_hash=entry["input_hash"],
                output={},
                model_version=entry["model_version"],
                explanation=entry["explanation"],
                user_id=entry["user_id"],
            )
        results = trail.query()
        hashes = [r.chain_hash for r in results]
        assert len(set(hashes)) == len(hashes)
    finally:
        _cleanup(path)
