"""Tests for AuditTrail and AuditEntry."""

from __future__ import annotations

import pytest

from pyaigov.comply import AuditEntry, AuditTrail


def test_audit_log_and_query(tmp_path):
    trail = AuditTrail(storage=f"sqlite:///{tmp_path}/audit.db")
    entry_id = trail.log(
        action="risk_score",
        input_hash="sha256:abc123",
        output={"risk": "HIGH", "score": 0.92},
        model_version="v2.3.1",
        explanation="amount=0.4, frequency=0.3",
        user_id="analyst_42",
    )
    assert entry_id is not None
    entries = trail.query(action="risk_score")
    assert len(entries) == 1
    assert entries[0].user_id == "analyst_42"


def test_audit_verify_integrity(tmp_path):
    trail = AuditTrail(storage=f"sqlite:///{tmp_path}/audit.db")
    trail.log(action="a", input_hash="h1", output={}, model_version="v1", explanation="", user_id="u1")
    trail.log(action="b", input_hash="h2", output={}, model_version="v1", explanation="", user_id="u1")
    assert trail.verify_integrity() is True


def test_audit_tamper_detection(tmp_path):
    """Review Focus #3: detect tampered entries."""
    import sqlite3

    db_path = f"{tmp_path}/audit.db"
    trail = AuditTrail(storage=f"sqlite:///{db_path}")
    trail.log(action="a", input_hash="h1", output={"x": 1}, model_version="v1", explanation="", user_id="u1")
    trail.log(action="b", input_hash="h2", output={"x": 2}, model_version="v1", explanation="", user_id="u1")
    # Tamper with first entry
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE audit_entries SET action='tampered' WHERE rowid=1")
    conn.commit()
    conn.close()
    assert trail.verify_integrity() is False


def test_audit_query_by_date(tmp_path):
    from datetime import datetime, timedelta, timezone

    trail = AuditTrail(storage=f"sqlite:///{tmp_path}/audit.db")
    trail.log(action="a", input_hash="h", output={}, model_version="v1", explanation="", user_id="u")
    future = datetime.now(timezone.utc) + timedelta(days=1)
    entries = trail.query(start=future)
    assert len(entries) == 0


def test_audit_entry_is_frozen(tmp_path):
    trail = AuditTrail(storage=f"sqlite:///{tmp_path}/audit.db")
    trail.log(action="x", input_hash="h", output={"k": "v"}, model_version="v1", explanation="e", user_id="u")
    entries = trail.query()
    entry = entries[0]
    assert isinstance(entry, AuditEntry)
    with pytest.raises((AttributeError, TypeError)):
        entry.action = "mutated"  # type: ignore[misc]


def test_audit_query_by_user(tmp_path):
    trail = AuditTrail(storage=f"sqlite:///{tmp_path}/audit.db")
    trail.log(action="a", input_hash="h1", output={}, model_version="v1", explanation="", user_id="alice")
    trail.log(action="b", input_hash="h2", output={}, model_version="v1", explanation="", user_id="bob")
    entries = trail.query(user_id="alice")
    assert len(entries) == 1
    assert entries[0].user_id == "alice"


def test_audit_log_with_metadata(tmp_path):
    trail = AuditTrail(storage=f"sqlite:///{tmp_path}/audit.db")
    entry_id = trail.log(
        action="predict",
        input_hash="h",
        output={"score": 0.7},
        model_version="v1",
        explanation="",
        user_id="u",
        metadata={"region": "EU", "product": "loan"},
    )
    assert entry_id is not None
    entries = trail.query()
    assert len(entries) == 1


def test_audit_entry_has_chain_hash(tmp_path):
    trail = AuditTrail(storage=f"sqlite:///{tmp_path}/audit.db")
    trail.log(action="a", input_hash="h1", output={}, model_version="v1", explanation="", user_id="u")
    trail.log(action="b", input_hash="h2", output={}, model_version="v1", explanation="", user_id="u")
    entries = trail.query()
    assert len(entries) == 2
    assert entries[0].chain_hash != ""
    assert entries[1].chain_hash != ""
    assert entries[0].chain_hash != entries[1].chain_hash


def test_audit_empty_trail_integrity(tmp_path):
    trail = AuditTrail(storage=f"sqlite:///{tmp_path}/audit.db")
    assert trail.verify_integrity() is True


def test_audit_trail_invalid_uri():
    with pytest.raises(ValueError, match="sqlite"):
        AuditTrail("postgres://invalid")
