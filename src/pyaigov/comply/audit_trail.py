"""Immutable audit trail for AI governance using SQLite.

Provides a tamper-evident, append-only log of AI model actions with
cryptographic chaining via SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

# Genesis hash used as the previous_chain_hash for the very first entry.
_GENESIS_HASH = "0" * 64


def _compute_chain_hash(previous_chain_hash: str, entry_data: dict[str, Any]) -> str:
    """Compute SHA-256(previous_chain_hash + json(entry_data))."""
    serialized = previous_chain_hash + json.dumps(entry_data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _entry_data_for_hashing(
    entry_id: str,
    timestamp: str,
    action: str,
    input_hash: str,
    output: dict[str, Any],
    model_version: str,
    explanation: str,
    user_id: str,
    metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build the canonical entry dict used in chain hash computation."""
    return {
        "id": entry_id,
        "timestamp": timestamp,
        "action": action,
        "input_hash": input_hash,
        "output": output,
        "model_version": model_version,
        "explanation": explanation,
        "user_id": user_id,
        "metadata": metadata,
    }


@dataclass(frozen=True)
class AuditEntry:
    """An immutable audit trail entry.

    Attributes
    ----------
    id:
        Unique entry identifier (UUID4).
    timestamp:
        UTC datetime when the entry was logged.
    action:
        Name of the action performed (e.g. "risk_score").
    input_hash:
        Hash of the model input (caller-provided).
    output:
        Model output as a dictionary.
    model_version:
        Version identifier of the model.
    explanation:
        Human-readable explanation of the decision.
    user_id:
        Identifier of the user or system that triggered the action.
    chain_hash:
        SHA-256 chain hash linking this entry to its predecessor.
    metadata:
        Optional additional metadata dict.
    """

    id: str
    timestamp: datetime
    action: str
    input_hash: str
    output: dict[str, Any]
    model_version: str
    explanation: str
    user_id: str
    chain_hash: str
    metadata: dict[str, Any] | None = None


_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit_entries (
    id           TEXT    NOT NULL PRIMARY KEY,
    timestamp    TEXT    NOT NULL,
    action       TEXT    NOT NULL,
    input_hash   TEXT    NOT NULL,
    output_json  TEXT    NOT NULL,
    model_version TEXT   NOT NULL,
    explanation  TEXT    NOT NULL,
    user_id      TEXT    NOT NULL,
    chain_hash   TEXT    NOT NULL,
    metadata_json TEXT
)
"""


class AuditTrail:
    """Tamper-evident audit trail backed by SQLite.

    Parameters
    ----------
    storage:
        SQLite connection string in the form ``sqlite:///path/to/file.db``.
        Pass ``sqlite:///:memory:`` for an in-memory database.
    """

    def __init__(self, storage: str) -> None:
        if storage.startswith("sqlite:///"):
            db_path = storage[len("sqlite:///") :]
        else:
            raise ValueError(f"Unsupported storage URI: {storage!r}. Use 'sqlite:///path/to/db'.")
        self._db_path = db_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        # Note: creates a new connection per operation. For high-throughput
        # use, consider connection pooling.
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(_CREATE_TABLE_SQL)
            conn.commit()

    def _get_last_chain_hash(self, conn: sqlite3.Connection) -> str:
        row = conn.execute("SELECT chain_hash FROM audit_entries ORDER BY rowid DESC LIMIT 1").fetchone()
        return row["chain_hash"] if row else _GENESIS_HASH

    def log(
        self,
        action: str,
        input_hash: str,
        output: dict[str, Any],
        model_version: str,
        explanation: str,
        user_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Append a new entry to the audit trail.

        Returns
        -------
        str
            The UUID of the newly created entry.
        """
        entry_id = str(uuid.uuid4())
        timestamp_str = datetime.now(timezone.utc).isoformat()

        entry_data = _entry_data_for_hashing(
            entry_id=entry_id,
            timestamp=timestamp_str,
            action=action,
            input_hash=input_hash,
            output=output,
            model_version=model_version,
            explanation=explanation,
            user_id=user_id,
            metadata=metadata,
        )

        with self._connect() as conn:
            previous_chain_hash = self._get_last_chain_hash(conn)
            chain_hash = _compute_chain_hash(previous_chain_hash, entry_data)
            conn.execute(
                """
                INSERT INTO audit_entries
                    (id, timestamp, action, input_hash, output_json,
                     model_version, explanation, user_id, chain_hash, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    timestamp_str,
                    action,
                    input_hash,
                    json.dumps(output, separators=(",", ":")),
                    model_version,
                    explanation,
                    user_id,
                    chain_hash,
                    json.dumps(metadata, separators=(",", ":")) if metadata is not None else None,
                ),
            )
            conn.commit()

        return entry_id

    def verify_integrity(self) -> bool:
        """Verify the cryptographic chain integrity of the audit trail.

        Returns
        -------
        bool
            ``True`` if all chain hashes are consistent; ``False`` if any
            entry has been tampered with.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, action, input_hash, output_json,
                       model_version, explanation, user_id, chain_hash, metadata_json
                FROM audit_entries
                ORDER BY rowid ASC
                """
            ).fetchall()

        if not rows:
            return True

        previous_chain_hash = _GENESIS_HASH
        for row in rows:
            metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else None
            entry_data = _entry_data_for_hashing(
                entry_id=row["id"],
                timestamp=row["timestamp"],
                action=row["action"],
                input_hash=row["input_hash"],
                output=json.loads(row["output_json"]),
                model_version=row["model_version"],
                explanation=row["explanation"],
                user_id=row["user_id"],
                metadata=metadata,
            )
            expected_hash = _compute_chain_hash(previous_chain_hash, entry_data)
            if expected_hash != row["chain_hash"]:
                return False
            previous_chain_hash = row["chain_hash"]

        return True

    def query(
        self,
        action: str | None = None,
        user_id: str | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> list[AuditEntry]:
        """Query audit entries with optional filters.

        Parameters
        ----------
        action:
            Filter by action name (exact match).
        user_id:
            Filter by user identifier (exact match).
        start:
            Only return entries at or after this UTC datetime.
        end:
            Only return entries at or before this UTC datetime.

        Returns
        -------
        list[AuditEntry]
            Matching entries in chronological order.
        """
        clauses: list[str] = []
        params: list[Any] = []

        if action is not None:
            clauses.append("action = ?")
            params.append(action)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)
        if start is not None:
            clauses.append("timestamp >= ?")
            params.append(start.isoformat())
        if end is not None:
            clauses.append("timestamp <= ?")
            params.append(end.isoformat())

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            SELECT id, timestamp, action, input_hash, output_json,
                   model_version, explanation, user_id, chain_hash, metadata_json
            FROM audit_entries
            {where}
            ORDER BY rowid ASC
        """

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        entries: list[AuditEntry] = []
        for row in rows:
            metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else None
            entries.append(
                AuditEntry(
                    id=row["id"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    action=row["action"],
                    input_hash=row["input_hash"],
                    output=json.loads(row["output_json"]),
                    model_version=row["model_version"],
                    explanation=row["explanation"],
                    user_id=row["user_id"],
                    chain_hash=row["chain_hash"],
                    metadata=metadata,
                )
            )
        return entries
