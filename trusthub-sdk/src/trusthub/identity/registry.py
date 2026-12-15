"""SQLite-backed DID registry for persistent local storage.

Stores DID documents as JSON in a local SQLite database for
persistence across sessions.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from trusthub.constants import DEFAULT_KEYSTORE_DIR, DEFAULT_REGISTRY_DB
from trusthub.exceptions import DIDNotFoundError
from trusthub.identity.document import TrustHubDIDDocument


class DIDRegistry:
    """Persistent DID document storage backed by SQLite."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            path = Path.home() / DEFAULT_KEYSTORE_DIR / DEFAULT_REGISTRY_DB
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS did_documents (
                    did TEXT PRIMARY KEY,
                    org TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    document_json TEXT NOT NULL,
                    deactivated INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            """)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._path))

    def store(self, document: TrustHubDIDDocument) -> None:
        """Store a DID document in the registry."""
        doc_json = document.model_dump_json(by_alias=True)
        now = datetime.now(timezone.utc).isoformat()

        # Extract org from DID string: did:trusthub:<org>:<id>
        parts = document.id.split(":")
        org = parts[2] if len(parts) >= 4 else "unknown"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO did_documents
                (did, org, entity_type, document_json, deactivated, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document.id,
                    org,
                    document.trust_hub.entity_type.value,
                    doc_json,
                    1 if document.deactivated else 0,
                    now,
                    now,
                ),
            )

    def get(self, did_string: str) -> TrustHubDIDDocument:
        """Retrieve a DID document by DID string."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT document_json, deactivated FROM did_documents WHERE did = ?",
                (did_string,),
            ).fetchone()

        if row is None:
            raise DIDNotFoundError(f"DID not found in registry: {did_string}")

        document = TrustHubDIDDocument.model_validate_json(row[0])
        return document.model_copy(update={"deactivated": bool(row[1])})

    def list_dids(
        self,
        org: str | None = None,
        entity_type: str | None = None,
        include_deactivated: bool = False,
    ) -> list[str]:
        """List DIDs in the registry with optional filters."""
        query = "SELECT did FROM did_documents WHERE 1=1"
        params: list[str | int] = []

        if org:
            query += " AND org = ?"
            params.append(org)
        if entity_type:
            query += " AND entity_type = ?"
            params.append(entity_type)
        if not include_deactivated:
            query += " AND deactivated = 0"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        return [row[0] for row in rows]

    def deactivate(self, did_string: str) -> None:
        """Mark a DID as deactivated."""
        with self._connect() as conn:
            result = conn.execute(
                "UPDATE did_documents SET deactivated = 1, updated_at = ? WHERE did = ?",
                (datetime.now(timezone.utc).isoformat(), did_string),
            )
            if result.rowcount == 0:
                raise DIDNotFoundError(f"DID not found: {did_string}")

    def delete(self, did_string: str) -> None:
        """Permanently delete a DID from the registry."""
        with self._connect() as conn:
            conn.execute("DELETE FROM did_documents WHERE did = ?", (did_string,))

    def count(self, org: str | None = None, include_deactivated: bool = False) -> int:
        """Count DIDs in the registry."""
        query = "SELECT COUNT(*) FROM did_documents WHERE 1=1"
        if not include_deactivated:
            query += " AND deactivated = 0"
        params: list[str] = []
        if org:
            query += " AND org = ?"
            params.append(org)
        with self._connect() as conn:
            return conn.execute(query, params).fetchone()[0]
