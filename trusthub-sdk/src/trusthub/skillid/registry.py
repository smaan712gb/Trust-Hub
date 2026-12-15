"""Skill registry — persistent storage and lookup for skill fingerprints."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from trusthub.constants import DEFAULT_KEYSTORE_DIR, DEFAULT_SKILL_REGISTRY_DB
from trusthub.exceptions import (
    SkillNotFoundError,
    SkillRegistrationError,
    SkillTamperingError,
)
from trusthub.skillid.hasher import SkillHasher
from trusthub.skillid.models import (
    SkillDefinition,
    SkillFingerprint,
    SkillRegistryEntry,
)


class SkillRegistry:
    """Persistent registry for skill fingerprints.

    Stores skill definitions and their content-addressable IDs in SQLite.
    Enables lookup-by-name for slopsquatting detection and verification.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            path = Path.home() / DEFAULT_KEYSTORE_DIR / DEFAULT_SKILL_REGISTRY_DB
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS skills (
                skill_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                provider_did TEXT,
                definition_json TEXT NOT NULL,
                registered_at TEXT NOT NULL,
                verified INTEGER DEFAULT 0,
                trust_score REAL DEFAULT 0.0,
                revoked INTEGER DEFAULT 0,
                revoked_at TEXT,
                revocation_reason TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_skills_name ON skills(name);
            CREATE INDEX IF NOT EXISTS idx_skills_provider ON skills(provider_did);
        """)
        self._conn.commit()

    def register(self, definition: SkillDefinition) -> SkillFingerprint:
        """Register a skill and return its fingerprint.

        If the exact skill_id already exists, returns the existing fingerprint.
        If a different version of the same name exists, registers as a new entry.
        """
        fp = SkillHasher.fingerprint(definition)
        existing = self._conn.execute(
            "SELECT skill_id FROM skills WHERE skill_id = ?", (fp.skill_id,)
        ).fetchone()
        if existing:
            return fp

        try:
            self._conn.execute(
                """INSERT INTO skills
                   (skill_id, name, version, provider_did, definition_json,
                    registered_at, verified, trust_score)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    fp.skill_id,
                    fp.name,
                    fp.version,
                    fp.provider_did,
                    definition.model_dump_json(),
                    fp.registered_at.isoformat(),
                    0,
                    0.0,
                ),
            )
            self._conn.commit()
        except sqlite3.IntegrityError as e:
            raise SkillRegistrationError(f"Failed to register skill: {e}") from e
        return fp

    def lookup(self, skill_id: str) -> SkillRegistryEntry:
        """Look up a skill by its content-addressable ID."""
        row = self._conn.execute(
            "SELECT * FROM skills WHERE skill_id = ?", (skill_id,)
        ).fetchone()
        if not row:
            raise SkillNotFoundError(f"Skill {skill_id} not found")
        return self._row_to_entry(row)

    def lookup_by_name(self, name: str) -> list[SkillRegistryEntry]:
        """Look up all versions of a skill by name.

        Useful for slopsquatting detection — if an agent claims to use
        "web_search" but provides a definition that doesn't match any
        registered "web_search" skill, it may be a malicious substitute.
        """
        rows = self._conn.execute(
            "SELECT * FROM skills WHERE name = ? ORDER BY registered_at DESC", (name,)
        ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def verify_skill(self, definition: SkillDefinition) -> SkillFingerprint:
        """Verify a skill against the registry.

        Returns the fingerprint if the skill matches a registered entry.
        Raises SkillTamperingError if the name exists but the hash doesn't match.
        Raises SkillNotFoundError if the skill isn't registered at all.
        """
        computed_id = SkillHasher.compute_skill_id(definition)
        row = self._conn.execute(
            "SELECT * FROM skills WHERE skill_id = ?", (computed_id,)
        ).fetchone()
        if row:
            if row["revoked"]:
                raise SkillTamperingError(
                    f"Skill {definition.name} (id={computed_id[:16]}...) has been revoked: "
                    f"{row['revocation_reason']}"
                )
            return self._row_to_entry(row).fingerprint

        # Check if the name exists with a different hash — potential slopsquatting
        same_name = self._conn.execute(
            "SELECT skill_id FROM skills WHERE name = ? AND revoked = 0",
            (definition.name,),
        ).fetchall()
        if same_name:
            raise SkillTamperingError(
                f"Skill '{definition.name}' exists in registry but with different "
                f"fingerprint. Expected one of: {[r['skill_id'][:16] for r in same_name]}. "
                f"Got: {computed_id[:16]}. Possible slopsquatting attack."
            )
        raise SkillNotFoundError(f"Skill '{definition.name}' not found in registry")

    def revoke(self, skill_id: str, reason: str) -> None:
        """Revoke a skill registration."""
        row = self._conn.execute(
            "SELECT skill_id FROM skills WHERE skill_id = ?", (skill_id,)
        ).fetchone()
        if not row:
            raise SkillNotFoundError(f"Skill {skill_id} not found")
        self._conn.execute(
            "UPDATE skills SET revoked = 1, revoked_at = ?, revocation_reason = ? WHERE skill_id = ?",
            (datetime.now(timezone.utc).isoformat(), reason, skill_id),
        )
        self._conn.commit()

    def list_all(self, include_revoked: bool = False) -> list[SkillRegistryEntry]:
        """List all registered skills."""
        if include_revoked:
            rows = self._conn.execute("SELECT * FROM skills ORDER BY registered_at DESC").fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM skills WHERE revoked = 0 ORDER BY registered_at DESC"
            ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def _row_to_entry(self, row: sqlite3.Row) -> SkillRegistryEntry:
        definition = SkillDefinition.model_validate_json(row["definition_json"])
        fingerprint = SkillFingerprint(
            skill_id=row["skill_id"],
            name=row["name"],
            version=row["version"],
            provider_did=row["provider_did"],
            registered_at=datetime.fromisoformat(row["registered_at"]),
            verified=bool(row["verified"]),
            trust_score=row["trust_score"],
        )
        return SkillRegistryEntry(
            fingerprint=fingerprint,
            definition=definition,
            revoked=bool(row["revoked"]),
            revoked_at=datetime.fromisoformat(row["revoked_at"]) if row["revoked_at"] else None,
            revocation_reason=row["revocation_reason"],
        )

    def close(self) -> None:
        self._conn.close()
