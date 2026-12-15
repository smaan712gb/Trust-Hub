"""SQLite-backed policy store for dynamic rule management."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from trusthub.constants import DEFAULT_KEYSTORE_DIR, DEFAULT_POLICY_DB, PolicyEffect
from trusthub.policy.models import PolicyRule, PolicySet, Role, RoleBinding


class PolicyStore:
    """Persistent policy storage backed by SQLite.

    Supports CRUD operations for rules and role bindings, and can
    export the current state as a PolicySet for the PolicyEngine.
    """

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            path = Path.home() / DEFAULT_KEYSTORE_DIR / DEFAULT_POLICY_DB
        self._path = Path(path)
        self._init_db()

    def _init_db(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS policy_rules (
                name TEXT PRIMARY KEY,
                subject TEXT NOT NULL,
                action TEXT NOT NULL DEFAULT '*',
                resource TEXT NOT NULL DEFAULT '*',
                effect TEXT NOT NULL DEFAULT 'allow',
                priority INTEGER NOT NULL DEFAULT 100
            );
            CREATE TABLE IF NOT EXISTS policy_roles (
                name TEXT PRIMARY KEY,
                capabilities_json TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE IF NOT EXISTS policy_bindings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                subject TEXT NOT NULL,
                UNIQUE(role, subject)
            );
            CREATE TABLE IF NOT EXISTS policy_config (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(policy_rules)")}
        if "approvals" not in columns:  # a file from before December 2026
            # How many people have to approve; 0 if nobody is asked. Such a rule is saved as
            # "deny", so an older version that reads the file refuses instead of failing
            conn.execute(
                "ALTER TABLE policy_rules ADD COLUMN approvals INTEGER NOT NULL DEFAULT 0"
            )
        for column in ("over INTEGER NOT NULL DEFAULT 0", "minutes INTEGER NOT NULL DEFAULT 60",
                       "after_outside INTEGER NOT NULL DEFAULT 0"):
            # An older version does not know these conditions, so for it the rule always refuses
            if column.split()[0] not in columns:
                conn.execute(f"ALTER TABLE policy_rules ADD COLUMN {column}")
        # Deleting the last rule must not turn a "refuse by default" policy back into none
        for table in ("policy_rules", "policy_roles", "policy_bindings"):
            conn.execute(
                f"CREATE TRIGGER IF NOT EXISTS {table}_edited AFTER INSERT ON {table} "
                "BEGIN INSERT OR IGNORE INTO policy_config VALUES ('edited', '1'); END"
            )
        # Set default effect if not present
        existing = conn.execute(
            "SELECT value FROM policy_config WHERE key = 'default_effect'"
        ).fetchone()
        if not existing:
            conn.execute(
                "INSERT INTO policy_config (key, value) VALUES ('default_effect', 'deny')"
            )
        conn.commit()
        conn.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self._path))

    # --- Rules ---

    def add_rule(self, rule: PolicyRule) -> None:
        """Add or replace a policy rule."""
        asks = rule.effect == PolicyEffect.ASK
        effect = PolicyEffect.DENY if asks else rule.effect
        conn = self._connect()
        conn.execute(
            "INSERT OR REPLACE INTO policy_rules"
            " (name, subject, action, resource, effect, priority, approvals, over,"
            " minutes, after_outside) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (rule.name, rule.subject, rule.action, rule.resource, effect.value,
             rule.priority, rule.approvals if asks else 0, rule.over, rule.minutes,
             rule.after_outside),
        )
        conn.commit()
        conn.close()

    def remove_rule(self, name: str) -> bool:
        """Remove a rule by name. Returns True if it existed."""
        conn = self._connect()
        cursor = conn.execute("DELETE FROM policy_rules WHERE name = ?", (name,))
        conn.commit()
        conn.close()
        return cursor.rowcount > 0

    def list_rules(self) -> list[PolicyRule]:
        """List all stored rules."""
        conn = self._connect()
        rows = conn.execute(
            "SELECT name, subject, action, resource, effect, priority, approvals, over, minutes,"
            " after_outside FROM policy_rules"
        ).fetchall()
        conn.close()
        return [
            PolicyRule(name=r[0], subject=r[1], action=r[2], resource=r[3],
                      effect=PolicyEffect.ASK if r[6] else PolicyEffect(r[4]),
                      priority=r[5], approvals=r[6] or 1, over=r[7], minutes=r[8],
                      after_outside=bool(r[9]))
            for r in rows
        ]

    # --- Roles ---

    def add_role(self, role: Role) -> None:
        """Add or replace a role."""
        conn = self._connect()
        conn.execute(
            "INSERT OR REPLACE INTO policy_roles (name, capabilities_json) VALUES (?, ?)",
            (role.name, json.dumps(role.capabilities)),
        )
        conn.commit()
        conn.close()

    def remove_role(self, name: str) -> bool:
        conn = self._connect()
        cursor = conn.execute("DELETE FROM policy_roles WHERE name = ?", (name,))
        conn.commit()
        conn.close()
        return cursor.rowcount > 0

    def list_roles(self) -> dict[str, Role]:
        conn = self._connect()
        rows = conn.execute("SELECT name, capabilities_json FROM policy_roles").fetchall()
        conn.close()
        return {
            r[0]: Role(name=r[0], capabilities=json.loads(r[1]))
            for r in rows
        }

    # --- Bindings ---

    def add_binding(self, role: str, subject: str) -> None:
        """Add a role-to-subject binding."""
        conn = self._connect()
        conn.execute(
            "INSERT OR IGNORE INTO policy_bindings (role, subject) VALUES (?, ?)",
            (role, subject),
        )
        conn.commit()
        conn.close()

    def remove_binding(self, role: str, subject: str) -> bool:
        conn = self._connect()
        cursor = conn.execute(
            "DELETE FROM policy_bindings WHERE role = ? AND subject = ?",
            (role, subject),
        )
        conn.commit()
        conn.close()
        return cursor.rowcount > 0

    def list_bindings(self) -> list[RoleBinding]:
        conn = self._connect()
        rows = conn.execute("SELECT role, subject FROM policy_bindings").fetchall()
        conn.close()
        # Group by role
        bindings: dict[str, list[str]] = {}
        for role, subject in rows:
            bindings.setdefault(role, []).append(subject)
        return [
            RoleBinding(role=role, subjects=subjects)
            for role, subjects in bindings.items()
        ]

    # --- Config ---

    def set_default_effect(self, effect: PolicyEffect) -> None:
        conn = self._connect()
        conn.execute(
            "INSERT OR REPLACE INTO policy_config (key, value) VALUES ('default_effect', ?)",
            (effect.value,),
        )
        conn.commit()
        conn.close()

    def get_default_effect(self) -> PolicyEffect:
        conn = self._connect()
        row = conn.execute(
            "SELECT value FROM policy_config WHERE key = 'default_effect'"
        ).fetchone()
        conn.close()
        return PolicyEffect(row[0]) if row else PolicyEffect.DENY

    def was_edited(self) -> bool:
        """Whether anyone has ever saved a rule, role or binding here."""
        conn = self._connect()
        row = conn.execute(
            "SELECT EXISTS(SELECT 1 FROM policy_config WHERE key = 'edited')"
            " OR EXISTS(SELECT 1 FROM policy_rules) OR EXISTS(SELECT 1 FROM policy_roles)"
            " OR EXISTS(SELECT 1 FROM policy_bindings)"
        ).fetchone()
        conn.close()
        return bool(row[0])

    # --- Export ---

    def to_policy_set(self) -> PolicySet:
        """Export the current store state as a PolicySet."""
        return PolicySet(
            default_effect=self.get_default_effect(),
            roles=self.list_roles(),
            bindings=self.list_bindings(),
            rules=self.list_rules(),
        )
