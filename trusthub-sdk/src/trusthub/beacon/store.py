"""Beacon store — persistent storage for threat intelligence beacons."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from trusthub.constants import (
    BeaconAlertType,
    DEFAULT_BEACON_DB,
    DEFAULT_KEYSTORE_DIR,
    ThreatSeverity,
)
from trusthub.beacon.models import ThreatBeacon


class BeaconStore:
    """SQLite-backed store for threat intelligence beacons."""

    def __init__(self, path: Path | str | None = None) -> None:
        if path is None:
            path = Path.home() / DEFAULT_KEYSTORE_DIR / DEFAULT_BEACON_DB
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS beacons (
                beacon_id TEXT PRIMARY KEY,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                source_org TEXT NOT NULL,
                source_did TEXT NOT NULL,
                subject_did TEXT,
                subject_skill_id TEXT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                indicators_json TEXT DEFAULT '[]',
                signature TEXT DEFAULT '',
                signature_algorithm TEXT DEFAULT '',
                published_at TEXT NOT NULL,
                expires_at TEXT,
                federation_ids_json TEXT DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS idx_beacons_org ON beacons(source_org);
            CREATE INDEX IF NOT EXISTS idx_beacons_type ON beacons(alert_type);
            CREATE INDEX IF NOT EXISTS idx_beacons_severity ON beacons(severity);
            CREATE INDEX IF NOT EXISTS idx_beacons_subject ON beacons(subject_did);
        """)
        self._conn.commit()

    def store_beacon(self, beacon: ThreatBeacon) -> None:
        """Store a beacon."""
        self._conn.execute(
            """INSERT OR REPLACE INTO beacons
               (beacon_id, alert_type, severity, source_org, source_did,
                subject_did, subject_skill_id, title, description,
                indicators_json, signature, signature_algorithm,
                published_at, expires_at, federation_ids_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                beacon.beacon_id,
                beacon.alert_type.value,
                beacon.severity.value,
                beacon.source_org,
                beacon.source_did,
                beacon.subject_did,
                beacon.subject_skill_id,
                beacon.title,
                beacon.description,
                str(beacon.indicators),
                beacon.signature,
                beacon.signature_algorithm,
                beacon.published_at.isoformat(),
                beacon.expires_at.isoformat() if beacon.expires_at else None,
                str(beacon.federation_ids),
            ),
        )
        self._conn.commit()

    def get_beacon(self, beacon_id: str) -> ThreatBeacon | None:
        """Get a beacon by ID."""
        row = self._conn.execute(
            "SELECT * FROM beacons WHERE beacon_id = ?", (beacon_id,)
        ).fetchone()
        return self._row_to_beacon(row) if row else None

    def get_beacons(
        self,
        alert_type: BeaconAlertType | None = None,
        severity: ThreatSeverity | None = None,
        source_org: str | None = None,
        limit: int = 50,
    ) -> list[ThreatBeacon]:
        """Query beacons with optional filters."""
        query = "SELECT * FROM beacons WHERE 1=1"
        params: list = []

        if alert_type:
            query += " AND alert_type = ?"
            params.append(alert_type.value)
        if severity:
            query += " AND severity = ?"
            params.append(severity.value)
        if source_org:
            query += " AND source_org = ?"
            params.append(source_org)

        query += " ORDER BY published_at DESC LIMIT ?"
        params.append(limit)

        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_beacon(r) for r in rows]

    def get_by_subject(self, subject_did: str) -> list[ThreatBeacon]:
        """Get all beacons related to a specific identity."""
        rows = self._conn.execute(
            "SELECT * FROM beacons WHERE subject_did = ? ORDER BY published_at DESC",
            (subject_did,),
        ).fetchall()
        return [self._row_to_beacon(r) for r in rows]

    def get_stats(self) -> dict:
        """Get beacon statistics."""
        total = self._conn.execute("SELECT COUNT(*) FROM beacons").fetchone()[0]
        by_type = {}
        for row in self._conn.execute(
            "SELECT alert_type, COUNT(*) as cnt FROM beacons GROUP BY alert_type"
        ).fetchall():
            by_type[row["alert_type"]] = row["cnt"]
        by_severity = {}
        for row in self._conn.execute(
            "SELECT severity, COUNT(*) as cnt FROM beacons GROUP BY severity"
        ).fetchall():
            by_severity[row["severity"]] = row["cnt"]
        return {
            "total_beacons": total,
            "by_alert_type": by_type,
            "by_severity": by_severity,
        }

    def _row_to_beacon(self, row: sqlite3.Row) -> ThreatBeacon:
        return ThreatBeacon(
            beacon_id=row["beacon_id"],
            alert_type=BeaconAlertType(row["alert_type"]),
            severity=ThreatSeverity(row["severity"]),
            source_org=row["source_org"],
            source_did=row["source_did"],
            subject_did=row["subject_did"],
            subject_skill_id=row["subject_skill_id"],
            title=row["title"],
            description=row["description"],
            signature=row["signature"],
            signature_algorithm=row["signature_algorithm"],
            published_at=datetime.fromisoformat(row["published_at"]),
            expires_at=datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None,
        )

    def close(self) -> None:
        self._conn.close()
