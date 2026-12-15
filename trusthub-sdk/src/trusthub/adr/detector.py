"""Behavior monitor — runtime behavioral analysis for humans and agents."""

from __future__ import annotations

import json
import math
import sqlite3
import threading
from collections import Counter
from datetime import datetime, timezone, timedelta
from functools import wraps
from pathlib import Path

from trusthub.constants import (
    BehaviorEventType,
    DEFAULT_ADR_DB,
    ADR_BASELINE_MAX_EVENTS,
    ADR_EVENT_RETENTION_DAYS,
    ADR_MIN_BASELINE_EVENTS,
    ADR_MIN_BASELINE_WINDOWS,
    ADR_REFUSALS_PER_WINDOW,
    DEFAULT_ANOMALY_THRESHOLD,
    DEFAULT_BEHAVIOR_WINDOW_SECONDS,
    DEFAULT_KEYSTORE_DIR,
    DEFAULT_MAX_EVENTS_PER_WINDOW,
    EntityType,
    ResponseAction,
    ThreatSeverity,
    ThreatType,
)
from trusthub.exceptions import AgentQuarantinedError
from trusthub.adr.models import (
    BehaviorBaseline,
    BehaviorEvent,
    BehaviorProfile,
    ThreatAlert,
)


# Events that are inherently suspicious
_THREAT_EVENT_MAP: dict[BehaviorEventType, ThreatType] = {
    BehaviorEventType.CONTEXT_INJECTION_ATTEMPT: ThreatType.CONTEXT_INJECTION,
    BehaviorEventType.DATA_EXFILTRATION_ATTEMPT: ThreatType.DATA_EXFILTRATION,
    BehaviorEventType.PRIVILEGE_ESCALATION_ATTEMPT: ThreatType.PRIVILEGE_ESCALATION,
    BehaviorEventType.SHADOW_ESCAPE_ATTEMPT: ThreatType.SHADOW_ESCAPE,
}

# Severity mapping for direct-threat events
_THREAT_SEVERITY: dict[ThreatType, ThreatSeverity] = {
    ThreatType.CONTEXT_INJECTION: ThreatSeverity.HIGH,
    ThreatType.DATA_EXFILTRATION: ThreatSeverity.CRITICAL,
    ThreatType.PRIVILEGE_ESCALATION: ThreatSeverity.HIGH,
    ThreatType.SHADOW_ESCAPE: ThreatSeverity.CRITICAL,
    ThreatType.IDENTITY_SPOOFING: ThreatSeverity.CRITICAL,
    ThreatType.CREDENTIAL_STUFFING: ThreatSeverity.HIGH,
    ThreatType.BRUTE_FORCE: ThreatSeverity.MEDIUM,
    ThreatType.SESSION_HIJACK: ThreatSeverity.HIGH,
    ThreatType.ANOMALOUS_BEHAVIOR: ThreatSeverity.MEDIUM,
    ThreatType.SKILL_TAMPERING: ThreatSeverity.HIGH,
    ThreatType.UNAUTHORIZED_DELEGATION: ThreatSeverity.MEDIUM,
    ThreatType.REPLAY_ATTACK: ThreatSeverity.HIGH,
    ThreatType.RATE_ABUSE: ThreatSeverity.LOW,
    ThreatType.SOCIAL_ENGINEERING: ThreatSeverity.HIGH,
}

# Recommended actions by severity
_SEVERITY_ACTION: dict[ThreatSeverity, ResponseAction] = {
    ThreatSeverity.LOW: ResponseAction.LOG_ONLY,
    ThreatSeverity.MEDIUM: ResponseAction.ALERT,
    ThreatSeverity.HIGH: ResponseAction.BLOCK_REQUEST,
    ThreatSeverity.CRITICAL: ResponseAction.QUARANTINE,
}


# Profiles are rebuilt from the database, so dropping one from memory loses nothing.
_MAX_PROFILES_IN_MEMORY = 5_000
_PRUNE_EVERY_EVENTS = 500
_MAX_BYTES = 1024**3


def one_at_a_time(method):
    """Agents run in many threads, and all of them share one database connection."""

    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return locked


class BehaviorMonitor:
    """Monitors behavioral patterns for all identity types.

    Applies the same detection pipeline to humans, agents, organizations,
    and orchestrators. The anomaly scoring adapts to each identity's
    individual baseline.

    Events, alerts and quarantines are stored, and profiles are rebuilt from them, so
    detection carries on after a restart. The baseline is learned automatically from
    events older than the current window; until an identity has enough history the
    anomaly score stays 0 and only the fixed rules apply.
    """

    def __init__(
        self,
        path: Path | str | None = None,
        window_seconds: int = DEFAULT_BEHAVIOR_WINDOW_SECONDS,
        anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
        max_events_per_window: int = DEFAULT_MAX_EVENTS_PER_WINDOW,
    ) -> None:
        if path is None:
            path = Path.home() / DEFAULT_KEYSTORE_DIR / DEFAULT_ADR_DB
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._window_seconds = window_seconds
        self._anomaly_threshold = anomaly_threshold
        self._max_events_per_window = max_events_per_window
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        # One flush per event is slow enough to hold up the server during a large report
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.row_factory = sqlite3.Row
        self._init_db()
        self._profiles: dict[str, BehaviorProfile] = {}
        self._baseline_at: dict[str, datetime] = {}
        self._events_since_prune = 0

    def _init_db(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS behavior_events (
                event_id TEXT PRIMARY KEY,
                identity_did TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                event_type TEXT NOT NULL,
                resource TEXT DEFAULT '',
                details_json TEXT DEFAULT '{}',
                ip_address TEXT,
                user_agent TEXT,
                timestamp TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_events_did ON behavior_events(identity_did);
            CREATE INDEX IF NOT EXISTS idx_events_did_ts
                ON behavior_events(identity_did, timestamp);
            CREATE INDEX IF NOT EXISTS idx_events_ts ON behavior_events(timestamp);

            CREATE TABLE IF NOT EXISTS threat_alerts (
                alert_id TEXT PRIMARY KEY,
                identity_did TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                threat_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                confidence REAL NOT NULL,
                description TEXT NOT NULL,
                evidence_json TEXT DEFAULT '[]',
                recommended_action TEXT NOT NULL,
                timestamp TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_alerts_did ON threat_alerts(identity_did);

            CREATE TABLE IF NOT EXISTS quarantined_identities (
                identity_did TEXT PRIMARY KEY,
                quarantined_at TEXT NOT NULL,
                reason TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS quarantine_releases (
                identity_did TEXT PRIMARY KEY,
                released_at TEXT NOT NULL
            );
        """)
        self._conn.commit()

    @one_at_a_time
    def record_event(self, event: BehaviorEvent) -> ThreatAlert | None:
        """Record a behavioral event and run threat detection.

        Returns a ThreatAlert if a threat is detected, None otherwise.
        Raises AgentQuarantinedError if the identity is quarantined.
        """
        # Check quarantine
        if self._is_quarantined(event.identity_did):
            raise AgentQuarantinedError(
                f"Identity {event.identity_did} is quarantined"
            )

        # Load the profile first, so a rebuilt one does not count this event twice
        profile = self._get_or_create_profile(event.identity_did, event.entity_type)

        # Persist event
        self._conn.execute(
            """INSERT INTO behavior_events
               (event_id, identity_did, entity_type, event_type, resource,
                details_json, ip_address, user_agent, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.identity_did,
                event.entity_type.value,
                event.event_type.value,
                event.resource,
                json.dumps(event.details),
                event.ip_address,
                event.user_agent,
                event.timestamp.isoformat(),
            ),
        )
        self._conn.commit()

        self._prune_old_events()

        # Update in-memory profile
        profile.recent_events.append(event)
        self._trim_to_window(profile)
        profile.last_updated = datetime.now(timezone.utc)
        self._refresh_baseline(event.identity_did)

        # Run detection pipeline
        alert = self._detect_threats(event, profile)
        if alert:
            self._persist_alert(alert)
        return alert

    @one_at_a_time
    def get_profile(self, identity_did: str) -> BehaviorProfile | None:
        """Get the behavior profile for an identity, rebuilding it after a restart."""
        if identity_did not in self._profiles:
            row = self._conn.execute(
                "SELECT entity_type FROM behavior_events WHERE identity_did = ? "
                "ORDER BY timestamp DESC LIMIT 1",
                (identity_did,),
            ).fetchone()
            if row is None:
                return None
            self._get_or_create_profile(identity_did, EntityType(row["entity_type"]))
        return self._profiles[identity_did]

    @one_at_a_time
    def score_event(self, event: BehaviorEvent) -> float:
        """Score an event against the identity's baseline without recording it."""
        profile = self.get_profile(event.identity_did)
        if profile is None:
            return 0.0
        self._trim_to_window(profile)
        self._refresh_baseline(event.identity_did)
        return self._compute_anomaly_score(
            event, profile.model_copy(
                update={"recent_events": [*profile.recent_events, event]}
            )
        )

    @one_at_a_time
    def list_identities(self, limit: int = 50) -> list[dict]:
        """Summarize monitored identities, most recently active first."""
        rows = self._conn.execute(
            """SELECT identity_did, COUNT(*) AS total_events, MAX(timestamp) AS last_activity
               FROM behavior_events GROUP BY identity_did
               ORDER BY last_activity DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        result = []
        for row in rows:
            profile = self.get_profile(row["identity_did"])
            if profile is None:
                continue
            result.append({
                "identity_did": row["identity_did"],
                "entity_type": profile.entity_type.value,
                "total_events": row["total_events"],
                "last_activity": row["last_activity"],
                "anomaly_score": profile.anomaly_score,
                "baseline_ready": profile.baseline.is_ready,
                "quarantined": self._is_quarantined(row["identity_did"]),
            })
        return result

    @one_at_a_time
    def count_serious_alerts(self, identity_did: str, hours: int = 24) -> int:
        """Count recent high and critical alerts since the identity was last released."""
        since = (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()
        released = self._conn.execute(
            "SELECT released_at FROM quarantine_releases WHERE identity_did = ?",
            (identity_did,),
        ).fetchone()
        if released is not None:
            since = max(since, released["released_at"])
        return self._conn.execute(
            """SELECT COUNT(*) FROM threat_alerts
               WHERE identity_did = ? AND severity IN ('high', 'critical') AND timestamp > ?""",
            (identity_did, since),
        ).fetchone()[0]

    @one_at_a_time
    def get_alerts(
        self,
        identity_did: str | None = None,
        limit: int = 50,
    ) -> list[ThreatAlert]:
        """Get threat alerts, optionally filtered by identity."""
        if identity_did:
            rows = self._conn.execute(
                "SELECT * FROM threat_alerts WHERE identity_did = ? ORDER BY timestamp DESC LIMIT ?",
                (identity_did, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM threat_alerts ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_alert(r) for r in rows]

    @one_at_a_time
    def quarantine(self, identity_did: str, reason: str) -> None:
        """Quarantine an identity — blocks all further requests."""
        self._conn.execute(
            "INSERT OR REPLACE INTO quarantined_identities (identity_did, quarantined_at, reason) VALUES (?, ?, ?)",
            (identity_did, datetime.now(timezone.utc).isoformat(), reason),
        )
        self._conn.commit()
        if identity_did in self._profiles:
            self._profiles[identity_did].quarantined = True
            self._profiles[identity_did].quarantined_at = datetime.now(timezone.utc)

    @one_at_a_time
    def unquarantine(self, identity_did: str) -> None:
        """Remove an identity from quarantine."""
        self._conn.execute(
            "DELETE FROM quarantined_identities WHERE identity_did = ? COLLATE NOCASE",
            (identity_did,),
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO quarantine_releases (identity_did, released_at) VALUES (?, ?)",
            (identity_did, datetime.now(timezone.utc).isoformat()),
        )
        self._conn.commit()
        if identity_did in self._profiles:
            self._profiles[identity_did].quarantined = False
            self._profiles[identity_did].quarantined_at = None

    @one_at_a_time
    def is_quarantined(self, identity_did: str) -> bool:
        """Check if an identity is quarantined."""
        return self._is_quarantined(identity_did)

    @one_at_a_time
    def get_stats(self) -> dict:
        """Get ADR statistics."""
        total_events = self._conn.execute("SELECT COUNT(*) FROM behavior_events").fetchone()[0]
        total_alerts = self._conn.execute("SELECT COUNT(*) FROM threat_alerts").fetchone()[0]
        quarantined = self._conn.execute("SELECT COUNT(*) FROM quarantined_identities").fetchone()[0]
        identities = self._conn.execute(
            "SELECT COUNT(DISTINCT identity_did) FROM behavior_events"
        ).fetchone()[0]

        severity_counts = {}
        for row in self._conn.execute(
            "SELECT severity, COUNT(*) as cnt FROM threat_alerts GROUP BY severity"
        ).fetchall():
            severity_counts[row["severity"]] = row["cnt"]

        threat_type_counts = {}
        for row in self._conn.execute(
            "SELECT threat_type, COUNT(*) as cnt FROM threat_alerts GROUP BY threat_type"
        ).fetchall():
            threat_type_counts[row["threat_type"]] = row["cnt"]

        return {
            "total_events": total_events,
            "total_alerts": total_alerts,
            "quarantined_identities": quarantined,
            "active_profiles": len(self._profiles),
            "monitored_identities": identities,
            "alerts_by_severity": severity_counts,
            "alerts_by_threat_type": threat_type_counts,
        }

    # ── Detection pipeline ──

    def _detect_threats(
        self, event: BehaviorEvent, profile: BehaviorProfile
    ) -> ThreatAlert | None:
        """Run all detection rules against an event and its profile."""
        # Rule 1: Direct threat events (injection, exfil, escalation, escape)
        if event.event_type in _THREAT_EVENT_MAP:
            threat_type = _THREAT_EVENT_MAP[event.event_type]
            severity = _THREAT_SEVERITY[threat_type]
            return ThreatAlert(
                identity_did=event.identity_did,
                entity_type=event.entity_type,
                threat_type=threat_type,
                severity=severity,
                confidence=0.9,
                description=f"{threat_type.value} detected for {event.entity_type.value} {event.identity_did}",
                evidence=[event.event_id],
                recommended_action=_SEVERITY_ACTION[severity],
            )

        # Scored on every event, so the profile is right even when another rule fires
        profile.anomaly_score = self._compute_anomaly_score(event, profile)

        # The rules below describe a condition that lasts, not a single act. Each raises
        # one alert per window instead of one per event.
        for rule in (
            self._check_brute_force,
            self._check_refusals,
            self._check_rate,
            self._check_anomaly,
        ):
            alert = rule(event, profile)
            if alert and not self._alerted_this_window(alert):
                return alert
        return None

    def _check_brute_force(
        self, event: BehaviorEvent, profile: BehaviorProfile
    ) -> ThreatAlert | None:
        """Repeated failed login attempts (humans and agents)."""
        if event.event_type != BehaviorEventType.LOGIN_ATTEMPT:
            return None
        failed = [
            e for e in profile.recent_events
            if e.event_type == BehaviorEventType.LOGIN_ATTEMPT
            and e.details.get("success", "").lower() == "false"
        ]
        if len(failed) < 5:
            return None
        return ThreatAlert(
            identity_did=event.identity_did,
            entity_type=event.entity_type,
            threat_type=ThreatType.BRUTE_FORCE,
            severity=ThreatSeverity.HIGH,
            confidence=0.85,
            description=f"Brute force: {len(failed)} failed logins in window",
            evidence=[e.event_id for e in failed],
            recommended_action=ResponseAction.BLOCK_REQUEST,
        )

    def _check_refusals(
        self, event: BehaviorEvent, profile: BehaviorProfile
    ) -> ThreatAlert | None:
        """An identity that keeps asking for things its policies refuse.

        Medium severity, so it never leads to quarantine by itself: a wrong policy
        looks the same as an agent probing for access.
        """
        if event.details.get("refused_by") != "policy":
            return None
        refused = [e for e in profile.recent_events if e.details.get("refused_by") == "policy"]
        if len(refused) < ADR_REFUSALS_PER_WINDOW:
            return None
        resources = len({e.resource for e in refused})
        return ThreatAlert(
            identity_did=event.identity_did,
            entity_type=event.entity_type,
            threat_type=ThreatType.PRIVILEGE_ESCALATION,
            severity=ThreatSeverity.MEDIUM,
            confidence=0.6,
            description=(
                f"Repeated refusals: {len(refused)} requests refused by policy in "
                f"{self._window_seconds}s window, across {resources} resource(s)"
            ),
            evidence=[e.event_id for e in refused[-20:]],
            recommended_action=ResponseAction.ALERT,
        )

    def _check_rate(
        self, event: BehaviorEvent, profile: BehaviorProfile
    ) -> ThreatAlert | None:
        """Too many events in the window, allowing for identities that are always busy."""
        limit = float(self._max_events_per_window)
        baseline = profile.baseline
        if baseline.is_ready:
            limit = max(
                limit, baseline.avg_events_per_window + 4 * _rate_spread(baseline)
            )
        if len(profile.recent_events) <= limit:
            return None
        return ThreatAlert(
            identity_did=event.identity_did,
            entity_type=event.entity_type,
            threat_type=ThreatType.RATE_ABUSE,
            severity=ThreatSeverity.MEDIUM,
            confidence=0.8,
            description=(
                f"Rate abuse: {len(profile.recent_events)} events in "
                f"{self._window_seconds}s window for {event.entity_type.value}"
            ),
            evidence=[e.event_id for e in profile.recent_events[-5:]],
            recommended_action=ResponseAction.THROTTLE,
        )

    def _check_anomaly(
        self, event: BehaviorEvent, profile: BehaviorProfile
    ) -> ThreatAlert | None:
        """Deviation from the identity's own baseline."""
        if profile.anomaly_score < self._anomaly_threshold:
            return None
        return ThreatAlert(
            identity_did=event.identity_did,
            entity_type=event.entity_type,
            threat_type=ThreatType.ANOMALOUS_BEHAVIOR,
            severity=ThreatSeverity.MEDIUM,
            confidence=profile.anomaly_score,
            description=(
                f"Anomalous behavior score {profile.anomaly_score:.2f} for "
                f"{event.entity_type.value} {event.identity_did}"
            ),
            evidence=[event.event_id],
            recommended_action=ResponseAction.ALERT,
        )

    def _alerted_this_window(self, alert: ThreatAlert) -> bool:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=self._window_seconds)
        return self._conn.execute(
            """SELECT 1 FROM threat_alerts
               WHERE identity_did = ? AND threat_type = ? AND timestamp > ?""",
            (alert.identity_did, alert.threat_type.value, cutoff.isoformat()),
        ).fetchone() is not None

    def _compute_anomaly_score(
        self, event: BehaviorEvent, profile: BehaviorProfile
    ) -> float:
        """Compute an anomaly score based on deviation from baseline.

        Returns 0.0 (normal) to 1.0 (highly anomalous). Each sign of unusual behavior
        adds to the score. One new resource, action or hour is ordinary and stays below
        the default threshold; a burst, or several signs together, goes over it.
        """
        baseline = profile.baseline
        if not baseline.is_ready:
            return 0.0  # not enough data to judge

        signs = []

        # Sign 1: more events than usual. Fewer than usual is not suspicious.
        excess = len(profile.recent_events) - baseline.avg_events_per_window
        z_score = excess / _rate_spread(baseline)
        if z_score > 2:
            signs.append(min(z_score / 8.0, 0.95))

        # Sign 2: a kind of event, or an action, this identity does not normally use
        if baseline.common_event_types.get(event.event_type.value, 0.0) < 0.01:
            signs.append(0.4)
        action = event.details.get("action")
        if action and baseline.common_actions and action not in baseline.common_actions:
            signs.append(0.4)

        # Sign 3: touching resources it has never used. Skipped for identities that
        # always touch new ones, such as an agent working through customer records.
        if baseline.common_resources and baseline.resource_variety < 0.5:
            new = {
                e.resource for e in profile.recent_events
                if e.resource and e.resource not in baseline.common_resources
            }
            if new:
                signs.append(min(0.3 + 0.05 * (len(new) - 1), 0.8))

        # Sign 4: unusual hour (UTC), once several days have been seen
        if (
            baseline.observed_days >= 3
            and baseline.typical_hours
            and event.timestamp.hour not in baseline.typical_hours
        ):
            signs.append(0.2)

        return 1.0 - math.prod(1.0 - s for s in signs)

    @one_at_a_time
    def update_baseline(
        self, identity_did: str, before: datetime | None = None
    ) -> BehaviorBaseline:
        """Recompute the baseline for an identity from historical events.

        ``before`` leaves out newer events, so behavior being judged right now cannot
        make itself look normal.
        """
        rows = self._conn.execute(
            """SELECT event_type, resource, details_json, timestamp FROM behavior_events
               WHERE identity_did = ? AND timestamp < ?
               ORDER BY timestamp DESC LIMIT ?""",
            (
                identity_did,
                (before or datetime.max.replace(tzinfo=timezone.utc)).isoformat(),
                ADR_BASELINE_MAX_EVENTS,
            ),
        ).fetchall()

        baseline = BehaviorBaseline()
        if rows:
            total = len(rows)
            event_types = Counter(r["event_type"] for r in rows)
            resources = Counter(r["resource"] for r in rows if r["resource"])
            actions = Counter(
                action for r in rows if (action := _load_details(r["details_json"]).get("action"))
            )
            times = [datetime.fromisoformat(r["timestamp"]) for r in rows]
            hours = Counter(t.hour for t in times)

            # Count events per window over the windows the identity was active in
            windows = list(
                Counter(int(t.timestamp() // self._window_seconds) for t in times).values()
            )
            average = sum(windows) / len(windows)
            variance = sum((w - average) ** 2 for w in windows) / len(windows)

            baseline = BehaviorBaseline(
                avg_events_per_window=average,
                std_events_per_window=math.sqrt(variance),
                common_event_types={k: v / total for k, v in event_types.items()},
                common_resources={k: v / total for k, v in resources.items()},
                common_actions={k: v / total for k, v in actions.items()},
                resource_variety=len(resources) / max(sum(resources.values()), 1),
                typical_hours=sorted(h for h, c in hours.items() if c / total >= 0.01),
                observed_windows=len(windows),
                observed_days=len({t.date() for t in times}),
                sample_count=total,
                is_ready=(
                    total >= ADR_MIN_BASELINE_EVENTS
                    and len(windows) >= ADR_MIN_BASELINE_WINDOWS
                ),
            )

        if identity_did in self._profiles:
            self._profiles[identity_did].baseline = baseline
        return baseline

    def _refresh_baseline(self, identity_did: str) -> None:
        """Relearn the baseline at most once per window."""
        now = datetime.now(timezone.utc)
        window = timedelta(seconds=self._window_seconds)
        learned_at = self._baseline_at.get(identity_did)
        if learned_at is None or now - learned_at >= window:
            self.update_baseline(identity_did, before=now - window)
            self._baseline_at[identity_did] = now

    # ── Helpers ──

    def _get_or_create_profile(
        self, identity_did: str, entity_type: EntityType
    ) -> BehaviorProfile:
        if identity_did not in self._profiles:
            while len(self._profiles) >= _MAX_PROFILES_IN_MEMORY:
                oldest = next(iter(self._profiles))
                del self._profiles[oldest]
                self._baseline_at.pop(oldest, None)
            self._profiles[identity_did] = self._load_profile(identity_did, entity_type)
            self._refresh_baseline(identity_did)
        return self._profiles[identity_did]

    def _load_profile(self, identity_did: str, entity_type: EntityType) -> BehaviorProfile:
        """Build a profile from stored events. A new identity gets an empty one."""
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=self._window_seconds)
        rows = self._conn.execute(
            """SELECT * FROM behavior_events WHERE identity_did = ? AND timestamp >= ?
               ORDER BY timestamp""",
            (identity_did, cutoff.isoformat()),
        ).fetchall()
        quarantine = self._conn.execute(
            "SELECT quarantined_at FROM quarantined_identities WHERE identity_did = ?",
            (identity_did,),
        ).fetchone()
        return BehaviorProfile(
            identity_did=identity_did,
            entity_type=entity_type,
            recent_events=[
                BehaviorEvent(
                    event_id=r["event_id"],
                    identity_did=r["identity_did"],
                    entity_type=EntityType(r["entity_type"]),
                    event_type=BehaviorEventType(r["event_type"]),
                    resource=r["resource"],
                    details=_load_details(r["details_json"]),
                    ip_address=r["ip_address"],
                    user_agent=r["user_agent"],
                    timestamp=datetime.fromisoformat(r["timestamp"]),
                )
                for r in rows
            ],
            quarantined=quarantine is not None,
            quarantined_at=(
                datetime.fromisoformat(quarantine["quarantined_at"]) if quarantine else None
            ),
        )

    def _trim_to_window(self, profile: BehaviorProfile) -> None:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=self._window_seconds)
        profile.recent_events = [e for e in profile.recent_events if e.timestamp >= cutoff]

    def _prune_old_events(self) -> None:
        """Delete events past the retention period, and the oldest fifth of a very large file.

        Alerts and incidents are kept.
        """
        self._events_since_prune += 1
        if self._events_since_prune < _PRUNE_EVERY_EVENTS:
            return
        self._events_since_prune = 0
        cutoff = datetime.now(timezone.utc) - timedelta(days=ADR_EVENT_RETENTION_DAYS)
        self._conn.execute(
            "DELETE FROM behavior_events WHERE timestamp < ?", (cutoff.isoformat(),)
        )
        pages, free, page_size = (
            self._conn.execute(f"PRAGMA {name}").fetchone()[0]
            for name in ("page_count", "freelist_count", "page_size")
        )
        if (pages - free) * page_size > _MAX_BYTES:
            self._conn.execute(
                """DELETE FROM behavior_events WHERE rowid IN (
                       SELECT rowid FROM behavior_events ORDER BY timestamp
                       LIMIT (SELECT COUNT(*) / 5 FROM behavior_events))"""
            )
        self._conn.commit()

    def _is_quarantined(self, identity_did: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM quarantined_identities WHERE identity_did = ? COLLATE NOCASE",
            (identity_did,),
        ).fetchone()
        return row is not None

    def _persist_alert(self, alert: ThreatAlert) -> None:
        self._conn.execute(
            """INSERT INTO threat_alerts
               (alert_id, identity_did, entity_type, threat_type, severity,
                confidence, description, evidence_json, recommended_action, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                alert.alert_id,
                alert.identity_did,
                alert.entity_type.value,
                alert.threat_type.value,
                alert.severity.value,
                alert.confidence,
                alert.description,
                json.dumps(alert.evidence),
                alert.recommended_action.value,
                alert.timestamp.isoformat(),
            ),
        )
        self._conn.commit()

    def _row_to_alert(self, row: sqlite3.Row) -> ThreatAlert:
        return ThreatAlert(
            alert_id=row["alert_id"],
            identity_did=row["identity_did"],
            entity_type=EntityType(row["entity_type"]),
            threat_type=ThreatType(row["threat_type"]),
            severity=ThreatSeverity(row["severity"]),
            confidence=row["confidence"],
            description=row["description"],
            evidence=_load_evidence(row["evidence_json"]),
            recommended_action=ResponseAction(row["recommended_action"]),
            timestamp=datetime.fromisoformat(row["timestamp"]),
        )

    @one_at_a_time
    def close(self) -> None:
        self._conn.close()


def _rate_spread(baseline: BehaviorBaseline) -> float:
    """Expected variation in events per window, never unrealistically small."""
    average = baseline.avg_events_per_window
    return max(baseline.std_events_per_window, 0.5 * average, math.sqrt(average), 3.0)


def _load_details(text: str) -> dict[str, str]:
    # Databases written before 2026-12 hold str(dict) here instead of JSON
    try:
        return json.loads(text)
    except ValueError:
        return {}


def _load_evidence(text: str) -> list[str]:
    try:
        return json.loads(text)
    except ValueError:
        return []
