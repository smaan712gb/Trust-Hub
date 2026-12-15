"""What each guarded computer last reported, so that a removed or changed guard is noticed."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

MISSED = 3  # reports in a row
MAX_GUARDS = 10_000
HOW_OFTEN = "How often it reports"


class GuardReports:
    """Keeps the newest report of each agent, and the one a person agreed with."""

    def __init__(self, path: Path | str) -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS guards (
                agent TEXT PRIMARY KEY, agreed TEXT NOT NULL, latest TEXT NOT NULL,
                at REAL NOT NULL, silent INTEGER NOT NULL DEFAULT 0
            )""")

    def report(self, agent: str, things: dict[str, str], every: int | None) -> list[str]:
        """Save a report. Returns what changed since the one before and is not agreed.

        The first report of an agent is taken as agreed. ``every`` is how many seconds may pass
        until the next one, or None for as many as before. To report less often is a change that
        a person has to agree with, because silence would then be noticed later, or never.
        """
        with self._lock:
            row = self._row(agent)
            if row is None:
                if self._conn.execute("SELECT COUNT(*) FROM guards").fetchone()[0] >= MAX_GUARDS:
                    raise ValueError("too many computers report already")
                new = json.dumps({**things, HOW_OFTEN: _say(every or 0)}, sort_keys=True)
                self._conn.execute("INSERT INTO guards VALUES (?, ?, ?, ?, 0)",
                                   (agent, new, new, time.time()))
                return []
            agreed, latest = json.loads(row["agreed"]), json.loads(row["latest"])
            often = _seconds(latest) if every is None else every
            if often and (often < _seconds(agreed) or not _seconds(agreed)):
                agreed[HOW_OFTEN] = _say(often)  # more often is never worse
            now = {**things, HOW_OFTEN: _say(often)}
            self._conn.execute(
                "UPDATE guards SET agreed = ?, latest = ?, at = ?, silent = 0 WHERE agent = ?",
                (json.dumps(agreed, sort_keys=True), json.dumps(now, sort_keys=True), time.time(),
                 agent))
        # Also when the same thing is changed again before anybody looked at it
        moved = {n for n in agreed.keys() | now.keys() if latest.get(n) != now.get(n)}
        return changes({n: v for n, v in agreed.items() if n in moved},
                       {n: v for n, v in now.items() if n in moved})

    def agree(self, agent: str, seen: str) -> list[str] | None:
        """A person looked at the changes and they are fine. Returns them, None if unknown.

        ``seen`` is the ``code`` of what that person looked at. Raises ValueError if the computer
        has reported something else since.
        """
        with self._lock:
            row = self._row(agent)
            if row is None:
                return None
            if seen != _code(row["latest"]):
                raise ValueError("this computer has reported something else since. Look again")
            self._conn.execute("UPDATE guards SET agreed = latest WHERE agent = ?", (agent,))
        return changes(json.loads(row["agreed"]), json.loads(row["latest"]))

    def forget(self, agent: str) -> bool:
        """For a computer that is no longer used."""
        with self._lock:
            return self._conn.execute(
                "DELETE FROM guards WHERE agent = ?", (agent,)).rowcount > 0

    def all(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM guards ORDER BY agent").fetchall()
        return [{
            "agent": row["agent"], "reported_at": row["at"], "every": _expected(row),
            "silent": _silent(row), "things": json.loads(row["latest"]), "code": _code(row["latest"]),
            "changes": changes(json.loads(row["agreed"]), json.loads(row["latest"]))}
            for row in rows]

    def newly_silent(self) -> list[str]:
        """Agents that stopped reporting. Each is returned once, until it reports again."""
        with self._lock:
            gone = [row["agent"] for row in self._conn.execute(
                "SELECT * FROM guards WHERE silent = 0") if _silent(row)]
            self._conn.executemany("UPDATE guards SET silent = 1 WHERE agent = ?",
                                   [(agent,) for agent in gone])
        return gone

    def close(self) -> None:
        self._conn.close()

    def _row(self, agent: str) -> sqlite3.Row | None:
        return self._conn.execute("SELECT * FROM guards WHERE agent = ?", (agent,)).fetchone()


def _say(seconds: int) -> str:
    return f"every {seconds} seconds" if seconds else "not regularly"


def _seconds(things: dict[str, str]) -> int:
    word = things.get(HOW_OFTEN, "").split(" ")
    return int(word[1]) if word[0] == "every" else 0


def _expected(row: sqlite3.Row) -> int:
    """Seconds between reports. What a person agreed with counts, if it is more often."""
    both = _seconds(json.loads(row["agreed"])), _seconds(json.loads(row["latest"]))
    return min((s for s in both if s), default=0)


def _silent(row: sqlite3.Row) -> bool:
    every = _expected(row)
    return every > 0 and time.time() - row["at"] > MISSED * every


def _code(latest: str) -> str:
    return hashlib.sha256(latest.encode()).hexdigest()[:32]


def changes(before: dict[str, str], now: dict[str, str]) -> list[str]:
    """In words, what is different. Codes are not shown, they say nothing to a person."""
    found = []
    for name in sorted(before.keys() | now.keys()):
        old, new = before.get(name), now.get(name)
        if old != new:
            what = "added" if old is None else "gone" if new is None else "changed"
            said = f": {new}" if new and " " in new else ""
            found.append(f"{what}: {name}{said}")
    return found
