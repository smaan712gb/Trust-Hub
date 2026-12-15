"""A record of every decision and every rule change that shows tampering.

Each entry holds the hash of the one before it, and the gateway regularly signs the newest hash
with ML-DSA: a seal. One seal covers everything before it. So anyone with the gateway's public
key can show that nothing was changed, added, moved or taken out of the middle, even by someone
who can write to the server's disk but does not have the signing key.

Two limits. Entries after the last seal are chained but not yet signed: at most ``SEAL_EVERY``.
And someone with the disk can cut off the end, newest entries and seals together. A receipt that
you keep somewhere else shows that, so give ``verify_lines`` your newest one.
"""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from trusthub.crypto.signing import verifier_for
from trusthub.exceptions import LedgerIntegrityError, TrustHubError

SEAL_EVERY = 100  # entries
SEAL_SECONDS = 60.0
KEEP = 1_000_000  # entries; after that the oldest tenth is dropped
_PAGE = 1_000
_LATEST = 20_000  # entries that are read once, in a file from before "known" was added
_LONGEST = 1_440  # minutes that a limit can look back


@dataclass(frozen=True)
class Seal:
    """The gateway's signature over one entry and everything before it. Also used as receipt."""

    log: str
    n: int
    hash: str
    at: str
    signature: str
    public_key: str

    def statement(self) -> bytes:
        facts = json.dumps([self.log, self.n, self.hash, self.at], separators=(",", ":"))
        return b"trusthub-decisions-v1\x00" + facts.encode()

    def check(self) -> None:
        try:
            key = base64.b64decode(self.public_key, validate=True)
            signature = base64.b64decode(self.signature, validate=True)
            verifier_for(key).verify(self.statement(), signature, key)
        except (TrustHubError, ValueError):
            raise LedgerIntegrityError(f"The seal on entry {self.n} is not genuine") from None


def _hash(previous: str, n: int, at: str, kind: str, facts: str) -> str:
    entry = json.dumps([previous, n, at, kind, facts], separators=(",", ":"))
    return hashlib.sha3_256(entry.encode()).hexdigest()


class DecisionLog:
    """Keeps the record in one SQLite file.

    Args:
        path: The file.
        name: Names this record inside each seal, so one customer's cannot pass for another's.
        sign: Signs bytes with the gateway's ML-DSA key, such as ``agent.sign_quietly``.
        public_key: The key that checks those signatures.
        keep: How many entries to keep. ``verify_lines`` reports which one is the first.
    """

    def __init__(
        self, path: Path | str, name: str, sign: Callable[[bytes], bytes], public_key: bytes,
        keep: int = KEEP,
    ) -> None:
        self._name, self._sign, self._keep = name, sign, keep
        self._public_key = base64.b64encode(public_key).decode()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS entries (
                n INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL,
                facts TEXT NOT NULL, hash TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS by_agent ON entries(json_extract(facts, '$.agent'), n);
            CREATE TABLE IF NOT EXISTS seals (
                n INTEGER PRIMARY KEY, at TEXT NOT NULL, hash TEXT NOT NULL,
                signature TEXT NOT NULL, public_key TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS start (n INTEGER NOT NULL, hash TEXT NOT NULL);
            -- Kept next to the record, to answer quickly. Not part of what is signed
            CREATE TABLE IF NOT EXISTS uses (
                rule TEXT NOT NULL, agent TEXT NOT NULL, minute INTEGER NOT NULL,
                times INTEGER NOT NULL, PRIMARY KEY (rule, agent, minute)
            ) WITHOUT ROWID;
            CREATE INDEX IF NOT EXISTS by_minute ON uses(minute);
        """)
        if not self._conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'known'").fetchone():
            self._conn.executescript(f"""
                BEGIN;
                CREATE TABLE known (
                    agent TEXT NOT NULL, action TEXT NOT NULL, resource TEXT NOT NULL,
                    n INTEGER NOT NULL, PRIMARY KEY (agent, action, resource)
                ) WITHOUT ROWID;
                INSERT OR REPLACE INTO known SELECT json_extract(facts, '$.agent'),
                    json_extract(facts, '$.action'), json_extract(facts, '$.resource'), n
                    FROM (SELECT * FROM entries ORDER BY n DESC LIMIT {_LATEST})
                    WHERE kind = 'check' AND json_extract(facts, '$.decision') = 'allow';
                COMMIT;
            """)
        self._conn.commit()
        self._minute = 0
        self._sealed_at = time.monotonic()

    def add(self, kind: str, seal: bool = False, limits: Iterable[str] = (), **facts) -> dict:
        """Write one entry. Returns its number and hash, which the caller can keep.

        ``limits`` are the rules with a limit that count this, as ``PolicyEngine.limits`` says.
        """
        text = json.dumps(facts, sort_keys=True, separators=(",", ":"), default=str)
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            at = datetime.now(timezone.utc).isoformat()
            n, previous = self._last()
            n += 1
            digest = _hash(previous, n, at, kind, text)
            self._conn.execute("INSERT INTO entries VALUES (?, ?, ?, ?, ?)",
                               (n, at, kind, text, digest))
            sealed = self._conn.execute("SELECT COALESCE(MAX(n), 0) FROM seals").fetchone()[0]
            if (seal or n - sealed >= SEAL_EVERY
                    or time.monotonic() - self._sealed_at >= SEAL_SECONDS):
                self._write_seal(n, digest)
            if kind == "check" and facts.get("decision") == "allow":
                self._count(n, facts, limits)
            if n % _PAGE == 0:
                self._drop_oldest(n)
        return {"n": n, "hash": digest}

    def receipt(self) -> Seal | None:
        """A seal over everything up to now. Keep it somewhere else. None if nothing is here."""
        with self._lock, self._conn:
            self._conn.execute("BEGIN IMMEDIATE")
            n, digest = self._last()
            if n == 0:
                return None
            row = self._conn.execute("SELECT * FROM seals WHERE n = ?", (n,)).fetchone()
            return self._seal(row) if row else self._write_seal(n, digest)

    def entries(
        self, limit: int = 50, before: int | None = None, agent: str | None = None
    ) -> list[dict]:
        """Newest first."""
        where, values = ["n < ?"], [before if before is not None else 2**62]
        if agent:
            where.append("json_extract(facts, '$.agent') = ?")
            values.append(agent)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM entries WHERE {' AND '.join(where)} ORDER BY n DESC LIMIT ?",
                (*values, limit),
            ).fetchall()
        return [self._entry(row) for row in rows]

    def allowed_before(self, agent: str, action: str, resource: str) -> bool:
        """Whether the record shows that this agent was allowed exactly this."""
        with self._lock:
            return self._conn.execute(
                "SELECT 1 FROM known WHERE agent = ? AND action = ? AND resource = ?",
                (agent, action, resource)).fetchone() is not None

    def uses(self, agent: str, limit: str, minutes: int) -> int:
        """How often this agent was allowed what this limit counts, in the last minutes.

        Whole minutes are counted, so it can be up to a minute more. Never less.
        """
        since = int(time.time() // 60) - min(minutes, _LONGEST)
        with self._lock:
            return self._conn.execute(
                "SELECT COALESCE(SUM(times), 0) FROM uses WHERE rule = ? AND agent = ?"
                " AND minute >= ?", (limit, agent, since)).fetchone()[0]

    def _count(self, n: int, facts: dict, limits: Iterable[str]) -> None:
        minute = int(time.time() // 60)
        agent = str(facts.get("agent"))
        self._conn.execute("INSERT OR REPLACE INTO known VALUES (?, ?, ?, ?)",
                           (agent, str(facts.get("action")), str(facts.get("resource")), n))
        self._conn.executemany(
            "INSERT INTO uses VALUES (?, ?, ?, 1) ON CONFLICT DO UPDATE SET times = times + 1",
            [(limit, agent, minute) for limit in limits])
        if minute != self._minute:
            self._conn.execute("DELETE FROM uses WHERE minute < ?", (minute - _LONGEST - 1,))
            self._minute = minute

    def following(self, n: int, limit: int = 500) -> list[dict]:
        """The entries after number n, oldest first."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM entries WHERE n > ? ORDER BY n LIMIT ?", (n, limit)).fetchall()
        return [self._entry(row) for row in rows]

    def lines(self) -> Iterator[str]:
        """The whole record as JSON lines, for ``verify_lines`` or ``trusthub decisions``."""
        receipt = self.receipt()
        last = receipt.n if receipt else 0
        with self._lock:
            start, previous = self._start()
        yield json.dumps({"log": self._name, "start": start, "previous": previous}) + "\n"
        n = start
        while n < last:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT * FROM entries WHERE n > ? AND n <= ? ORDER BY n LIMIT ?",
                    (n, last, _PAGE)).fetchall()
            if not rows:
                break  # entries are missing: the check finds that
            for row in rows:
                yield json.dumps({**self._entry(row), "facts": row[3]}) + "\n"
            n = rows[-1][0]
        if receipt:
            yield json.dumps({"seal": asdict(receipt)}) + "\n"

    def close(self) -> None:
        self._conn.close()

    def _last(self) -> tuple[int, str]:
        row = self._conn.execute("SELECT n, hash FROM entries ORDER BY n DESC LIMIT 1").fetchone()
        return row or self._start()

    def _start(self) -> tuple[int, str]:
        row = self._conn.execute("SELECT n, hash FROM start").fetchone()
        return row or (0, "0" * 64)

    def _write_seal(self, n: int, digest: str) -> Seal:
        at = datetime.now(timezone.utc).isoformat()
        unsigned = Seal(self._name, n, digest, at, "", self._public_key)
        signature = base64.b64encode(self._sign(unsigned.statement())).decode()
        self._conn.execute("INSERT OR REPLACE INTO seals VALUES (?, ?, ?, ?, ?)",
                           (n, at, digest, signature, self._public_key))
        # One seal covers all before it, so older ones only take up space
        self._conn.execute("DELETE FROM seals WHERE n < ?", (n - 10 * SEAL_EVERY,))
        self._sealed_at = time.monotonic()
        return Seal(self._name, n, digest, at, signature, self._public_key)

    def _drop_oldest(self, n: int) -> None:
        start, _ = self._start()
        if n - start <= self._keep:
            return
        new = start + max(1, self._keep // 10)
        digest = self._conn.execute("SELECT hash FROM entries WHERE n = ?", (new,)).fetchone()
        if digest is None:
            return
        self._conn.execute("DELETE FROM start")
        self._conn.execute("INSERT INTO start VALUES (?, ?)", (new, digest[0]))
        self._conn.execute("DELETE FROM entries WHERE n <= ?", (new,))
        self._conn.execute("DELETE FROM known WHERE n <= ?", (new,))

    def _seal(self, row: tuple) -> Seal:
        n, at, digest, signature, public_key = row
        return Seal(self._name, n, digest, at, signature, public_key)

    @staticmethod
    def _entry(row: tuple) -> dict:
        n, at, kind, facts, digest = row
        return {"n": n, "at": at, "kind": kind, "facts": json.loads(facts), "hash": digest}


@dataclass(frozen=True)
class DecisionReport:
    log: str
    first: int  # above 1 if older entries were dropped, by the gateway or by someone else
    last: int
    sealed_at: str
    public_key: str


def verify_lines(
    lines: Iterable[str], public_key: str | None = None, receipts: Iterable[Seal] = ()
) -> DecisionReport:
    """Check an exported record. Raises LedgerIntegrityError if anything does not fit.

    Args:
        lines: What ``DecisionLog.lines`` wrote.
        public_key: The gateway's key, as base64, from a source you trust. Without it you only
            learn that the record fits the key written inside it.
        receipts: Receipts you kept. The record must still contain each of them.
    """
    records = (json.loads(line) for line in lines if line.strip())
    try:
        header = next(records)
        name, first, previous = header["log"], header["start"] + 1, header["previous"]
        waiting = {r.n: r for r in receipts if r.n >= first}
        for receipt in waiting.values():
            receipt.check()
            if receipt.log != name or (public_key and receipt.public_key != public_key):
                raise LedgerIntegrityError("A receipt belongs to another record or key")
        n, seal = first - 1, None
        for record in records:
            if seal is not None:
                raise LedgerIntegrityError("Something was added after the seal")
            if "seal" in record:
                seal = Seal(**record["seal"])
                continue
            if record["n"] != n + 1:
                raise LedgerIntegrityError(f"Entry {n + 1} is missing or out of place")
            n += 1
            previous = _hash(previous, n, record["at"], record["kind"], record["facts"])
            if previous != record["hash"]:
                raise LedgerIntegrityError(f"Entry {n} was changed")
            if n in waiting and waiting.pop(n).hash != previous:
                raise LedgerIntegrityError(f"Entry {n} is not the one your receipt is for")
    except (StopIteration, KeyError, TypeError, AttributeError, ValueError) as e:
        raise LedgerIntegrityError(f"This is not a decision record: {type(e).__name__}") from None
    if waiting:
        raise LedgerIntegrityError(f"The record ends at {n}, before your receipt {max(waiting)}")
    if seal is None:
        if n >= first:
            raise LedgerIntegrityError("The record has no seal")
        return DecisionReport(name, first, n, "", "")
    seal.check()
    if seal.log != name or (public_key and seal.public_key != public_key):
        raise LedgerIntegrityError("The seal was made for another record or with another key")
    if (seal.n, seal.hash) != (n, previous):
        raise LedgerIntegrityError(f"The seal does not fit entry {n}")
    return DecisionReport(name, first, n, seal.at, seal.public_key)
