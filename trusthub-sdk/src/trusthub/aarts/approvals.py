"""Waiting requests that a person has to decide. Each yes is for one exact request, once."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from trusthub.aarts.models import RuntimeContext
from trusthub.exceptions import TrustHubError

WAIT_SECONDS = 3600.0  # for a person to decide
USE_SECONDS = 900.0  # for the agent to act after the last yes
KEEP_SECONDS = 30 * 86_400.0
MAX_WAITING = 500
MAX_WAITING_PER_AGENT = 50
MAX_TOOLS = 5_000  # of one agent


class ApprovalError(TrustHubError):
    """This approval cannot be given or used."""


@dataclass(frozen=True)
class Approval:
    approval_id: str
    agent: str
    action: str
    resource: str
    details: str  # what the agent says it will do; part of what is approved
    rule: str
    needed: int
    state: str  # "waiting", "approved", "refused", "used" or "expired"
    votes: list[dict]
    asked_at: float
    expires_at: float
    facts: dict[str, str] = field(default_factory=dict)  # what the host knows about it
    outside: list[str] | None = None  # outside text the agent had read. None: not known
    first_time: bool | None = None  # this agent was never allowed this before. None: not known
    tool_text: str = ""  # what a new or changed tool says about itself


def request_digest(ctx: RuntimeContext) -> str:
    """Everything that must be the same when the agent comes back with its approval."""
    facts = [ctx.identity_did, ctx.action, ctx.resource, ctx.details, sorted(ctx.skill_ids)]
    if ctx.facts:  # what the person saw is part of what they said yes to
        facts.append(sorted(ctx.facts.items()))
    if ctx.tool:
        facts.append(f"tool {ctx.tool}")
    return hashlib.sha3_256(json.dumps(facts).encode()).hexdigest()


class ApprovalStore:
    """Keeps requests and answers in one SQLite file."""

    def __init__(
        self, path: Path | str, seen: Callable[[str, str, str], bool] | None = None
    ) -> None:
        """``seen`` tells whether this agent, action and resource were allowed before."""
        self._seen = seen
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS approvals (
                approval_id TEXT PRIMARY KEY, digest TEXT NOT NULL, agent TEXT NOT NULL,
                action TEXT NOT NULL, resource TEXT NOT NULL, details TEXT NOT NULL,
                rule TEXT NOT NULL, needed INTEGER NOT NULL, state TEXT NOT NULL,
                votes TEXT NOT NULL, asked_by TEXT NOT NULL,
                asked_at REAL NOT NULL, expires_at REAL NOT NULL
            )""")
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS tools (
                agent TEXT NOT NULL, resource TEXT NOT NULL, fingerprint TEXT NOT NULL,
                PRIMARY KEY (agent, resource)
            )""")
        # A table of its own: the version before this one can still use the file
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS contexts (
                approval_id TEXT PRIMARY KEY, context TEXT NOT NULL
            )""")

    def ask(self, ctx: RuntimeContext, rule: str, needed: int, key: str = "",
            tool_text: str = "") -> Approval:
        """Put a request in front of a person. Asking again returns the same one.

        Then the person sees the newest reason and what the agent has read by now.
        """
        context = {"facts": ctx.facts, "outside": ctx.outside, "tool_text": tool_text}
        digest, now = request_digest(ctx), time.time()
        with self._lock:
            if self._conn.execute("DELETE FROM approvals WHERE asked_at < ?",
                                  (now - KEEP_SECONDS,)).rowcount:
                self._conn.execute("DELETE FROM contexts WHERE approval_id NOT IN"
                                   " (SELECT approval_id FROM approvals)")
            row = self._conn.execute(
                "SELECT * FROM approvals WHERE digest = ? AND needed >= ? AND expires_at > ?"
                " AND state IN ('waiting', 'approved') ORDER BY asked_at LIMIT 1",
                (digest, needed, now)).fetchone()
            if row and row["state"] == "waiting":
                old = self._context(row["approval_id"])
                if old.get("outside"):  # one text less does not undo what was read
                    context["outside"] = [*old["outside"], *(
                        o for o in ctx.outside or () if o not in old["outside"])][:40]
                self._conn.execute("UPDATE approvals SET rule = ? WHERE approval_id = ?",
                                   (rule, row["approval_id"]))
                self._keep_context(row["approval_id"], {**old, **context})
            if row:
                return self.get(row["approval_id"])
            waiting = "SELECT COUNT(*) FROM approvals WHERE state = 'waiting' AND expires_at > ?"
            mine = self._conn.execute(f"{waiting} AND agent = ?", (now, ctx.identity_did))
            if mine.fetchone()[0] >= MAX_WAITING_PER_AGENT or (
                self._conn.execute(waiting, (now,)).fetchone()[0] >= MAX_WAITING
            ):
                raise ApprovalError("too many requests are waiting for a person already")
            approval_id = uuid.uuid4().hex
            if self._seen:
                context["first_time"] = not self._seen(ctx.identity_did, ctx.action, ctx.resource)
            self._conn.execute(
                "INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'waiting', '[]', ?, ?, ?)",
                (approval_id, digest, ctx.identity_did, ctx.action, ctx.resource, ctx.details,
                 rule, needed, key, now, now + WAIT_SECONDS))
            self._keep_context(approval_id, context)
            return self.get(approval_id)

    def vote(self, approval_id: str, person: str, approve: bool, key: str = "") -> Approval:
        """A person's answer. One no is enough to refuse.

        ``key`` is what the person signed in with. The key that asked cannot answer, and each
        yes needs another key, because a name alone proves nothing.
        """
        person = " ".join(person.split())
        if not person:
            raise ApprovalError("Give your name")
        with self._lock:
            row = self._row(approval_id)
            approval = self._approval(row)
            if approval.state != "waiting":
                raise ApprovalError(f"This request is already {approval.state}")
            if approve and key and key == row["asked_by"]:
                raise ApprovalError(
                    "The key that asked cannot approve. Give the agent a key of its own")
            if approve and any(
                v["person"].casefold() == person.casefold() or (key and v["key"] == key)
                for v in approval.votes
            ):
                raise ApprovalError("A second person has to approve, with their own key")
            now = time.time()
            votes = [*approval.votes, {"person": person, "key": key, "approve": approve, "at": now}]
            state, expires = "waiting", approval.expires_at
            if not approve:
                state = "refused"
            elif len(votes) >= approval.needed:
                state, expires = "approved", now + USE_SECONDS
            self._conn.execute(
                "UPDATE approvals SET votes = ?, state = ?, expires_at = ? WHERE approval_id = ?",
                (json.dumps(votes), state, expires, approval_id))
            return self.get(approval_id)

    def use(self, approval_id: str, ctx: RuntimeContext, needed: int) -> Approval | None:
        """Spend an approval. None if it is not for exactly this request, or not valid now."""
        with self._lock:
            spent = self._conn.execute(
                "UPDATE approvals SET state = 'used' WHERE approval_id = ? AND digest = ?"
                " AND needed >= ? AND state = 'approved' AND expires_at > ?",
                (approval_id, request_digest(ctx), needed, time.time())).rowcount
            return self.get(approval_id) if spent else None

    def tool_problem(self, ctx: RuntimeContext) -> str:
        """Why a person has to look at this tool first, or nothing."""
        with self._lock:
            row = self._conn.execute("SELECT fingerprint FROM tools WHERE agent = ? AND"
                                     " resource = ?", (ctx.identity_did, ctx.resource)).fetchone()
            if row:
                return "" if row[0] == ctx.tool else (
                    "the tool describes itself differently than when it was first used")
            known = self._conn.execute("SELECT COUNT(*) FROM tools WHERE agent = ?",
                                       (ctx.identity_did,)).fetchone()[0]
        return "this agent uses too many tools to remember" if known >= MAX_TOOLS else ""

    def remember_tool(self, ctx: RuntimeContext) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO tools VALUES (?, ?, ?)",
                               (ctx.identity_did, ctx.resource, ctx.tool))

    def is_waiting(self, approval_id: str, ctx: RuntimeContext) -> bool:
        """Whether nobody has decided about exactly this request yet."""
        with self._lock:
            return self._conn.execute(
                "SELECT 1 FROM approvals WHERE approval_id = ? AND digest = ?"
                " AND state = 'waiting' AND expires_at > ?",
                (approval_id, request_digest(ctx), time.time())).fetchone() is not None

    def close(self) -> None:
        self._conn.close()

    def get(self, approval_id: str) -> Approval:
        with self._lock:
            return self._approval(self._row(approval_id))

    def waiting(self, limit: int = 100) -> list[Approval]:
        """Those a person has to look at, oldest first."""
        return self._list("state = 'waiting' AND expires_at > ? ORDER BY asked_at", limit)

    def answered(self, limit: int = 100) -> list[Approval]:
        """The others, newest first."""
        return self._list(
            "NOT (state = 'waiting' AND expires_at > ?) ORDER BY asked_at DESC", limit)

    def _list(self, where: str, limit: int) -> list[Approval]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM approvals WHERE {where} LIMIT ?", (time.time(), limit)).fetchall()
            return [self._approval(row) for row in rows]

    def _context(self, approval_id: str) -> dict:
        row = self._conn.execute("SELECT context FROM contexts WHERE approval_id = ?",
                                 (approval_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    def _keep_context(self, approval_id: str, context: dict) -> None:
        self._conn.execute("INSERT OR REPLACE INTO contexts VALUES (?, ?)",
                           (approval_id, json.dumps(context)))

    def _row(self, approval_id: str) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT * FROM approvals WHERE approval_id = ?", (approval_id,)).fetchone()
        if row is None:
            raise ApprovalError("There is no such request")
        return row

    def _approval(self, row: sqlite3.Row) -> Approval:
        state = row["state"]
        if state in ("waiting", "approved") and row["expires_at"] <= time.time():
            state = "expired"
        return Approval(
            approval_id=row["approval_id"], agent=row["agent"], action=row["action"],
            resource=row["resource"], details=row["details"], rule=row["rule"],
            needed=row["needed"], state=state, votes=json.loads(row["votes"]),
            asked_at=row["asked_at"], expires_at=row["expires_at"],
            **self._context(row["approval_id"]))
