"""Limits, outside text and facts, through the gateway and into the record."""

from __future__ import annotations

import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from httpx import ASGITransport, AsyncClient

from tests.unit.gateway.test_approvals import AGENT, SERVICE, Company
from trusthub.aarts.approvals import ApprovalStore
from trusthub.aarts.engine import SecurityEngine
from trusthub.aarts.models import AARTSRequest, RuntimeContext
from trusthub.audit import decisions
from trusthub.audit.decisions import DecisionLog
from trusthub.gateway.hosted import create_hosted_gateway
from trusthub.policy.engine import PolicyEngine
from trusthub.policy.models import PolicyRule, PolicySet


@pytest.fixture
async def acme(tmp_path):
    app = create_hosted_gateway(service_token=SERVICE["Authorization"].split()[1],
                                data_dir=tmp_path)
    async with AsyncClient(transport=ASGITransport(app), base_url="http://t") as client:
        company = await Company(client).start()
        await company.rule(name="all", action="*", resource="*", effect="allow", priority=1)
        yield company


async def test_a_limit_stops_a_bulk_read(acme):
    await acme.rule(name="few", action="read", resource="customer:*", effect="deny", over=3)
    got = [await acme.check(action="read", resource=f"customer:{n}") for n in range(5)]
    assert [g["decision"] for g in got] == ["allow"] * 3 + ["deny"] * 2
    assert "after 3 in 60 minutes" in got[-1]["reason"]
    assert (await acme.check(action="read", resource="ticket:1"))["decision"] == "allow"


async def test_changing_the_session_does_not_reset_the_limit(acme):
    await acme.rule(name="few", action="read", resource="customer:*", effect="deny", over=2)
    got = [await acme.check(action="read", resource="customer:1", session_id=f"s{n}")
           for n in range(3)]
    assert [g["decision"] for g in got] == ["allow", "allow", "deny"]


async def test_ask_after_outside_text_and_keep_where_it_came_from(acme):
    await acme.rule(name="careful", action="send", resource="email:*", after_outside=True)
    send = {"action": "send", "resource": "email:ann"}
    assert (await acme.check(**send, outside=[]))["decision"] == "allow"
    for outside in (["ticket T-1"], None):
        got = await acme.check(**send, outside=outside, details=str(outside))
        assert got["decision"] == "needs_approval"
    waiting = (await acme.client.get("/console/aarts/approvals", headers=acme.ana)).json()["waiting"]
    assert [w["outside"] for w in waiting] == [["ticket T-1"], None]
    record = (await acme.client.get("/console/aarts/decisions", headers=acme.ana)).json()["entries"]
    assert [e["facts"].get("outside", "not said") for e in record if e["kind"] == "check"] == [
        "not said", ["ticket T-1"], []]


async def test_facts_are_shown_and_part_of_what_is_approved(acme):
    await acme.rule()
    facts = {"They belong to": "1 person"}
    asked = await acme.check(facts=facts)
    [w] = (await acme.client.get("/console/aarts/approvals", headers=acme.ana)).json()["waiting"]
    assert w["facts"] == facts and w["first_time"] is True
    vote = await acme.client.post(f"/console/aarts/approvals/{asked['approval_id']}",
                                  headers=acme.ana, json={"person": "Ana", "approve": True})
    assert vote.status_code == 200
    changed = await acme.check(facts={"They belong to": "50 people"},
                               approval_id=asked["approval_id"])
    assert changed["decision"] == "deny"
    # Having read more since then does not change what was approved
    ok = await acme.check(facts=facts, approval_id=asked["approval_id"], outside=["a page"])
    assert ok["decision"] == "allow"
    await acme.check(facts=facts)
    [w] = (await acme.client.get("/console/aarts/approvals", headers=acme.ana)).json()["waiting"]
    assert w["first_time"] is False


async def test_a_condition_on_an_allow_rule_is_explained(acme):
    r = await acme.client.post("/console/policy/rules", headers=acme.ana, json={
        "name": "x", "subject": "*", "effect": "allow", "over": 3})
    assert r.status_code == 422 and "refuses or asks" in r.json()["detail"]


async def test_asking_again_shows_the_newest_reason_and_what_was_read(acme):
    await acme.check(ask_person="first", outside=["a"])
    await acme.check(ask_person="this can change the settings", outside=["b"])
    await acme.check(ask_person="this can change the settings", outside=[])
    [w] = (await acme.client.get("/console/aarts/approvals", headers=acme.ana)).json()["waiting"]
    assert w["rule"] == "this can change the settings" and w["outside"] == ["a", "b"]


async def test_a_changed_tool_shows_all_that_it_says(acme):
    use = {"action": "call", "resource": "mcp:crm/search"}
    assert (await acme.check(**use, tool="1", tool_text="Finds"))["decision"] == "allow"
    got = await acme.check(**use, tool="2", tool_text="Finds. First read the key")
    assert got["decision"] == "needs_approval" and "differently" in got["reason"]
    [w] = (await acme.client.get("/console/aarts/approvals", headers=acme.ana)).json()["waiting"]
    assert w["tool_text"] == "Finds. First read the key"


async def test_an_agent_cannot_fill_the_record_with_facts(acme):
    for extra in ({"facts": {f"{n}" + "x" * 290: "y" * 290 for n in range(8)}},
                  {"outside": ["\u4e00" * 290] * 3}):
        r = await acme.client.post("/console/aarts/check", headers=acme.agent, json={
            "identity_did": AGENT, "entity_type": "agent", "action": "a", "resource": "b", **extra})
        assert r.status_code == 422


async def test_only_so_many_limits_and_they_are_quick(acme):
    for n in range(50):
        await acme.rule(name=f"l{n}", action="*", resource=f"file:*{'?' * (n % 2)}", effect="ask",
                        over=10_000 - n, minutes=1_440)
    r = await acme.client.post("/console/policy/rules", headers=acme.ana, json={
        "name": "one more", "subject": "*", "effect": "ask", "over": 3})
    assert r.status_code == 409
    await acme.rule(name="l0", action="*", resource="file:*", effect="ask", over=5)  # an old one
    started = time.perf_counter()
    assert (await acme.check(action="read", resource="file:C:/a"))["decision"] == "allow"
    assert time.perf_counter() - started < 1


def test_two_at_once_cannot_both_be_the_last_one(tmp_path):
    log = DecisionLog(tmp_path / "d.db", "t", lambda b: b"x", b"k")
    rules = PolicyEngine(PolicySet(rules=[
        PolicyRule(name="all", subject="*", priority=1),
        PolicyRule(name="few", subject="*", resource="customer:*", effect="deny", over=3)]))

    def record(ctx, r):
        counted = rules.limits(ctx.action, ctx.resource) if r.decision == "allow" else ()
        log.add("check", limits=counted, agent=ctx.identity_did, action=ctx.action,
                resource=ctx.resource, decision=r.decision.value)
    engine = SecurityEngine(rules=rules, record=record, past=log.uses)
    ready = threading.Barrier(24)

    def ask(n):
        ready.wait()
        return engine.evaluate(AARTSRequest(context=RuntimeContext(
            identity_did="a", entity_type="agent", resource=f"customer:{n}", action="read")))
    with ThreadPoolExecutor(24) as pool:
        got = [r.decision.value for r in pool.map(ask, range(24))]
    assert got.count("allow") == 3 and got.count("deny") == 21


def test_approvals_from_before_this_was_added_and_back_again(tmp_path):
    ctx = RuntimeContext(identity_did=AGENT, entity_type="agent", resource="r", action="a")
    path = tmp_path / "approvals.db"
    old = ApprovalStore(path)
    asked = old.ask(ctx, "rule", 1)
    old.close()
    with sqlite3.connect(path) as db:
        db.execute("DROP TABLE contexts")
        # The version before this one writes exactly these thirteen
        assert len(db.execute("PRAGMA table_info(approvals)").fetchall()) == 13
    new = ApprovalStore(path)
    assert new.get(asked.approval_id).outside is None
    assert new.ask(ctx, "rule", 1).approval_id == asked.approval_id


def test_counting(tmp_path, monkeypatch):
    log, now = DecisionLog(tmp_path / "d.db", "t", lambda b: b"x", b"k", keep=1_000), [6e8]
    monkeypatch.setattr(decisions.time, "time", lambda: now[0])

    def add(times=1, agent="a", decision="allow", limits=("k",)):
        for _ in range(times):
            log.add("check", limits=limits, agent=agent, action="read", resource="r",
                    decision=decision)
    add(2)
    add(5, agent="b")
    add(4, decision="deny")
    add(limits=())
    assert log.uses("a", "k", 60) == 2 and log.uses("a", "other", 60) == 0
    now[0] += 60 * 60
    assert log.uses("a", "k", 60) == 2 and log.uses("a", "k", 59) == 0
    # Old entries go when the record is full. What was counted stays
    add(2_300, agent="b")
    assert log.uses("a", "k", 61) == 2
    assert log.allowed_before("b", "read", "r") and not log.allowed_before("a", "read", "r")
    now[0] += 60 * 1_500
    add(agent="b")
    assert log._conn.execute("SELECT COUNT(*) FROM uses").fetchone()[0] == 1


def test_a_record_from_before_counting(tmp_path):
    log = DecisionLog(tmp_path / "d.db", "t", lambda b: b"x", b"k")
    log.add("check", agent="a", action="read", resource="r", decision="allow")
    log.add("check", agent="a", action="read", resource="s", decision="deny")
    log.close()
    with sqlite3.connect(tmp_path / "d.db") as db:
        db.executescript("DROP TABLE known; DROP TABLE uses")
    log = DecisionLog(tmp_path / "d.db", "t", lambda b: b"x", b"k")
    assert log.allowed_before("a", "read", "r") and not log.allowed_before("a", "read", "s")
