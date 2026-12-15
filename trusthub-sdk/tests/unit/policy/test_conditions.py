"""Rules that only apply after too many times, or after the agent read outside text."""

import sqlite3

import pytest
from pydantic import ValidationError

from trusthub.constants import PolicyEffect
from trusthub.policy.engine import PolicyEngine
from trusthub.policy.models import PolicyRule, PolicySet
from trusthub.policy.store import PolicyStore

ALLOW = PolicyRule(name="all", subject="*", priority=1)


def effect(rule, action="read", resource="customer:7", **known):
    return PolicyEngine(PolicySet(rules=[ALLOW, rule])).evaluate("a", action, resource, **known).effect


@pytest.mark.parametrize("done, stopped", [(0, False), (2, False), (3, True), (None, True)])
def test_a_limit_applies_from_its_number_on(done, stopped):
    rule = PolicyRule(name="few", subject="*", action="read", resource="customer:*",
                      effect="deny", over=3, minutes=5)
    asked = []
    got = effect(rule, past=lambda *what: asked.append(what) or done)
    assert (got == PolicyEffect.DENY) is stopped and asked == [(rule.limit, 5)]


def test_a_limit_counts_what_the_rule_is_about():
    rule = PolicyRule(name="few", subject="*", action="read", resource="customer:*",
                      effect="deny", over=3)
    engine = PolicyEngine(PolicySet(rules=[ALLOW, rule]))
    for counted in (("read", "customer:1"), ("READ", "Customer:1")):  # other spellings as well
        assert engine.limits(*counted) == {rule.limit}
    for other in (("read", "ticket:1"), ("write", "customer:1")):
        assert engine.limits(*other) == set()


def test_outside_text():
    rule = PolicyRule(name="careful", subject="*", action="send", effect="ask", after_outside=True)
    assert effect(rule, "send", outside=False) == PolicyEffect.ALLOW
    assert effect(rule, "send", outside=True) == PolicyEffect.ASK
    assert effect(rule, "read", outside=True) == PolicyEffect.ALLOW


def test_what_is_not_known_counts_as_met():
    assert effect(PolicyRule(name="r", subject="*", effect="ask", after_outside=True)) == "ask"
    assert effect(PolicyRule(name="r", subject="*", effect="deny", over=9)) == "deny"


def test_both_conditions_have_to_hold():
    rule = PolicyRule(name="r", subject="*", effect="deny", over=1, after_outside=True)
    assert effect(rule, outside=True, past=lambda *_: 1) == "deny"
    assert effect(rule, outside=False, past=lambda *_: 1) == "allow"
    assert effect(rule, outside=True, past=lambda *_: 0) == "allow"


@pytest.mark.parametrize("kind", ["allow", "audit_only"])
def test_a_rule_that_allows_cannot_have_a_condition(kind):
    for condition in ({"over": 1}, {"after_outside": True}):
        with pytest.raises(ValidationError):
            PolicyRule(name="r", subject="*", effect=kind, **condition)


def test_kept_in_the_file_and_an_older_version_refuses(tmp_path):
    rule = PolicyRule(name="r", subject="*", effect="ask", approvals=2, over=3, minutes=9,
                      after_outside=True)
    PolicyStore(tmp_path / "p.db").add_rule(rule)
    assert PolicyStore(tmp_path / "p.db").list_rules() == [rule]
    with sqlite3.connect(tmp_path / "p.db") as db:
        assert db.execute("SELECT effect FROM policy_rules").fetchone() == ("deny",)


def test_a_file_from_before_conditions(tmp_path):
    PolicyStore(tmp_path / "p.db").add_rule(ALLOW)
    with sqlite3.connect(tmp_path / "p.db") as db:
        for column in ("over", "minutes", "after_outside"):
            db.execute(f"ALTER TABLE policy_rules DROP COLUMN {column}")
    assert PolicyStore(tmp_path / "p.db").list_rules() == [ALLOW]
