"""Policy data models — roles, rules, policy sets, and decisions."""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, ConfigDict, Field, model_validator

from trusthub.constants import PolicyEffect


class Role(BaseModel):
    """A named role with a list of allowed capability patterns."""

    model_config = ConfigDict(frozen=True)

    name: str
    capabilities: list[str] = Field(default_factory=list)


class PolicyRule(BaseModel):
    """A single access control rule.

    Subject patterns match against:
      - Exact DID: "did:trusthub:acme:abc123"
      - DID glob: "did:trusthub:acme:*"
      - Role: "role:operator"
      - Entity type: "entity:agent"

    Action and resource patterns support glob wildcards (* matches anything).

    A rule that refuses or asks can have conditions. All of them have to hold. If it cannot be
    told whether one holds, it does:
      - ``over`` 20 and ``minutes`` 60: only after the agent was allowed this 20 times in an hour.
        Counting starts when the rule is saved
      - ``after_outside``: only after the agent read text that somebody outside could have written
    """

    model_config = ConfigDict(frozen=True)

    name: str
    subject: str
    action: str = "*"
    resource: str = "*"
    effect: PolicyEffect = PolicyEffect.ALLOW
    priority: int = 100
    approvals: int = Field(default=1, ge=1, le=2)  # people needed, if effect is ASK
    over: int = Field(default=0, ge=0, le=10_000)  # 0: no such condition
    minutes: int = Field(default=60, ge=1, le=1_440)
    after_outside: bool = False

    @model_validator(mode="after")
    def _only_stricter(self) -> PolicyRule:
        # In doubt a condition holds. For a rule that allows, that would be the wrong way round
        if (self.over or self.after_outside) and self.effect not in (
                PolicyEffect.DENY, PolicyEffect.ASK):
            raise ValueError("Only a rule that refuses or asks a person can have a condition")
        return self

    @property
    def limit(self) -> str:
        """Names what ``over`` counts, the same for every rule with these patterns."""
        return hashlib.sha256(json.dumps([self.action, self.resource]).encode()).hexdigest()[:32]

    @property
    def condition(self) -> str:
        """In words, such as " after 20 in 60 minutes", or nothing."""
        return (f" after {self.over} in {self.minutes} minutes" if self.over else "") + (
            " after the agent read something from outside" if self.after_outside else "")


class RoleBinding(BaseModel):
    """Binds a role to a set of subject patterns."""

    model_config = ConfigDict(frozen=True)

    role: str
    subjects: list[str] = Field(default_factory=list)


class PolicySet(BaseModel):
    """A complete policy configuration."""

    version: str = "1.0"
    default_effect: PolicyEffect = PolicyEffect.DENY
    roles: dict[str, Role] = Field(default_factory=dict)
    bindings: list[RoleBinding] = Field(default_factory=list)
    rules: list[PolicyRule] = Field(default_factory=list)


class PolicyDecision(BaseModel):
    """Result of a policy evaluation."""

    model_config = ConfigDict(frozen=True)

    effect: PolicyEffect
    matched_rule: PolicyRule | None = None
    reason: str = ""
