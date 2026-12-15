"""Request/response models for the console API."""

from __future__ import annotations

from typing import Annotated

from fastapi import HTTPException, Request
from pydantic import AfterValidator, BaseModel, BeforeValidator, Field

from trusthub.constants import PolicyEffect
from trusthub.policy.matching import MAX_VALUE


def _simple_wildcards(pattern: str) -> str:
    if "[" in pattern:
        raise ValueError("use * or ? as a wildcard, not [ ]")
    return pattern


def _lower(value: object) -> object:
    return value.lower() if isinstance(value, str) else value


Name = Annotated[str, Field(max_length=128)]
Pattern = Annotated[str, Field(max_length=256)]
Glob = Annotated[Pattern, AfterValidator(_simple_wildcards)]
Patterns = Annotated[list[Pattern], Field(max_length=100)]
Globs = Annotated[list[Glob], Field(max_length=100)]
Value = Annotated[str, Field(max_length=MAX_VALUE)]
# One word, without "#": spaces and key names could write the same identity twice
Identity = Annotated[str, Field(pattern=r"^[!-\"$-~]{1,256}\z")]


def require_own_identity(request: Request, identity_did: str) -> None:
    """Refuse an agent's key that speaks for someone else."""
    principal = getattr(request.state, "principal", None)
    if principal is not None and principal.identity_did not in (None, identity_did):
        raise HTTPException(
            status_code=403, detail=f"This key is only for {principal.identity_did}."
        )


def key_of(request: Request) -> str:
    """What the caller signed in with. Empty on a gateway without sign-in."""
    principal = getattr(request.state, "principal", None)
    return principal.key_id if principal is not None else ""


def note(request: Request, kind: str, **facts) -> None:
    """Put a change that a person made in the decision record, signed at once."""
    request.app.state.decisions.add(kind, seal=True, key=key_of(request), **facts)


class CreateDIDRequest(BaseModel):
    """Request to create a new DID."""
    org: Name
    entity_type: Name = "agent"
    capabilities: Patterns = Field(default_factory=list)
    security_level: int = 3


class PolicyTestRequest(BaseModel):
    """Request to test a policy evaluation."""
    agent_did: Pattern
    action: Value = "*"
    resource: Value = "*"


class AddRuleRequest(BaseModel):
    """Request to add a policy rule."""
    name: Name
    subject: Glob
    action: Glob = "*"
    resource: Glob = "*"
    effect: Annotated[PolicyEffect, BeforeValidator(_lower)] = PolicyEffect.ALLOW
    priority: int = 100
    approvals: int = Field(default=1, ge=1, le=2)
    over: int = Field(default=0, ge=0, le=10_000)
    minutes: int = Field(default=60, ge=1, le=1_440)
    after_outside: bool = False


class AddRoleRequest(BaseModel):
    """Request to add a role."""
    name: Name
    capabilities: Patterns = Field(default_factory=list)


class AddBindingRequest(BaseModel):
    """Request to add a role binding."""
    role: Name
    subjects: Globs


class RemoveBindingRequest(BaseModel):
    """Request to remove a role binding."""
    role: Name
    subjects: Patterns


class FederationConfigRequest(BaseModel):
    """Request to configure federation."""
    trusted_orgs: Patterns = Field(default_factory=list)
    trust_mode: Name = "direct"
