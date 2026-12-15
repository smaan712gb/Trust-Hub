"""Console Policy Management API routes."""

from __future__ import annotations

from collections.abc import Iterable

from fastapi import APIRouter, HTTPException, Request
from pydantic import ValidationError

from trusthub.constants import EntityType
from trusthub.gateway.routes.console.models import (
    AddBindingRequest,
    AddRoleRequest,
    AddRuleRequest,
    PolicyTestRequest,
    RemoveBindingRequest,
    note,
)
from trusthub.policy.models import PolicyRule, Role, RoleBinding

MAX_RULES = 500
MAX_LIMITS = 50  # rules that count what an agent did. Each is looked up at every check
MAX_ROLES = 100
MAX_SUBJECTS = 1_000
MAX_QUESTION_MARKS = 50

router = APIRouter(prefix="/console/policy", tags=["console-policy"])


@router.get("/rules")
async def list_rules(request: Request):
    """List all policy rules, and the answer when none of them fits."""
    store = request.app.state.policy_store
    rules = store.list_rules()
    return {
        "rules": [r.model_dump() for r in rules],
        "default_effect": request.app.state.policy_engine.policy_set.default_effect.value,
    }


@router.post("/rules")
async def add_rule(request: Request, body: AddRuleRequest):
    """Add a policy rule."""
    store = request.app.state.policy_store
    names = {r.name for r in store.list_rules()}
    if body.name not in names and len(names) >= MAX_RULES:
        raise HTTPException(status_code=409, detail=f"At most {MAX_RULES} rules")
    others = [r for r in store.list_rules() if r.name != body.name]
    if body.over and sum(r.over > 0 for r in others) >= MAX_LIMITS:
        raise HTTPException(status_code=409, detail=f"At most {MAX_LIMITS} rules with a limit")
    _limit_question_marks(
        f"{r.subject}{r.action}{r.resource}" for r in (*store.list_rules(), body)
    )
    try:
        rule = PolicyRule(**body.model_dump())
    except ValidationError as e:
        raise HTTPException(status_code=422, detail=e.errors()[0]["msg"]) from None
    store.add_rule(rule)
    _reload_engine(request)
    note(request, "rule saved", rule=rule.model_dump(mode="json"))
    return {"status": "added", "rule": rule.model_dump()}


@router.delete("/rules/{name:path}")  # names can hold a "/", as in "files/*"
async def remove_rule(request: Request, name: str):
    """Remove a policy rule by name."""
    store = request.app.state.policy_store
    store.remove_rule(name)
    _reload_engine(request)
    note(request, "rule removed", name=name)
    return {"status": "removed", "name": name}


@router.get("/roles")
async def list_roles(request: Request):
    """List all roles."""
    store = request.app.state.policy_store
    roles = store.list_roles()
    return {"roles": [r.model_dump() for r in roles.values()]}


@router.post("/roles")
async def add_role(request: Request, body: AddRoleRequest):
    """Add a role."""
    store = request.app.state.policy_store
    roles = store.list_roles()
    if body.name not in roles and len(roles) >= MAX_ROLES:
        raise HTTPException(status_code=409, detail=f"At most {MAX_ROLES} roles")
    role = Role(name=body.name, capabilities=body.capabilities)
    store.add_role(role)
    _reload_engine(request)
    note(request, "role saved", role=role.model_dump(mode="json"))
    return {"status": "added", "role": role.model_dump()}


@router.delete("/roles/{name:path}")
async def remove_role(request: Request, name: str):
    """Remove a role."""
    store = request.app.state.policy_store
    store.remove_role(name)
    _reload_engine(request)
    note(request, "role removed", name=name)
    return {"status": "removed", "name": name}


@router.get("/bindings")
async def list_bindings(request: Request):
    """List all role bindings."""
    store = request.app.state.policy_store
    bindings = store.list_bindings()
    return {"bindings": [b.model_dump() for b in bindings]}


@router.post("/bindings")
async def add_binding(request: Request, body: AddBindingRequest):
    """Add a role binding."""
    store = request.app.state.policy_store
    if sum(len(b.subjects) for b in store.list_bindings()) + len(body.subjects) > MAX_SUBJECTS:
        raise HTTPException(status_code=409, detail=f"At most {MAX_SUBJECTS} role members")
    _limit_question_marks(
        s for b in (*store.list_bindings(), body) for s in b.subjects
    )
    for subject in body.subjects:
        store.add_binding(body.role, subject)
    _reload_engine(request)
    note(request, "role given", role=body.role, subjects=body.subjects)
    binding = RoleBinding(role=body.role, subjects=body.subjects)
    return {"status": "added", "binding": binding.model_dump()}


@router.delete("/bindings")
async def remove_binding(request: Request, body: RemoveBindingRequest):
    """Remove a role binding."""
    store = request.app.state.policy_store
    for subject in body.subjects:
        store.remove_binding(body.role, subject)
    _reload_engine(request)
    note(request, "role taken away", role=body.role, subjects=body.subjects)
    return {"status": "removed"}


@router.post("/test")
async def test_policy(request: Request, body: PolicyTestRequest):
    """Test a policy evaluation (dry-run)."""
    engine = request.app.state.policy_engine
    try:
        # An agent that is not registered is treated as an agent, as in a real check
        decision = engine.evaluate(
            body.agent_did, body.action, body.resource, entity_type=EntityType.AGENT.value
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return {
        "effect": decision.effect.value,
        "matched_rule": decision.matched_rule,
        "reason": decision.reason,
    }


@router.get("/export")
async def export_policy(request: Request):
    """Export the current policy set as JSON."""
    store = request.app.state.policy_store
    policy_set = store.to_policy_set()
    return policy_set.model_dump()


def _limit_question_marks(texts: Iterable[str]) -> None:
    if sum("?" in text for text in texts) > MAX_QUESTION_MARKS:
        raise HTTPException(
            status_code=409, detail=f"At most {MAX_QUESTION_MARKS} patterns with ?. Use * instead"
        )


def _reload_engine(request: Request) -> None:
    """Hot-reload the policy engine from the store."""
    store = request.app.state.policy_store
    engine = request.app.state.policy_engine
    engine.update_policy(store.to_policy_set())
