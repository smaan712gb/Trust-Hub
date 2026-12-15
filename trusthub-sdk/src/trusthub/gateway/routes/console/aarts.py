"""Console AARTS (AI Agent Runtime Safety Standard) API routes."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, model_validator

from trusthub.aarts.approvals import Approval, ApprovalError
from trusthub.constants import EntityType
from trusthub.gateway.routes.console.models import (
    Globs,
    Name,
    Pattern,
    Patterns,
    Value,
    key_of,
    note,
    require_own_identity,
)

# Every check reads all of these, so they bound how long one check can take
MAX_POLICIES = 100
MAX_PATTERNS = 500
MAX_QUESTION_MARKS = 25

MAX_TEXT = 4_000
MAX_CHANGES = 20  # of one report that are named in the record

router = APIRouter(prefix="/console/aarts", tags=["console-aarts"])


Fact = Annotated[str, Field(min_length=1, max_length=300)]


class AARTSCheckRequest(BaseModel):
    identity_did: Pattern
    entity_type: EntityType
    resource: Value
    action: Name
    skill_ids: list[Pattern] = Field(default_factory=list, max_length=20)
    session_id: Name | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    # Shown to the person who has to approve, and part of what they approve. No private data
    details: str = Field(default="", max_length=4_000)
    # What your own code knows about this request, not what the agent says. Shown to that person
    # as well, and kept in the record. For Trust Vault, send what ``explain`` returns
    facts: dict[Fact, Fact] = Field(default_factory=dict, max_length=10)
    # Where text came from that the agent read since a person last told it something, and that
    # somebody outside could have written. [] if there is none. Leave it out if you do not know
    outside: list[Fact] | None = Field(default=None, max_length=20)
    # Why a person has to approve this even if your rules allow it
    ask_person: str = Field(default="", max_length=300)
    # Fingerprint of the tool's description. If it is another one than at the first use of this
    # resource, a person has to approve
    tool: str = Field(default="", max_length=128)
    # All that the tool says about itself. Kept and shown only when a person has to look at it
    tool_text: str = Field(default="", max_length=MAX_TEXT)
    approval_id: Name | None = None

    @model_validator(mode="after")
    def _not_too_much(self) -> AARTSCheckRequest:
        # Kept in the record for every check, and an agent's own key can send it
        if len(json.dumps([self.facts, self.outside])) > MAX_TEXT:
            raise ValueError(f"facts and outside together can have {MAX_TEXT} characters")
        return self


class AddPolicyRequest(BaseModel):
    name: Name
    description: Value = ""
    entity_types: list[EntityType] = Field(
        default_factory=lambda: [EntityType.AGENT, EntityType.HUMAN, EntityType.ORCHESTRATOR],
        min_length=1, max_length=10,
    )
    required_skill_ids: Patterns = Field(default_factory=list)
    blocked_skill_ids: Patterns = Field(default_factory=list)
    max_anomaly_score: float = Field(default=0.7, ge=0, le=1)
    allowed_resources: Globs = Field(default_factory=lambda: ["*"])
    blocked_resources: Globs = Field(default_factory=list)
    require_verified_skills: bool = False


@router.post("/check")
async def aarts_check(request: Request, body: AARTSCheckRequest):
    """Check a request through the AARTS security engine."""
    adapter = request.app.state.aarts_adapter
    if not adapter:
        raise HTTPException(status_code=503, detail="AARTS is not enabled")
    require_own_identity(request, body.identity_did)
    response = adapter.check_request(
        identity_did=body.identity_did,
        entity_type=body.entity_type,
        resource=body.resource,
        action=body.action,
        skill_ids=body.skill_ids,
        session_id=body.session_id,
        metadata=body.metadata,
        details=body.details,
        facts=body.facts,
        outside=body.outside,
        ask_person=body.ask_person,
        tool=body.tool,
        tool_text=body.tool_text,
        approval_id=body.approval_id,
        key_id=key_of(request),
    )
    return response.model_dump(mode="json")


@router.get("/policies")
async def list_policies(request: Request):
    """List all AARTS runtime safety policies."""
    engine = request.app.state.security_engine
    if not engine:
        raise HTTPException(status_code=503, detail="AARTS is not enabled")
    policies = engine.get_policies()
    return {
        "policies": [p.model_dump(mode="json") for p in policies],
        "total": len(policies),
    }


@router.post("/policies")
async def add_policy(request: Request, body: AddPolicyRequest):
    """Add a new AARTS runtime safety policy."""
    from trusthub.aarts.models import AARTSPolicy

    engine = request.app.state.security_engine
    if not engine:
        raise HTTPException(status_code=503, detail="AARTS is not enabled")
    if len(engine.get_policies()) >= MAX_POLICIES:
        raise HTTPException(status_code=409, detail=f"At most {MAX_POLICIES} policies")
    texts = [
        text for p in (*engine.get_policies(), body)
        for text in (*p.allowed_resources, *p.blocked_resources, *p.required_skill_ids,
                     *p.blocked_skill_ids)
        if text != "*"
    ]
    if len(texts) > MAX_PATTERNS:
        raise HTTPException(
            status_code=409, detail=f"At most {MAX_PATTERNS} resources and skills in all policies"
        )
    if sum("?" in text for text in texts) > MAX_QUESTION_MARKS:
        raise HTTPException(
            status_code=409, detail=f"At most {MAX_QUESTION_MARKS} patterns with ?. Use * instead"
        )
    policy = AARTSPolicy(
        name=body.name,
        description=body.description,
        entity_types=body.entity_types,
        required_skill_ids=body.required_skill_ids,
        blocked_skill_ids=body.blocked_skill_ids,
        max_anomaly_score=body.max_anomaly_score,
        allowed_resources=body.allowed_resources,
        blocked_resources=body.blocked_resources,
        require_verified_skills=body.require_verified_skills,
    )
    engine.add_policy(policy)
    note(request, "runtime policy saved", policy=policy.model_dump(mode="json"))
    return {"status": "created", "policy_id": policy.policy_id, "name": policy.name}


@router.delete("/policies/{policy_id}")
async def remove_policy(request: Request, policy_id: str):
    """Remove an AARTS policy."""
    engine = request.app.state.security_engine
    if not engine:
        raise HTTPException(status_code=503, detail="AARTS is not enabled")
    removed = engine.remove_policy(policy_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Policy not found")
    note(request, "runtime policy removed", policy_id=policy_id)
    return {"status": "removed", "policy_id": policy_id}


def _shown(approval: Approval, request: Request) -> dict:
    mine = key_of(request)
    return {
        **asdict(approval),
        "votes": [{"person": v["person"], "approve": v["approve"], "at": v["at"],
                   "this_key": bool(mine) and v["key"] == mine} for v in approval.votes],
    }


class VoteRequest(BaseModel):
    person: str = Field(min_length=1, max_length=100)
    approve: bool


@router.get("/approvals")
async def list_approvals(request: Request, limit: int = 50):
    """Requests that wait for a person, oldest first, and the latest answers."""
    store, limit = request.app.state.approvals, max(1, min(limit, 500))
    return {"waiting": [_shown(a, request) for a in store.waiting(500)],
            "answered": [_shown(a, request) for a in store.answered(limit)]}


@router.post("/approvals/{approval_id}")
async def vote(request: Request, approval_id: str, body: VoteRequest):
    """Say yes or no to one exact request. An agent's own key cannot use this."""
    store = request.app.state.approvals
    try:
        approval = store.vote(approval_id, body.person, body.approve, key_of(request))
    except ApprovalError as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    note(request, "approved" if body.approve else "refused", person=approval.votes[-1]["person"],
         approval=approval_id, agent=approval.agent, action=approval.action,
         resource=approval.resource, state=approval.state)
    return _shown(approval, request)


class GuardReport(BaseModel):
    """What ``trusthub guard status --report`` sends: names, and codes that change with them."""

    identity_did: Pattern
    things: dict[Fact, Annotated[str, Field(max_length=100)]] = Field(max_length=200)
    # Seconds until the next one. 0: not known. Leave it out and it stays as it was
    every: int | None = Field(default=None, ge=0, le=86_400)


def _note_silent(request: Request) -> None:
    """Nothing runs by itself here, so each look at the record also looks for silent guards."""
    for agent in request.app.state.guards.newly_silent():
        note(request, "guard silent", agent=agent)


@router.post("/guards")
async def report_guard(request: Request, body: GuardReport):
    """A guarded computer says how it is set up. Changes wait until a person agrees."""
    require_own_identity(request, body.identity_did)
    try:
        new = request.app.state.guards.report(body.identity_did, body.things, body.every)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    if new:
        note(request, "guard changed", agent=body.identity_did, changes=_named(new))
    return {"new_changes": len(new)}


@router.get("/guards")
async def list_guards(request: Request):
    """Every computer that reported, what changed since a person agreed, and who is silent."""
    _note_silent(request)
    return {"guards": request.app.state.guards.all()}


def _named(changes: list[str]) -> list[str]:
    more = len(changes) - MAX_CHANGES
    return [c[:150] for c in changes[:MAX_CHANGES]] + ([f"and {more} more"] if more > 0 else [])


class AgreeRequest(BaseModel):
    person: str = Field(min_length=1, max_length=100)
    seen: str = Field(max_length=100)  # the ``code`` that came with the changes


@router.post("/guards/{agent:path}/agree")
async def agree_guard(request: Request, agent: str, body: AgreeRequest):
    """These changes are fine. An agent's own key cannot use this."""
    try:
        changes = request.app.state.guards.agree(agent, body.seen)
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e)) from None
    if changes is None:
        raise HTTPException(status_code=404, detail="This agent never reported")
    note(request, "guard change agreed", agent=agent, person=body.person,
         changes=_named(changes))
    return {"agreed": changes}


@router.delete("/guards/{agent:path}")
async def forget_guard(request: Request, agent: str):
    """For a computer that is no longer used."""
    if not request.app.state.guards.forget(agent):
        raise HTTPException(status_code=404, detail="This agent never reported")
    note(request, "guard forgotten", agent=agent)
    return {"status": "forgotten"}


@router.get("/decisions")
async def list_decisions(
    request: Request, limit: int = 50, before: int | None = None, agent: str | None = None,
    after: int | None = None,
):
    """The decision record, newest first. ``before`` is the number of an entry.

    With ``after``, the entries that follow that number, oldest first.
    """
    _note_silent(request)
    if after is not None:
        entries = request.app.state.decisions.following(after, max(1, min(limit, 500)))
        return {"entries": entries}
    entries = request.app.state.decisions.entries(max(1, min(limit, 500)), before, agent)
    return {"entries": entries}


@router.get("/decisions/receipt")
async def decision_receipt(request: Request):
    """A signature over everything up to now. Keep it outside Trust Hub."""
    receipt = request.app.state.decisions.receipt()
    if receipt is None:
        raise HTTPException(status_code=404, detail="Nothing is recorded yet")
    return asdict(receipt)


@router.get("/decisions/export")
def export_decisions(request: Request):
    """The whole record, for ``trusthub decisions FILE``."""
    return StreamingResponse(
        request.app.state.decisions.lines(), media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="decisions.jsonl"'})
