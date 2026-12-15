"""Console Audit Viewer API routes."""

from __future__ import annotations


from fastapi import APIRouter, HTTPException, Request

router = APIRouter(prefix="/console/audit", tags=["console-audit"])


@router.get("/entries")
async def list_entries(
    request: Request,
    agent_did: str | None = None,
    action: str | None = None,
    result: str | None = None,
    limit: int = 100,
):
    """List audit entries with filters."""
    audit = request.app.state.audit_logger
    entries = audit.query(agent_did=agent_did, action=action, limit=limit)
    if result:
        entries = [e for e in entries if e.result == result]
    return {
        "entries": [
            {
                "entry_id": e.entry_id,
                "timestamp": e.timestamp.isoformat(),
                "agent_did": e.agent_did,
                "peer_did": e.peer_did,
                "action": e.action,
                "result": e.result,
                "metadata": e.metadata,
            }
            for e in entries
        ],
        "count": len(entries),
    }


@router.get("/entries/{entry_id}")
async def get_entry(request: Request, entry_id: str):
    """Get a single audit entry."""
    audit = request.app.state.audit_logger
    entries = audit.query(limit=1000)
    for e in entries:
        if e.entry_id == entry_id:
            return {
                "entry_id": e.entry_id,
                "timestamp": e.timestamp.isoformat(),
                "agent_did": e.agent_did,
                "peer_did": e.peer_did,
                "action": e.action,
                "action_hash": e.action_hash,
                "result": e.result,
                "previous_hash": e.previous_hash,
                "entry_hash": e.entry_hash,
                "metadata": e.metadata,
            }
    raise HTTPException(status_code=404, detail="Entry not found")


@router.get("/verify")
async def verify_chain(request: Request):
    """Verify audit chain integrity."""
    from trusthub.audit.integrity import verify_audit_chain
    from trusthub.exceptions import ChainIntegrityError
    config = request.app.state.config
    try:
        valid, count = verify_audit_chain(path=config.audit_path)
        return {"valid": valid, "count": count}
    except ChainIntegrityError as e:
        return {"valid": False, "error": str(e)}


@router.get("/stats")
async def audit_stats(request: Request):
    """Get audit statistics."""
    audit = request.app.state.audit_logger
    entries = audit.query(limit=10000)
    by_action: dict[str, int] = {}
    by_result: dict[str, int] = {}
    by_agent: dict[str, int] = {}

    for e in entries:
        by_action[e.action] = by_action.get(e.action, 0) + 1
        by_result[e.result] = by_result.get(e.result, 0) + 1
        by_agent[e.agent_did] = by_agent.get(e.agent_did, 0) + 1

    return {
        "total": len(entries),
        "by_action": by_action,
        "by_result": by_result,
        "unique_agents": len(by_agent),
    }


@router.get("/export")
async def export_audit(request: Request, limit: int = 1000):
    """Export audit entries as JSON."""
    audit = request.app.state.audit_logger
    entries = audit.query(limit=limit)
    return [
        {
            "entry_id": e.entry_id,
            "timestamp": e.timestamp.isoformat(),
            "agent_did": e.agent_did,
            "action": e.action,
            "result": e.result,
            "entry_hash": e.entry_hash,
        }
        for e in entries
    ]
