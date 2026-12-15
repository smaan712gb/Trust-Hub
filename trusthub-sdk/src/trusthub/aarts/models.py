"""AARTS data models."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field

from trusthub.constants import AARTSDecision, EntityType


class RuntimeContext(BaseModel):
    """Runtime context provided by the Host to the Security Engine."""

    model_config = ConfigDict(frozen=True)

    identity_did: str
    entity_type: EntityType
    session_id: str | None = None
    skill_ids: list[str] = Field(default_factory=list)  # Skill IDs being invoked
    resource: str = ""
    action: str = ""
    ip_address: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    details: str = ""  # shown to the person who has to approve, such as the exact SQL
    approval_id: str | None = None  # a yes that was given for exactly this request
    key_id: str = ""  # what the caller signed in with


class AARTSRequest(BaseModel):
    """A request flowing through the AARTS protocol.

    Host -> Adapter -> Security Engine -> decision
    """

    model_config = ConfigDict(frozen=True)

    request_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    context: RuntimeContext
    payload: dict = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AARTSResponse(BaseModel):
    """Security Engine's decision on an AARTS request."""

    model_config = ConfigDict(frozen=True)

    request_id: str
    decision: AARTSDecision
    reason: str = ""
    modified_payload: dict | None = None  # only set when decision is MODIFY
    alerts: list[str] = Field(default_factory=list)  # alert IDs generated
    approval_id: str | None = None  # set when a person has to decide, or has decided
    engine_version: str = ""
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AARTSPolicy(BaseModel):
    """A runtime safety policy evaluated by the Security Engine."""

    model_config = ConfigDict(frozen=True)

    policy_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    name: str
    description: str = ""
    entity_types: list[EntityType] = Field(
        default_factory=lambda: [EntityType.AGENT, EntityType.HUMAN, EntityType.ORCHESTRATOR]
    )
    required_skill_ids: list[str] = Field(default_factory=list)
    blocked_skill_ids: list[str] = Field(default_factory=list)
    max_anomaly_score: float = Field(default=0.7, ge=0.0, le=1.0)
    allowed_resources: list[str] = Field(default_factory=lambda: ["*"])
    blocked_resources: list[str] = Field(default_factory=list)
    require_verified_skills: bool = False
    enabled: bool = True
