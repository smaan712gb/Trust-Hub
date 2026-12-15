"""AARTS Adapter — bridges between Host applications and the Security Engine."""

from __future__ import annotations

import logging

from trusthub.constants import AARTSDecision, EntityType
from trusthub.exceptions import AARTSPolicyViolationError
from trusthub.aarts.engine import SecurityEngine
from trusthub.aarts.models import AARTSRequest, AARTSResponse, RuntimeContext

logger = logging.getLogger(__name__)


class AARTSAdapter:
    """Adapter layer in the AARTS protocol.

    Sits between the Host (gateway/application) and the Security Engine.
    Translates application-level requests into AARTS protocol format
    and enforces the engine's decisions.
    """

    def __init__(self, engine: SecurityEngine) -> None:
        self._engine = engine

    def check_request(
        self,
        identity_did: str,
        entity_type: EntityType,
        resource: str,
        action: str,
        skill_ids: list[str] | None = None,
        session_id: str | None = None,
        payload: dict | None = None,
        metadata: dict[str, str] | None = None,
        details: str = "",
        approval_id: str | None = None,
        key_id: str = "",
        facts: dict[str, str] | None = None,
        outside: list[str] | None = None,
        ask_person: str = "",
        tool: str = "",
        tool_text: str = "",
    ) -> AARTSResponse:
        """Check a request through the AARTS protocol.

        Constructs the runtime context, creates the AARTS request,
        and evaluates it through the Security Engine.
        """
        context = RuntimeContext(
            identity_did=identity_did,
            entity_type=entity_type,
            session_id=session_id,
            skill_ids=skill_ids or [],
            resource=resource,
            action=action,
            metadata=metadata or {},
            details=details,
            facts=facts or {},
            outside=outside,
            ask_person=ask_person,
            tool=tool,
            tool_text=tool_text,
            approval_id=approval_id,
            key_id=key_id,
        )
        request = AARTSRequest(
            context=context,
            payload=payload or {},
        )
        return self._engine.evaluate(request)

    def enforce(
        self,
        identity_did: str,
        entity_type: EntityType,
        resource: str,
        action: str,
        skill_ids: list[str] | None = None,
        session_id: str | None = None,
        payload: dict | None = None,
        metadata: dict[str, str] | None = None,
        details: str = "",
        approval_id: str | None = None,
        key_id: str = "",
        facts: dict[str, str] | None = None,
        outside: list[str] | None = None,
        ask_person: str = "",
        tool: str = "",
        tool_text: str = "",
    ) -> AARTSResponse:
        """Check and enforce — raises AARTSPolicyViolationError on deny.

        Use this when you want to halt execution on policy violation.
        """
        response = self.check_request(
            identity_did=identity_did,
            entity_type=entity_type,
            resource=resource,
            action=action,
            skill_ids=skill_ids,
            session_id=session_id,
            payload=payload,
            metadata=metadata,
            details=details,
            approval_id=approval_id,
            key_id=key_id,
            facts=facts,
            outside=outside,
            ask_person=ask_person,
            tool=tool,
            tool_text=tool_text,
        )
        if response.decision not in (AARTSDecision.ALLOW, AARTSDecision.MODIFY):
            raise AARTSPolicyViolationError(
                f"AARTS {response.decision.value}: {response.reason}"
            )
        return response
