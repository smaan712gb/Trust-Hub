"""AARTS Security Engine — evaluates runtime safety policies.

Deny-by-default: if the engine fails for any reason, the request is denied.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path

from trusthub.aarts.approvals import ApprovalError, ApprovalStore
from trusthub.aarts.models import (
    AARTSPolicy,
    AARTSRequest,
    AARTSResponse,
    RuntimeContext,
)
from trusthub.adr.detector import BehaviorMonitor
from trusthub.adr.models import BehaviorEvent
from trusthub.adr.responder import IncidentResponder
from trusthub.constants import (
    AARTS_DEFAULT_ON_ENGINE_FAILURE,
    AARTSDecision,
    BehaviorEventType,
    EntityType,
    PolicyEffect,
    ResponseAction,
)
from trusthub.identity.resolver import DIDResolver
from trusthub.policy.engine import PolicyEngine
from trusthub.policy.matching import allowed, blocked, check_text
from trusthub.skillid.registry import SkillRegistry

logger = logging.getLogger(__name__)

# No spaces, control characters or "#key" ending: those could name the same identity twice
_IDENTITY = re.compile(r"[!-\"$-~]{1,256}")

_NOT_REFUSED = (AARTSDecision.ALLOW, AARTSDecision.NEEDS_APPROVAL)


class SecurityEngine:
    """AARTS Security Engine.

    Evaluates requests against runtime safety policies, integrating
    ADR behavioral analysis and Skill ID verification. Applies the
    same security policies to humans and agents.

    With an incident responder, every request is also recorded as behavior: the request
    is scored against the identity's baseline, and a detected threat can refuse it or
    quarantine the identity.

    Key principle: deny-by-default on engine failure.
    """

    def __init__(
        self,
        policies: list[AARTSPolicy] | None = None,
        behavior_monitor: BehaviorMonitor | None = None,
        skill_registry: SkillRegistry | None = None,
        incident_responder: IncidentResponder | None = None,
        policy_path: Path | str | None = None,
        resolver: DIDResolver | None = None,
        rules: PolicyEngine | None = None,
        approvals: ApprovalStore | None = None,
        record: Callable[[RuntimeContext, AARTSResponse], object] | None = None,
        past: Callable[[str, str, int], int | None] | None = None,
    ) -> None:
        """With ``policy_path``, policies are kept in that SQLite file and survive a restart.

        If saved policies cannot be read, this raises: running without them would allow
        what they refuse.

        With ``resolver``, a registered identity's type comes from its DID document, not from
        the caller. Rules for agents also apply to an identity that is not registered, so
        claiming to be something else does not avoid them.

        With ``rules``, a request also has to pass those access rules: which identity may do
        which action on which resource.

        With ``approvals``, such a rule can ask a person first. Without it, that rule refuses.

        ``record`` is called with every answer. If it fails, the request is refused: nothing is
        allowed without a trace.

        ``past`` tells how often an identity was allowed what a limit counts, in so many minutes,
        such as ``DecisionLog.uses``. Without it, a rule with a limit always applies. What
        ``record`` writes has to count there, see ``PolicyEngine.limits``.
        """
        # Deciding and recording are one step: two at once could both be the last one allowed
        self._one_by_one = threading.RLock()
        self._past = past
        self._approvals = approvals
        self._record = record
        self._rules = rules
        self._resolver = resolver
        self._policies = list(policies or [])
        self._policy_path = Path(policy_path) if policy_path else None
        if self._policy_path:
            self._policy_path.parent.mkdir(parents=True, exist_ok=True)
            with self._saved() as db:
                db.execute("CREATE TABLE IF NOT EXISTS runtime_policies"
                           " (policy_id TEXT PRIMARY KEY, policy TEXT NOT NULL)")
                rows = db.execute("SELECT policy FROM runtime_policies ORDER BY rowid").fetchall()
            self._policies += [AARTSPolicy.model_validate_json(row[0]) for row in rows]
        self._responder = incident_responder
        self._monitor = incident_responder.monitor if incident_responder else behavior_monitor
        self._skill_registry = skill_registry
        self._version = "1.0.0"

    def add_policy(self, policy: AARTSPolicy) -> None:
        """Add a runtime safety policy."""
        if self._policy_path:
            with self._saved() as db:
                db.execute("INSERT INTO runtime_policies VALUES (?, ?)",
                           (policy.policy_id, policy.model_dump_json()))
        self._policies.append(policy)

    def remove_policy(self, policy_id: str) -> bool:
        """Remove a policy by ID."""
        if self._policy_path:
            with self._saved() as db:
                db.execute("DELETE FROM runtime_policies WHERE policy_id = ?", (policy_id,))
        before = len(self._policies)
        self._policies = [p for p in self._policies if p.policy_id != policy_id]
        return len(self._policies) < before

    @contextmanager
    def _saved(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(str(self._policy_path))) as db, db:
            yield db

    def evaluate(self, request: AARTSRequest) -> AARTSResponse:
        """Evaluate a request against all active policies.

        Returns ALLOW if all policies pass, NEEDS_APPROVAL if a person has to say yes first,
        DENY/MODIFY/QUARANTINE otherwise. On any internal error, returns DENY (deny-by-default).
        """
        with self._one_by_one:
            return self._answer_and_record(request)

    def _answer_and_record(self, request: AARTSRequest) -> AARTSResponse:
        response = self._answer(request)
        if self._record is None:
            return response
        try:
            self._record(request.context, response)
        except Exception as e:
            logger.error("Could not record a decision: %s — denying by default", e)
            return response.model_copy(update={
                "decision": AARTS_DEFAULT_ON_ENGINE_FAILURE,
                "reason": "The decision could not be recorded (deny-by-default)",
            })
        return response

    def _answer(self, request: AARTSRequest) -> AARTSResponse:
        try:
            try:
                request = self._verified(request)
            except ValueError as e:
                return AARTSResponse(
                    request_id=request.request_id,
                    decision=AARTSDecision.DENY,
                    reason=str(e),
                    engine_version=self._version,
                )
            if self._responder:
                return self._evaluate_and_record(request, self._responder)
            return self._evaluate_internal(request)
        except Exception as e:
            logger.error("AARTS engine failure: %s — denying by default", e)
            return AARTSResponse(
                request_id=request.request_id,
                decision=AARTS_DEFAULT_ON_ENGINE_FAILURE,
                reason=f"Engine failure (deny-by-default): {e}",
                engine_version=self._version,
            )

    def _verified(self, request: AARTSRequest) -> AARTSRequest:
        """Check the identity and resource text, and take the entity type from the resolver."""
        ctx = request.context
        if not _IDENTITY.fullmatch(ctx.identity_did):
            raise ValueError("The identity must be one word of plain characters, without '#'")
        check_text(ctx.resource)
        check_text(ctx.action, "action")
        if self._resolver and self._resolver.is_registered(ctx.identity_did):
            document = self._resolver.resolve(ctx.identity_did)
            if document.deactivated:
                raise ValueError("The identity is deactivated")
            ctx = ctx.model_copy(update={"entity_type": document.trust_hub.entity_type})
            return request.model_copy(update={"context": ctx})
        return request

    def _evaluate_and_record(
        self, request: AARTSRequest, responder: IncidentResponder
    ) -> AARTSResponse:
        """Evaluate a request, record it as behavior and act on what is detected."""
        ctx = request.context
        # Only these fields are stored. Caller metadata and payload may hold private data.
        event = BehaviorEvent(
            identity_did=ctx.identity_did,
            entity_type=ctx.entity_type,
            event_type=BehaviorEventType.API_CALL,
            resource=ctx.resource,
            details={"source": "aarts", "action": ctx.action},
        )
        quarantined = self._check_quarantine(request)
        if quarantined:
            return quarantined
        anomalous = self._check_anomaly(request, responder.monitor.score_event(event))
        response = anomalous or self._check_policies(request)

        details = {**event.details, "decision": response.decision.value}
        if response.decision not in _NOT_REFUSED:
            details["refused_by"] = "anomaly" if anomalous else "policy"
        incident = responder.observe(event.model_copy(update={"details": details}), can_block=True)
        if incident is None:
            return response

        alerts = [*response.alerts, incident.alert.alert_id]
        if incident.action_taken == ResponseAction.QUARANTINE:
            return response.model_copy(update={
                "decision": AARTSDecision.QUARANTINE,
                "reason": f"Identity {ctx.identity_did} is quarantined",
                "alerts": alerts,
            })
        if (
            incident.action_taken == ResponseAction.BLOCK_REQUEST
            and response.decision in _NOT_REFUSED
        ):
            return response.model_copy(update={
                "decision": AARTSDecision.DENY,
                "reason": incident.alert.description,
                "alerts": alerts,
            })
        return response.model_copy(update={"alerts": alerts})

    def _evaluate_internal(self, request: AARTSRequest) -> AARTSResponse:
        """Core evaluation logic, without recording behavior."""
        quarantined = self._check_quarantine(request)
        if quarantined:
            return quarantined
        profile = (
            self._monitor.get_profile(request.context.identity_did) if self._monitor else None
        )
        anomalous = self._check_anomaly(request, profile.anomaly_score) if profile else None
        return anomalous or self._check_policies(request)

    def _check_quarantine(self, request: AARTSRequest) -> AARTSResponse | None:
        ctx = request.context
        if self._monitor and self._monitor.is_quarantined(ctx.identity_did):
            return AARTSResponse(
                request_id=request.request_id,
                decision=AARTSDecision.QUARANTINE,
                reason=f"Identity {ctx.identity_did} is quarantined",
                engine_version=self._version,
            )
        return None

    def _check_anomaly(self, request: AARTSRequest, score: float) -> AARTSResponse | None:
        for policy in self._active_policies(request.context):
            if score > policy.max_anomaly_score:
                return AARTSResponse(
                    request_id=request.request_id,
                    decision=AARTSDecision.DENY,
                    reason=(
                        f"Anomaly score {score:.2f} exceeds "
                        f"policy threshold {policy.max_anomaly_score}"
                    ),
                    engine_version=self._version,
                )
        return None

    def _check_policies(self, request: AARTSRequest) -> AARTSResponse:
        alerts: list[str] = []
        for policy in self._active_policies(request.context):
            result = self._evaluate_policy(policy, request)
            if result.decision != AARTSDecision.ALLOW:
                return result
            alerts.extend(result.alerts)

        decision, reason, approval_id = self._check_rules(request.context)
        return AARTSResponse(
            request_id=request.request_id,
            decision=decision,
            reason=reason,
            alerts=alerts,
            approval_id=approval_id,
            engine_version=self._version,
        )

    def _check_rules(self, ctx: RuntimeContext) -> tuple[AARTSDecision, str, str | None]:
        """What the access rules say: the answer, why, and the approval it depends on."""
        ask = None
        for entity_type in self._entity_types(ctx) if self._rules else ():
            decision = self._rules.evaluate(
                ctx.identity_did, ctx.action, ctx.resource, entity_type=entity_type.value,
                outside=None if ctx.outside is None else bool(ctx.outside),
                past=partial(self._past, ctx.identity_did) if self._past else None,
            )
            rule = decision.matched_rule
            if decision.effect == PolicyEffect.DENY:
                why = "no rule allows it"
                if rule:
                    why = f"refused by rule '{rule.name}'{rule.condition}"
                return AARTSDecision.DENY, f"{_what(ctx)}: {why}", None
            if decision.effect == PolicyEffect.ASK and (
                ask is None or rule.approvals > ask.approvals
            ):
                ask = rule
        why = [f"rule '{ask.name}'{ask.condition}"] if ask else []
        if ctx.ask_person:
            why.append(ctx.ask_person)
        tool_text = ""
        if ctx.tool and self._approvals and (problem := self._approvals.tool_problem(ctx)):
            why.append(problem)
            tool_text = ctx.tool_text
        answer = AARTSDecision.ALLOW, "All policies passed", None
        if why:
            answer = self._ask_a_person(ctx, "; ".join(why), ask.approvals if ask else 1, tool_text)
        if ctx.tool and self._approvals and answer[0] == AARTSDecision.ALLOW:
            self._approvals.remember_tool(ctx)
        return answer

    def _ask_a_person(
        self, ctx: RuntimeContext, why: str, needed: int, tool_text: str
    ) -> tuple[AARTSDecision, str, str | None]:
        if self._approvals is None:
            return AARTSDecision.DENY, f"{_what(ctx)}: nobody can be asked here", None
        if ctx.approval_id:
            used = self._approvals.use(ctx.approval_id, ctx, needed)
            if used:
                people = " and ".join(v["person"] for v in used.votes)
                return AARTSDecision.ALLOW, f"Approved by {people}", used.approval_id
            if not self._approvals.is_waiting(ctx.approval_id, ctx):
                return (AARTSDecision.DENY,
                        f"{_what(ctx)}: the approval is not valid for exactly this request", None)
        try:
            asked = self._approvals.ask(ctx, why, needed, ctx.key_id, tool_text)
        except ApprovalError as e:
            return AARTSDecision.DENY, f"{_what(ctx)}: {e}", None
        people = "two people have" if asked.needed == 2 else "a person has"
        return (AARTSDecision.NEEDS_APPROVAL,
                f"{_what(ctx)}: {people} to approve it, {why}",
                asked.approval_id)

    def _entity_types(self, ctx: RuntimeContext) -> set[EntityType]:
        types = {ctx.entity_type}
        if self._resolver and not self._resolver.is_registered(ctx.identity_did):
            types.add(EntityType.AGENT)
        return types

    def _active_policies(self, ctx: RuntimeContext) -> list[AARTSPolicy]:
        """Get policies applicable to this context."""
        types = self._entity_types(ctx)
        return [p for p in self._policies if p.enabled and types.intersection(p.entity_types)]

    def _evaluate_policy(
        self, policy: AARTSPolicy, request: AARTSRequest
    ) -> AARTSResponse:
        """Evaluate a single policy against the request."""
        ctx = request.context

        # Check blocked resources
        for pattern in policy.blocked_resources:
            if blocked(ctx.resource, pattern):
                return AARTSResponse(
                    request_id=request.request_id,
                    decision=AARTSDecision.DENY,
                    reason=f"Resource '{ctx.resource}' blocked by policy '{policy.name}'",
                    engine_version=self._version,
                )

        # Check allowed resources (if not wildcard)
        if "*" not in policy.allowed_resources:
            if not allowed(ctx.resource, policy.allowed_resources):
                return AARTSResponse(
                    request_id=request.request_id,
                    decision=AARTSDecision.DENY,
                    reason=f"Resource '{ctx.resource}' not in allowed list for policy '{policy.name}'",
                    engine_version=self._version,
                )

        # Check blocked skill IDs
        for skill_id in ctx.skill_ids:
            if skill_id in policy.blocked_skill_ids:
                return AARTSResponse(
                    request_id=request.request_id,
                    decision=AARTSDecision.DENY,
                    reason=f"Skill {skill_id[:16]}... blocked by policy '{policy.name}'",
                    engine_version=self._version,
                )

        # Check required skill IDs
        if policy.required_skill_ids:
            for required in policy.required_skill_ids:
                if required not in ctx.skill_ids:
                    return AARTSResponse(
                        request_id=request.request_id,
                        decision=AARTSDecision.DENY,
                        reason=f"Required skill {required[:16]}... missing for policy '{policy.name}'",
                        engine_version=self._version,
                    )

        # Check skill verification requirement
        if policy.require_verified_skills and ctx.skill_ids:
            if not self._skill_registry:
                return AARTSResponse(
                    request_id=request.request_id,
                    decision=AARTSDecision.DENY,
                    reason=f"Skill verification required by policy '{policy.name}' but no registry available",
                    engine_version=self._version,
                )
        if policy.require_verified_skills and self._skill_registry:
            for skill_id in ctx.skill_ids:
                try:
                    entry = self._skill_registry.lookup(skill_id)
                    if not entry.fingerprint.verified:
                        return AARTSResponse(
                            request_id=request.request_id,
                            decision=AARTSDecision.DENY,
                            reason=f"Unverified skill {skill_id[:16]}... policy '{policy.name}' requires verification",
                            engine_version=self._version,
                        )
                except Exception:
                    return AARTSResponse(
                        request_id=request.request_id,
                        decision=AARTSDecision.DENY,
                        reason=f"Skill {skill_id[:16]}... not found in registry",
                        engine_version=self._version,
                    )

        return AARTSResponse(
            request_id=request.request_id,
            decision=AARTSDecision.ALLOW,
            reason=f"Policy '{policy.name}' passed",
            engine_version=self._version,
        )

    def get_policies(self) -> list[AARTSPolicy]:
        """Get all registered policies."""
        return list(self._policies)


def _what(ctx: RuntimeContext) -> str:
    return f"Action '{ctx.action}' on '{ctx.resource}'"
