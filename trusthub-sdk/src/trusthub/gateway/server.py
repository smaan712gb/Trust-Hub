"""Gateway server — FastAPI app factory and lifecycle management."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI

from trusthub._version import __version__
from trusthub.agent.trust_agent import TrustAgent
from trusthub.audit.decisions import DecisionLog
from trusthub.audit.logger import AuditLogger
from trusthub.constants import AARTSDecision, PolicyEffect
from trusthub.gateway.config import GatewayConfig
from trusthub.gateway.middleware import (
    AuditMiddleware,
    IdentityVerifier,
    PolicyEnforcer,
    RateLimiter,
)
from trusthub.gateway.proxy import ProxyClient
from trusthub.gateway.routes import admin, handshake, health, proxy
from trusthub.gateway.routes.console import (
    adr as console_adr,
    aarts as console_aarts,
    audit as console_audit,
    beacon as console_beacon,
    billing as console_billing,
    identity as console_identity,
    ledger as console_ledger,
    organization as console_org,
    policy as console_policy,
    rwa as console_rwa,
    skillid as console_skillid,
)
from trusthub.gateway.session_manager import SessionManager
from trusthub.identity.resolver import DIDResolver
from trusthub.identity.registry import DIDRegistry
from trusthub.ledger.store import LedgerStore
from trusthub.policy.engine import PolicyEngine
from trusthub.policy.loader import load_policy_file
from trusthub.policy.models import PolicyRule, PolicySet
from trusthub.policy.store import PolicyStore
from trusthub.adr.detector import BehaviorMonitor
from trusthub.adr.responder import IncidentResponder
from trusthub.adr.slow import SlowMisuse
from trusthub.aarts.engine import SecurityEngine
from trusthub.aarts.adapter import AARTSAdapter
from trusthub.aarts.approvals import ApprovalStore
from trusthub.aarts.guards import GuardReports
from trusthub.aarts.models import AARTSResponse, RuntimeContext
from trusthub.skillid.registry import SkillRegistry
from trusthub.beacon.store import BeaconStore
from trusthub.billing.keys import APIKeyManager
from trusthub.billing.usage import UsageMeter
from trusthub.rwa.governor import TokenizationGovernor
from trusthub.saved import saved_dict


def create_gateway(
    config: GatewayConfig | None = None,
    resolver: DIDResolver | None = None,
    policy_set: PolicySet | None = None,
    identity: TrustAgent | None = None,
    record_name: str = "gateway",
) -> FastAPI:
    """Create a Trust Hub Gateway FastAPI application.

    Args:
        config: Gateway configuration. Uses defaults if None.
        resolver: Shared DID resolver. Creates new one if None.
        policy_set: Policy set to use. If None, loads rules saved in the console, else
            config.policy_path.
        identity: The gateway's own identity, which signs the decision record. Without it, one
            is loaded from config.identity_path, or made for this run only.
        record_name: Names the decision record in its signatures.

    Returns:
        A configured FastAPI application ready to run.
    """
    config = config or GatewayConfig()
    resolver = resolver or DIDResolver()

    # Load policy
    policy_store = PolicyStore(path=config.policy_db_path)
    if policy_set is None and policy_store.was_edited():
        # Rules saved in the console, as they were before this start
        policy_set = policy_store.to_policy_set()
    if policy_set is None and config.policy_path:
        policy_set = load_policy_file(config.policy_path)
    if policy_set is None:
        # Default: allow everything (dev mode)
        policy_set = PolicySet(
            default_effect=PolicyEffect.ALLOW,
            rules=[PolicyRule(name="default-allow", subject="*", effect=PolicyEffect.ALLOW)],
        )

    # Create gateway's own identity
    new = {"org": config.gateway_org, "entity_type": "organization",
           "security_level": config.security_level}
    if identity is not None:
        gateway_agent = identity
        resolver.register(identity.did_document)
    elif config.identity_path:
        gateway_agent = TrustAgent.open(
            config.identity_path, config.identity_passphrase, resolver=resolver,
            audit_path=config.audit_path, **new)
    else:
        gateway_agent = TrustAgent.create(
            resolver=resolver, audit_path=config.audit_path, **new)

    # Initialize subsystems
    audit_logger = AuditLogger(path=config.audit_path)
    policy_engine = PolicyEngine(policy_set, resolver=resolver)
    session_manager = SessionManager(ttl_seconds=config.session_ttl_seconds)
    proxy_client = ProxyClient(config.upstream_services)

    identity_verifier = IdentityVerifier(resolver)
    policy_enforcer = PolicyEnforcer(policy_engine, audit=audit_logger)
    rate_limiter = RateLimiter(config.rate_limit_rpm)
    audit_middleware = AuditMiddleware(audit_logger)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        # Shutdown
        session_manager.cleanup_expired()

    app = FastAPI(
        title="Trust Hub Gateway",
        version=__version__,
        description="Post-quantum trust gateway for AI agent interactions",
        lifespan=lifespan,
    )

    # Set state immediately so it's available even without lifespan (e.g., tests)
    app.state.config = config
    app.state.gateway_agent = gateway_agent
    app.state.resolver = resolver
    app.state.audit_logger = audit_logger
    app.state.policy_engine = policy_engine
    app.state.session_manager = session_manager
    app.state.proxy_client = proxy_client
    app.state.identity_verifier = identity_verifier
    app.state.policy_enforcer = policy_enforcer
    app.state.rate_limiter = rate_limiter
    app.state.audit_middleware = audit_middleware

    # Console subsystems
    app.state.did_registry = DIDRegistry(path=config.registry_path)
    app.state.ledger_store = LedgerStore(path=config.ledger_path)
    app.state.policy_store = policy_store

    # ADR, Skill IDs, AARTS, Beacon subsystems
    if config.adr_enabled:
        behavior_monitor = BehaviorMonitor(path=config.adr_path)
        incident_responder = IncidentResponder(
            monitor=behavior_monitor, slow=SlowMisuse(behavior_monitor))
        app.state.behavior_monitor = behavior_monitor
        app.state.incident_responder = incident_responder
    else:
        app.state.behavior_monitor = None
        app.state.incident_responder = None

    decisions = DecisionLog(
        config.decisions_path or ":memory:", name=record_name, sign=gateway_agent.sign_quietly,
        public_key=gateway_agent.public_key)
    app.state.decisions = decisions
    app.state.approvals = ApprovalStore(
        config.approvals_path or ":memory:", seen=decisions.allowed_before)

    app.state.guards = GuardReports(config.approvals_path or ":memory:")

    def record_decision(ctx: RuntimeContext, response: AARTSResponse) -> None:
        facts = {"agent": ctx.identity_did, "type": ctx.entity_type.value, "action": ctx.action,
                 "resource": ctx.resource, "decision": response.decision.value,
                 "reason": response.reason, "request": response.request_id, "key": ctx.key_id}
        if ctx.skill_ids:
            facts["skills"] = ctx.skill_ids
        if ctx.facts:
            facts["facts"] = ctx.facts
        if ctx.tool:
            facts["tool"] = ctx.tool
        if ctx.outside is not None:
            facts["outside"] = ctx.outside
        if response.approval_id:
            facts["approval"] = response.approval_id
        counted = policy_engine.limits(ctx.action, ctx.resource) if (
            response.decision == AARTSDecision.ALLOW) else ()
        decisions.add("check", limits=counted, **facts)

    skill_registry = SkillRegistry(path=config.skill_registry_path)
    app.state.skill_registry = skill_registry

    if config.aarts_enabled:
        security_engine = SecurityEngine(
            behavior_monitor=app.state.behavior_monitor,
            skill_registry=skill_registry,
            incident_responder=app.state.incident_responder,
            policy_path=config.policy_db_path,
            resolver=resolver,
            rules=policy_engine,
            approvals=app.state.approvals,
            record=record_decision,
            past=decisions.uses,
        )
        aarts_adapter = AARTSAdapter(engine=security_engine)
        app.state.security_engine = security_engine
        app.state.aarts_adapter = aarts_adapter
    else:
        app.state.security_engine = None
        app.state.aarts_adapter = None

    if config.beacon_enabled:
        beacon_store = BeaconStore(path=config.beacon_path)
        app.state.beacon_store = beacon_store
    else:
        app.state.beacon_store = None

    # Billing subsystems
    app.state.key_manager = APIKeyManager(path=config.billing_path)
    app.state.usage_meter = UsageMeter(path=config.usage_path)

    # RWA tokenization governance
    rwa_signer = getattr(gateway_agent, "signer", None)
    app.state.rwa_governor = TokenizationGovernor(
        signer=rwa_signer,
        ledger=app.state.ledger_store,
        path=config.console_path,
    )
    # org_id -> when its trial started, and org_id -> federation config
    app.state.rwa_trial = saved_dict(config.console_path, "rwa_trial", datetime)
    app.state.federation_configs = saved_dict(config.console_path, "federation", dict)

    # Register routes
    app.include_router(health.router)
    app.include_router(health.signing_router)
    app.include_router(handshake.router)
    app.include_router(proxy.router)
    app.include_router(admin.router)

    # Console routes
    app.include_router(console_identity.router)
    app.include_router(console_policy.router)
    app.include_router(console_audit.router)
    app.include_router(console_ledger.router)
    app.include_router(console_org.router)
    app.include_router(console_adr.router)
    app.include_router(console_skillid.router)
    app.include_router(console_aarts.router)
    app.include_router(console_beacon.router)
    app.include_router(console_billing.router)
    app.include_router(console_rwa.router)

    return app


def run_gateway(config: GatewayConfig | None = None) -> None:
    """Run the gateway server with uvicorn."""
    import uvicorn

    config = config or GatewayConfig()
    app = create_gateway(config)
    uvicorn.run(app, host=config.host, port=config.port)


def run_gateway_cli() -> None:
    """CLI entry point for trusthub-gateway command."""
    run_gateway()
