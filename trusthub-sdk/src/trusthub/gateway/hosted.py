"""Hosted gateway — API key sign-in and one isolated gateway per organization.

``create_gateway`` builds a gateway for a single trusted operator: its console routes
have no sign-in, which is fine on a developer's own machine. This module wraps it for
the public, multi-customer service:

* every request needs an API key, except health checks and the public price list;
* the key decides the organization, never the request body, query or headers;
* each organization gets its own gateway with its own database files, so no console
  route can reach another organization's data;
* plan limits (requests, DIDs, skills, paid modules) are enforced per organization;
* an agent can have a key that only checks actions and reports events;
* request size, saved data and loaded organizations are bounded;
* changes to subscriptions need the service token shared with the console server.

If the service token is not configured, the service-only routes stay closed.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from trusthub._version import __version__
from trusthub.agent.trust_agent import TrustAgent
from trusthub.billing.keys import APIKeyManager
from trusthub.billing.models import TIER_LIMITS, BillingTier, KeyScope, TierLimits
from trusthub.billing.usage import UsageMeter
from trusthub.gateway.config import GatewayConfig
from trusthub.gateway.routes import health
from trusthub.gateway.routes.console import billing as console_billing
from trusthub.gateway.server import create_gateway
from trusthub.identity.registry import DIDRegistry
from trusthub.identity.resolver import DIDResolver

BILLING_PREFIX = "/console/billing"

# Reachable without a key. Everything else is refused.
PUBLIC_ROUTES = frozenset({
    ("GET", "/health"),
    ("GET", "/ready"),
    ("GET", f"{BILLING_PREFIX}/pricing"),
    ("GET", "/signing-key"),
})

# Console modules that a plan has to include: path pattern, limits field, name.
PAID_MODULES: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"^/console/adr(/|$)"), "adr_enabled", "ADR"),
    (re.compile(r"^/console/aarts(/|$)"), "aarts_enabled", "AARTS"),
    (re.compile(r"^/console/beacon(/|$)"), "beacon_enabled", "Beacon"),
    (re.compile(r"^/console/org/[^/]+/federation$"), "federation_enabled", "Federation"),
    (re.compile(r"^/console/audit/export$"), "audit_export_enabled", "Audit export"),
)


# All a CHECK key can do. Enough for an agent to ask first and to say what it did.
CHECK_ROUTES = frozenset({("POST", "/console/aarts/check"), ("POST", "/console/adr/events"),
                          ("POST", "/console/aarts/guards")})

# All a RECORD key can do: read the decision record
RECORD_ROUTES = frozenset({("GET", "/console/aarts/decisions"),
                           ("GET", "/console/aarts/decisions/receipt"),
                           ("GET", "/console/aarts/decisions/export")})

# Never refused for full storage: a customer must be able to stop an agent. They have own limits
SAFETY_ROUTES = re.compile(r"^/console/(adr|aarts|policy)/")

MAX_BODY = 32 * 1024
MAX_EVENTS_BODY = 256 * 1024
MAX_NESTING = 32
BILLING_REQUESTS_PER_MINUTE = 120
_MB = 1024 * 1024
MAX_STORED = {
    BillingTier.FREE: 50 * _MB, BillingTier.PRO: 2_000 * _MB, BillingTier.ENTERPRISE: 20_000 * _MB,
}


@dataclass(frozen=True)
class Principal:
    """Who is calling. ``is_service`` is the console server, not a customer."""

    org_id: str = ""
    key_id: str = ""
    tier: BillingTier = BillingTier.FREE
    is_service: bool = False
    scope: KeyScope = KeyScope.FULL
    identity_did: str | None = None


class OrganizationGateways:
    """Creates and keeps one gateway application per organization."""

    def __init__(
        self,
        data_dir: Path,
        key_manager: APIKeyManager,
        usage_meter: UsageMeter,
        max_loaded: int,
        identity: TrustAgent,
    ) -> None:
        self._data_dir = data_dir
        self._key_manager = key_manager
        self._usage_meter = usage_meter
        self._max_loaded = max_loaded
        self._identity = identity
        self._apps: dict[str, FastAPI] = {}  # least recently used first
        self._in_use: dict[str, int] = {}

    @contextmanager
    def use(self, org_id: str) -> Iterator[FastAPI | None]:
        """The org's gateway while one request runs, or None if every slot is busy."""
        app = self._apps.pop(org_id, None)
        if app is None:
            if len(self._apps) >= self._max_loaded and not self._unload_one():
                yield None
                return
            app = self._load(org_id)
        self._apps[org_id] = app
        self._in_use[org_id] = self._in_use.get(org_id, 0) + 1
        try:
            yield app
        finally:
            self._in_use[org_id] -= 1

    def _unload_one(self) -> bool:
        """Close the one that was idle longest, those without a subscription first. Files stay."""
        idle = [org for org in self._apps if not self._in_use.get(org)]
        if not idle:
            return False
        org_id = next(
            (org for org in idle if not self._key_manager.has_subscription(org)), idle[0]
        )
        state = self._apps.pop(org_id).state
        self._in_use.pop(org_id, None)
        state.incident_responder.slow.save()
        for store in (state.decisions, state.approvals, state.guards, state.behavior_monitor, state.skill_registry, state.beacon_store,
                      state.incident_responder):
            connection = getattr(store, "_conn", None)
            if connection is not None:
                connection.close()
        return True

    def _load(self, org_id: str) -> FastAPI:
        # Hashed, so no org id can ever point outside the data directory.
        name = hashlib.sha256(org_id.encode()).hexdigest()[:32]
        folder = self._data_dir / "orgs" / name
        folder.mkdir(parents=True, exist_ok=True)
        config = GatewayConfig(
            audit_path=folder / "audit.db",
            registry_path=folder / "registry.db",
            ledger_path=folder / "ledger.db",
            policy_db_path=folder / "policy.db",
            adr_path=folder / "adr.db",
            skill_registry_path=folder / "skillid.db",
            beacon_path=folder / "beacon.db",
            console_path=folder / "console.db",
            decisions_path=folder / "decisions.db",
            approvals_path=folder / "approvals.db",
        )
        # DIDs live in the registry file; the resolver is in memory, so refill it.
        resolver = DIDResolver()
        registry = DIDRegistry(path=config.registry_path)
        for did in registry.list_dids(include_deactivated=True):
            resolver.register(registry.get(did))

        app = create_gateway(config, resolver=resolver, identity=self._identity, record_name=name)
        app.state.key_manager = self._key_manager
        app.state.usage_meter = self._usage_meter
        app.state.folder = folder
        return app


class HostedGateway:
    """ASGI entry point: signs the caller in, then routes to their own gateway."""

    def __init__(
        self,
        billing_app: FastAPI,
        organizations: OrganizationGateways,
        key_manager: APIKeyManager,
        usage_meter: UsageMeter,
        service_token: str,
    ) -> None:
        self._billing_app = billing_app
        self._organizations = organizations
        self._key_manager = key_manager
        self._usage_meter = usage_meter
        self._service_token = service_token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "lifespan":
            await self._billing_app(scope, receive, send)
            return
        if scope["type"] != "http":
            # No websocket routes exist; refuse rather than skip the checks below.
            await send({"type": "websocket.close", "code": 1008})
            return

        method, path = scope["method"], scope["path"]
        if any(ord(c) < 32 or ord(c) == 127 for c in path):
            # The router ignores a final newline, so limits matched on the path would miss it
            await _refuse(400, "Control characters are not allowed in an address.")(
                scope, receive, send
            )
            return
        if (method, path) in PUBLIC_ROUTES:
            await self._billing_app(scope, receive, send)
            return

        principal = self._authenticate(Headers(scope=scope))
        if principal is None:
            response = JSONResponse(
                {"detail": "Sign in with a valid API key."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return

        scope.setdefault("state", {})["principal"] = principal

        if principal.scope == KeyScope.CHECK and (method, path) not in CHECK_ROUTES:
            await _refuse(403, "This key can only check actions and report events.")(
                scope, receive, send
            )
            return
        if principal.scope == KeyScope.RECORD and (method, path) not in RECORD_ROUTES:
            await _refuse(403, "This key can only read the decision record.")(scope, receive, send)
            return
        try:
            limited = await _read_body(
                receive, MAX_EVENTS_BODY if path == "/console/adr/events" else MAX_BODY
            )
        except ValueError as e:
            await _refuse(400, str(e))(scope, receive, send)
            return
        if limited is None:
            await _refuse(413, "This request is too large.")(scope, receive, send)
            return
        receive = limited

        if path == BILLING_PREFIX or path.startswith(f"{BILLING_PREFIX}/"):
            # Billing stays reachable over the daily limit so a customer can upgrade.
            if not principal.is_service and not self._usage_meter.check_rate_limit(
                f"billing:{principal.org_id}", principal.tier, BILLING_REQUESTS_PER_MINUTE
            ):
                await _refuse(429, "Too many requests. Try again in a minute.")(
                    scope, receive, send
                )
                return
            await self._billing_app(scope, receive, send)
            return
        if principal.is_service:
            await _refuse(403, "The service token is only for billing.")(scope, receive, send)
            return

        with self._organizations.use(principal.org_id) as app:
            if app is None:
                await _refuse(503, "The service is at capacity. Try again later.")(
                    scope, receive, send
                )
                return
            await self._serve(scope, receive, send, app, principal)

    async def _serve(
        self, scope: Scope, receive: Receive, send: Send, app: FastAPI, principal: Principal
    ) -> None:
        method, path = scope["method"], scope["path"]
        limits = TIER_LIMITS[principal.tier]
        refusal = self._check_plan(principal, limits, app, method, path)
        if refusal is not None:
            await refusal(scope, receive, send)
            return

        # Some routes read the org from this header; the key is what decides it.
        MutableHeaders(scope=scope)["x-org-id"] = principal.org_id
        self._usage_meter.record_request(principal.key_id, principal.org_id)

        async def send_and_meter(message: Message) -> None:
            if message["type"] == "http.response.start" and message["status"] < 300:
                if (method, path) == ("POST", "/console/identity/dids"):
                    self._usage_meter.record_did_creation(principal.key_id, principal.org_id)
                elif (method, path) == ("POST", "/console/skillid/skills"):
                    self._usage_meter.record_skill_registration(principal.key_id, principal.org_id)
            await send(message)

        await app(scope, receive, send_and_meter)

    def _authenticate(self, headers: Headers) -> Principal | None:
        scheme, _, bearer = headers.get("authorization", "").partition(" ")
        token = bearer.strip() if scheme.lower() == "bearer" else headers.get("x-api-key", "")
        if not token:
            return None
        if self._service_token and hmac.compare_digest(
            token.encode(), self._service_token.encode()
        ):
            return Principal(is_service=True)
        key = self._key_manager.validate_key(token)
        if key is None:
            return None
        return Principal(org_id=key.org_id, key_id=key.key_id, tier=key.tier,
                         scope=key.scope, identity_did=key.identity_did)

    def _check_plan(
        self, principal: Principal, limits: TierLimits, app: FastAPI, method: str, path: str
    ) -> ASGIApp | None:
        if not self._usage_meter.check_rate_limit(f"org:{principal.org_id}", principal.tier):
            return _refuse(
                429, f"Limit reached: {limits.requests_per_minute} requests per minute."
            )
        if not self._usage_meter.check_org_daily_limit(principal.org_id, principal.tier):
            return _refuse(429, f"Limit reached: {limits.requests_per_day} requests per day.")
        for pattern, field, name in PAID_MODULES:
            if pattern.match(path) and not getattr(limits, field):
                return _refuse(402, f"{name} is part of the Pro plan.")
        route = (method, path)
        if method in ("POST", "PUT") and not SAFETY_ROUTES.match(path):
            stored = sum(f.stat().st_size for f in app.state.folder.iterdir() if f.is_file())
            if stored >= MAX_STORED[principal.tier]:
                return _refuse(402, "Your plan's storage is full. Contact us to keep adding.")
        registry, skills = app.state.did_registry, app.state.skill_registry
        # The second limit stops a create-and-deactivate loop
        if route == ("POST", "/console/identity/dids") and (
            registry.count() >= limits.max_dids
            or registry.count(include_deactivated=True) >= limits.max_dids * 4
        ):
            return _refuse(402, f"Your plan includes {limits.max_dids} DIDs.")
        if route == ("POST", "/console/skillid/skills") and (
            len(skills.list_all()) >= limits.max_skills
            or len(skills.list_all(include_revoked=True)) >= limits.max_skills * 4
        ):
            return _refuse(402, f"Your plan includes {limits.max_skills} skills.")
        return None


async def _read_body(receive: Receive, limit: int) -> Receive | None:
    """Read the whole request, then hand it on. None if it is over ``limit`` bytes."""
    parts, size, more = [], 0, True
    while more:
        message = await receive()
        if message["type"] != "http.request":
            return _once(message, receive)
        parts.append(message.get("body", b""))
        size += len(parts[-1])
        if size > limit:
            return None
        more = message.get("more_body", False)
    body = b"".join(parts)
    _check_json(body)
    return _once({"type": "http.request", "body": body, "more_body": False}, receive)


def _check_json(body: bytes) -> None:
    """Raise ValueError for JSON that could be read but not saved or sent back."""
    try:
        data = json.loads(body)
        json.dumps(data, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        raise ValueError("The request has half of a character pair in it.") from None
    except RecursionError:
        raise ValueError("The request is nested too deeply.") from None
    except ValueError:
        return  # not JSON: the route explains what it wants
    level = [data]
    for _ in range(MAX_NESTING):
        level = [
            inner for outer in level if isinstance(outer, (dict, list))
            for inner in (outer.values() if isinstance(outer, dict) else outer)
        ]
        if not level:
            return
    raise ValueError("The request is nested too deeply.")


def _once(message: Message, receive: Receive) -> Receive:
    waiting = [message]

    async def replay() -> Message:
        return waiting.pop() if waiting else await receive()

    return replay


def _refuse(status: int, detail: str) -> ASGIApp:
    return JSONResponse({"detail": detail}, status_code=status)


def _kept_passphrase(root: Path) -> str:
    path = root / "service-identity.key"
    try:
        handle = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return path.read_text(encoding="ascii")
    with os.fdopen(handle, "w", encoding="ascii") as file:
        file.write(secrets.token_hex(32))
    return path.read_text(encoding="ascii")


def create_hosted_gateway(
    service_token: str = "",
    data_dir: Path | None = None,
    max_loaded_orgs: int = 500,
    key_passphrase: str = "",
) -> HostedGateway:
    """Create the multi-customer gateway.

    Args:
        service_token: Secret shared with the console server. Empty keeps the
            service-only routes (sign-up, subscription changes, stats) closed.
        data_dir: Folder on storage that survives restarts. Without it, data goes to a
            temporary folder and the session endpoint reports
            ``persistent_storage: false`` so the console does not sell plans.
        max_loaded_orgs: How many organizations one server keeps in memory.
        key_passphrase: Encrypts the key that signs decision records. Without it, a random one
            is kept in a file next to the key, which protects nothing from whoever can read
            that folder. It has to stay the same: with another one the gateway does not start.
    """
    persistent = data_dir is not None
    root = data_dir if data_dir is not None else Path(tempfile.mkdtemp(prefix="trusthub-"))
    root.mkdir(parents=True, exist_ok=True)

    key_manager = APIKeyManager(path=root / "billing.db")
    usage_meter = UsageMeter(path=root / "usage.db")

    billing_app = FastAPI(
        title="Trust Hub Gateway", version=__version__, docs_url=None, redoc_url=None,
        openapi_url=None,
    )
    billing_app.state.key_manager = key_manager
    billing_app.state.usage_meter = usage_meter
    billing_app.state.persistent_storage = persistent
    billing_app.include_router(health.router)
    billing_app.include_router(health.signing_router)
    billing_app.include_router(console_billing.router)

    identity = TrustAgent.open(
        root / "service-identity.db", key_passphrase or _kept_passphrase(root),
        org="trusthub-gateway", entity_type="organization", audit_path=root / "service-audit.db")
    billing_app.state.gateway_agent = identity
    organizations = OrganizationGateways(
        root, key_manager, usage_meter, max_loaded_orgs, identity)
    return HostedGateway(billing_app, organizations, key_manager, usage_meter, service_token)
