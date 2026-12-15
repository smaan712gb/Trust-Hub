"""Gateway middleware — identity verification, policy enforcement, rate limiting, audit."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict

import base58

from trusthub.audit.logger import AuditLogger
from trusthub.constants import PolicyEffect, SECURITY_LEVEL_TO_MLDSA
from trusthub.crypto.signing import PQCSigner
from trusthub.exceptions import (
    DIDNotFoundError,
    PolicyDeniedError,
    RateLimitExceededError,
    VerificationError,
)
from trusthub.identity.resolver import DIDResolver
from trusthub.policy.engine import PolicyEngine


class IdentityVerifier:
    """Verifies agent identity by checking DID signature on request payloads."""

    def __init__(self, resolver: DIDResolver) -> None:
        self._resolver = resolver

    def verify(
        self,
        agent_did: str,
        signature_hex: str,
        algorithm: str,
        payload: bytes,
    ) -> bool:
        """Verify the agent's signature on the payload.

        Args:
            agent_did: The agent's DID.
            signature_hex: Hex-encoded signature.
            algorithm: Signing algorithm (e.g., "ML-DSA-65").
            payload: The signed payload bytes.

        Returns:
            True if signature is valid.

        Raises:
            DIDNotFoundError: If the agent DID is not registered.
            VerificationError: If the signature is invalid.
        """
        try:
            doc = self._resolver.resolve(agent_did)
        except Exception:
            raise DIDNotFoundError(f"Cannot resolve DID: {agent_did}")

        if doc.deactivated:
            raise VerificationError(f"{agent_did} is deactivated")

        # Get PQC public key from DID document
        pk_multibase = doc.verification_method[0].public_key_multibase
        pk = base58.b58decode(pk_multibase[1:])  # Strip 'z' prefix

        # Determine security level from algorithm
        level_map = {"ML-DSA-44": 2, "ML-DSA-65": 3, "ML-DSA-87": 5}
        level = level_map.get(algorithm, 3)
        mldsa_level = SECURITY_LEVEL_TO_MLDSA[level]
        signer = PQCSigner(mldsa_level)

        signature = bytes.fromhex(signature_hex)
        if not signer.verify(payload, signature, pk):
            raise VerificationError(f"Invalid signature from {agent_did}")

        return True


class PolicyEnforcer:
    """Enforces policy rules on gateway requests."""

    def __init__(self, engine: PolicyEngine, audit: AuditLogger | None = None) -> None:
        self._engine = engine
        self._audit = audit

    def enforce(
        self,
        agent_did: str,
        action: str,
        resource: str,
    ) -> PolicyEffect:
        """Evaluate and enforce policy.

        Returns:
            The policy effect (ALLOW, DENY, or AUDIT_ONLY).

        Raises:
            PolicyDeniedError: If the request is denied.
        """
        decision = self._engine.evaluate(agent_did, action, resource)

        if self._audit and decision.effect == PolicyEffect.AUDIT_ONLY:
            self._audit.log(
                agent_did=agent_did,
                action=f"policy:audit_only:{action}",
                result="success",
                metadata={"resource": resource, "rule": decision.matched_rule.name if decision.matched_rule else None},
            )

        if decision.effect in (PolicyEffect.DENY, PolicyEffect.ASK):  # nobody to ask here
            if self._audit:
                self._audit.log(
                    agent_did=agent_did,
                    action=f"policy:denied:{action}",
                    result="failure",
                    metadata={"resource": resource, "reason": decision.reason},
                )
            raise PolicyDeniedError(
                f"Access denied for {agent_did}: {action} on {resource}. {decision.reason}"
            )

        return decision.effect


class RateLimiter:
    """Per-DID sliding window rate limiter."""

    def __init__(self, requests_per_minute: int = 60) -> None:
        self._rpm = requests_per_minute
        self._windows: dict[str, list[float]] = defaultdict(list)

    def check(self, agent_did: str) -> bool:
        """Check if the agent is within rate limits.

        Returns:
            True if within limits.

        Raises:
            RateLimitExceededError: If rate limit exceeded.
        """
        now = time.monotonic()
        window_start = now - 60.0

        # Clean old entries
        if len(self._windows) > 10_000:  # names come from the caller, so do not keep them all
            for did in [d for d, times in self._windows.items() if times[-1] <= window_start]:
                del self._windows[did]
        requests = self._windows[agent_did]
        self._windows[agent_did] = [t for t in requests if t > window_start]

        if len(self._windows[agent_did]) >= self._rpm:
            raise RateLimitExceededError(
                f"Rate limit exceeded for {agent_did}: "
                f"{self._rpm} requests per minute"
            )

        self._windows[agent_did].append(now)
        return True

    def reset(self, agent_did: str | None = None) -> None:
        """Reset rate limit counters."""
        if agent_did:
            self._windows.pop(agent_did, None)
        else:
            self._windows.clear()


class AuditMiddleware:
    """Logs every gateway request and response to the audit chain."""

    def __init__(self, audit: AuditLogger) -> None:
        self._audit = audit

    def log_request(
        self,
        agent_did: str,
        action: str,
        resource: str,
        request_id: str | None = None,
    ) -> str:
        """Log an incoming request. Returns the request_id."""
        request_id = request_id or str(uuid.uuid4())
        self._audit.log(
            agent_did=agent_did,
            action=f"gateway:request:{action}",
            result="started",
            metadata={"resource": resource, "request_id": request_id},
        )
        return request_id

    def log_response(
        self,
        agent_did: str,
        action: str,
        result: str,
        request_id: str,
        status_code: int = 200,
        duration_ms: float | None = None,
    ) -> None:
        """Log the response for a request."""
        self._audit.log(
            agent_did=agent_did,
            action=f"gateway:response:{action}",
            result=result,
            metadata={
                "request_id": request_id,
                "status_code": status_code,
                "duration_ms": duration_ms,
            },
        )
