"""Delegation chain manager for the trust ledger."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone, timedelta

from trusthub.constants import (
    LedgerEntryType,
    RevocationType,
    MAX_DELEGATION_CHAIN_DEPTH,
)
from trusthub.ledger.models import DelegationRecord, RevocationRecord
from trusthub.ledger.store import LedgerStore
from trusthub.policy.matching import matches


class DelegationManager:
    """Manages capability delegation chains in the trust ledger."""

    def __init__(self, store: LedgerStore, max_depth: int = MAX_DELEGATION_CHAIN_DEPTH) -> None:
        self._store = store
        self._max_depth = max_depth

    def delegate(
        self,
        delegator_did: str,
        delegate_did: str,
        capabilities: list[str],
        constraints: dict | None = None,
        ttl_seconds: int | None = None,
        chain_depth: int = 0,
    ) -> DelegationRecord:
        """Create a capability delegation.

        Args:
            delegator_did: DID of the entity delegating capabilities.
            delegate_did: DID of the entity receiving capabilities.
            capabilities: List of capability strings (e.g., ["tool:search"]).
            constraints: Optional constraints on the delegation.
            ttl_seconds: Time-to-live in seconds.
            chain_depth: Current depth in the delegation chain.

        Returns:
            The DelegationRecord.
        """
        delegation_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=ttl_seconds) if ttl_seconds else None

        record = DelegationRecord(
            delegation_id=delegation_id,
            delegator_did=delegator_did,
            delegate_did=delegate_did,
            capabilities=capabilities,
            constraints=constraints or {},
            created_at=now,
            expires_at=expires_at,
            chain_depth=chain_depth,
        )

        self._store.append(
            entry_type=LedgerEntryType.DELEGATION,
            issuer_did=delegator_did,
            subject_did=delegate_did,
            payload=record.model_dump(mode="json"),
        )

        return record

    def verify_delegation(self, delegate_did: str, capability: str) -> bool:
        """Verify that a delegate has an active delegation for a capability.

        Args:
            delegate_did: DID of the delegate to check.
            capability: The capability to verify (e.g., "tool:search").

        Returns:
            True if the delegation is active and covers the capability.

        Raises:
            DelegationExpiredError: If the only matching delegation has expired.
        """
        delegations = self._get_active_delegations(delegate_did)
        for d in delegations:
            for cap in d.capabilities:
                if matches(capability, cap):
                    return True
        return False

    def revoke_delegation(
        self,
        revoker_did: str,
        delegation_id: str,
        reason: str = "revoked",
    ) -> RevocationRecord:
        """Revoke a delegation."""
        revocation_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)

        record = RevocationRecord(
            revocation_id=revocation_id,
            revoker_did=revoker_did,
            target_entry_id=delegation_id,
            reason=reason,
            revocation_type=RevocationType.DELEGATION,
            revoked_at=now,
        )

        self._store.append(
            entry_type=LedgerEntryType.REVOCATION,
            issuer_did=revoker_did,
            subject_did=delegation_id,
            payload=record.model_dump(mode="json"),
        )

        return record

    def get_delegation_chain(self, did: str) -> list[DelegationRecord]:
        """Get the full delegation chain for a DID (all delegations to this DID)."""
        entries = self._store.query(
            subject_did=did,
            entry_type=LedgerEntryType.DELEGATION,
        )
        records = []
        for entry in entries:
            payload = json.loads(entry.payload_json)
            records.append(DelegationRecord(**payload))
        return records

    def check_chain_depth(self, delegate_did: str) -> int:
        """Get the maximum delegation chain depth for a DID."""
        delegations = self.get_delegation_chain(delegate_did)
        if not delegations:
            return 0
        return max(d.chain_depth for d in delegations)

    def _get_active_delegations(self, delegate_did: str) -> list[DelegationRecord]:
        """Get active (non-expired, non-revoked) delegations for a DID."""
        delegations = self.get_delegation_chain(delegate_did)
        now = datetime.now(timezone.utc)

        # Get all revocation target IDs
        revocations = self._store.query(entry_type=LedgerEntryType.REVOCATION)
        revoked_ids = set()
        for entry in revocations:
            payload = json.loads(entry.payload_json)
            if payload.get("revocation_type") == RevocationType.DELEGATION.value:
                revoked_ids.add(payload.get("target_entry_id"))

        active = []
        for d in delegations:
            if d.delegation_id in revoked_ids:
                continue
            if d.expires_at and d.expires_at < now:
                continue
            if d.chain_depth > self._max_depth:
                continue
            active.append(d)

        return active
