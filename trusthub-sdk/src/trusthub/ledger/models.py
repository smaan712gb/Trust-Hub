"""Ledger data models for trust records."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from trusthub.constants import (
    CredentialStatus,
    LedgerEntryType,
    RevocationType,
    TrustProofType,
)


class LedgerEntry(BaseModel):
    """Base ledger entry — every record in the trust ledger."""

    model_config = ConfigDict(frozen=True)

    entry_id: str
    entry_type: LedgerEntryType
    timestamp: datetime
    issuer_did: str
    subject_did: str
    payload_json: str
    payload_hash: str
    previous_hash: str
    entry_hash: str
    signature: str
    sequence: int


class TrustProof(BaseModel):
    """A trust proof records that a verifier confirmed something about a subject."""

    model_config = ConfigDict(frozen=True)

    verifier_did: str
    subject_did: str
    proof_type: TrustProofType
    evidence_hash: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class VerifiableCredential(BaseModel):
    """A credential issued by one agent to another."""

    model_config = ConfigDict(frozen=True)

    credential_id: str
    issuer_did: str
    subject_did: str
    credential_type: str
    claims: dict[str, Any] = Field(default_factory=dict)
    issuance_date: datetime
    expiration_date: datetime | None = None
    status: CredentialStatus = CredentialStatus.ACTIVE


class DelegationRecord(BaseModel):
    """Records capability delegation from one agent to another."""

    model_config = ConfigDict(frozen=True)

    delegation_id: str
    delegator_did: str
    delegate_did: str
    capabilities: list[str]
    constraints: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    expires_at: datetime | None = None
    chain_depth: int = 0


class RevocationRecord(BaseModel):
    """Records the revocation of a credential, delegation, or trust proof."""

    model_config = ConfigDict(frozen=True)

    revocation_id: str
    revoker_did: str
    target_entry_id: str
    reason: str
    revocation_type: RevocationType
    revoked_at: datetime


class TrustScoreEntry(BaseModel):
    """A computed trust score for a subject."""

    model_config = ConfigDict(frozen=True)

    score_id: str
    subject_did: str
    score: float = Field(ge=0.0, le=1.0)
    components: dict[str, float] = Field(default_factory=dict)
    computed_from: list[str] = Field(default_factory=list)
    computed_at: datetime


class MerkleProof(BaseModel):
    """A Merkle inclusion proof for a ledger entry."""

    model_config = ConfigDict(frozen=True)

    leaf_hash: str
    proof_hashes: list[str]
    directions: list[str]  # "left" or "right"
    root_hash: str
    leaf_index: int
    tree_size: int
