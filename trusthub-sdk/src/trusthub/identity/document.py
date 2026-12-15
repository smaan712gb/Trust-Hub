"""Trust Hub DID Document model.

W3C DID Core compliant document with Trust Hub extensions for agent metadata,
post-quantum verification methods, and self-signed proofs.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field

from trusthub.constants import (
    DID_CONTEXT_TRUSTHUB,
    DID_CONTEXT_W3C,
    VM_TYPE_ECC_P384_SIGNATURE,
    VM_TYPE_ECC_SIGNATURE,
    VM_TYPE_PQC_KEY_AGREEMENT,
    VM_TYPE_PQC_SIGNATURE,
    ECCCurve,
    EntityType,
)


class VerificationMethod(BaseModel):
    """A verification method within a DID document."""

    model_config = ConfigDict(populate_by_name=True)

    id: str
    type: str
    controller: str
    public_key_multibase: str = Field(alias="publicKeyMultibase")


class ServiceEndpoint(BaseModel):
    """A service endpoint within a DID document."""

    id: str
    type: str
    service_endpoint: str = Field(alias="serviceEndpoint")


class TrustHubMetadata(BaseModel):
    """Trust Hub-specific extensions for the DID document."""

    model_config = ConfigDict(populate_by_name=True)

    entity_type: EntityType = Field(alias="entityType")
    security_level: int = Field(alias="securityLevel")
    hybrid_mode: bool = Field(default=True, alias="hybridMode")
    parent_did: str | None = Field(default=None, alias="parentDid")
    capabilities: list[str] = Field(default_factory=list)
    framework: str | None = None
    created_by: str | None = Field(default=None, alias="createdBy")


class DocumentProof(BaseModel):
    """Self-signed proof attached to the DID document."""

    type: str = VM_TYPE_PQC_SIGNATURE
    created: datetime
    verification_method: str
    proof_purpose: str = "assertionMethod"
    proof_value: str


class TrustHubDIDDocument(BaseModel):
    """W3C DID Core compliant document with Trust Hub extensions."""

    model_config = ConfigDict(populate_by_name=True)

    context: list[str] = Field(
        alias="@context",
        default_factory=lambda: [DID_CONTEXT_W3C, DID_CONTEXT_TRUSTHUB],
    )
    id: str
    controller: str | list[str]
    also_known_as: list[str] | None = Field(default=None, alias="alsoKnownAs")

    verification_method: list[VerificationMethod] = Field(alias="verificationMethod")
    authentication: list[str]
    assertion_method: list[str] = Field(alias="assertionMethod")
    key_agreement: list[str] = Field(alias="keyAgreement")
    capability_delegation: list[str] | None = Field(
        default=None, alias="capabilityDelegation"
    )

    service: list[ServiceEndpoint] | None = None
    trust_hub: TrustHubMetadata = Field(alias="trustHub")

    created: datetime
    updated: datetime
    deactivated: bool = False
    proof: DocumentProof | None = None

    def canonical_bytes(self) -> bytes:
        """Serialize the document without the proof field for signing."""
        data = self.model_dump(by_alias=True, exclude={"proof"}, mode="json")
        return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def content_hash(self) -> str:
        """SHA3-256 hash of the canonical document (without proof)."""
        return hashlib.sha3_256(self.canonical_bytes()).hexdigest()


def build_did_document(
    did_string: str,
    controller: str,
    pqc_public_key_multibase: str,
    kem_public_key_multibase: str,
    entity_type: EntityType,
    security_level: int,
    ecc_public_key_multibase: str | None = None,
    ecc_curve: ECCCurve = ECCCurve.P384,
    hybrid_mode: bool = True,
    parent_did: str | None = None,
    capabilities: list[str] | None = None,
    framework: str | None = None,
    created_by: str | None = None,
    also_known_as: list[str] | None = None,
    service_endpoint: str | None = None,
) -> TrustHubDIDDocument:
    """Build a complete Trust Hub DID document.

    Args:
        did_string: The DID string (e.g., did:trusthub:acme:abc123).
        controller: The controlling DID.
        pqc_public_key_multibase: Multibase-encoded ML-DSA public key.
        kem_public_key_multibase: Multibase-encoded ML-KEM public key.
        entity_type: Type of entity (human, agent, organization, orchestrator).
        security_level: NIST security level (2, 3, or 5).
        ecc_public_key_multibase: Multibase-encoded ECC public key (for hybrid mode).
        ecc_curve: The ECC curve used.
        hybrid_mode: Whether hybrid mode is enabled.
        parent_did: Parent organization DID.
        capabilities: List of capabilities (e.g., ["tool:payment_api"]).
        framework: Agent framework name.
        created_by: DID of the human who authorized this agent.
        also_known_as: Alternative names.
        service_endpoint: Secure MCP service endpoint URL.

    Returns:
        A complete TrustHubDIDDocument.
    """
    now = datetime.now(timezone.utc)

    # Build verification methods
    pqc_key_id = f"{did_string}#key-pqc-1"
    kem_key_id = f"{did_string}#key-kem-1"

    verification_methods = [
        VerificationMethod(
            id=pqc_key_id,
            type=VM_TYPE_PQC_SIGNATURE,
            controller=did_string,
            publicKeyMultibase=pqc_public_key_multibase,
        ),
        VerificationMethod(
            id=kem_key_id,
            type=VM_TYPE_PQC_KEY_AGREEMENT,
            controller=did_string,
            publicKeyMultibase=kem_public_key_multibase,
        ),
    ]

    authentication = [pqc_key_id]
    assertion_method = [pqc_key_id]
    key_agreement = [kem_key_id]

    # Add ECC key if hybrid mode
    if hybrid_mode and ecc_public_key_multibase:
        ecc_vm_type = (
            VM_TYPE_ECC_P384_SIGNATURE
            if ecc_curve == ECCCurve.P384
            else VM_TYPE_ECC_SIGNATURE
        )
        ecc_key_id = f"{did_string}#key-ecc-1"
        verification_methods.append(
            VerificationMethod(
                id=ecc_key_id,
                type=ecc_vm_type,
                controller=did_string,
                publicKeyMultibase=ecc_public_key_multibase,
            )
        )
        authentication.append(ecc_key_id)

    # Build services
    services = None
    if service_endpoint:
        services = [
            ServiceEndpoint(
                id=f"{did_string}#secure-mcp",
                type="SecureMCP",
                serviceEndpoint=service_endpoint,
            )
        ]

    return TrustHubDIDDocument(
        **{
            "@context": [DID_CONTEXT_W3C, DID_CONTEXT_TRUSTHUB],
            "id": did_string,
            "controller": controller,
            "alsoKnownAs": also_known_as,
            "verificationMethod": verification_methods,
            "authentication": authentication,
            "assertionMethod": assertion_method,
            "keyAgreement": key_agreement,
            "service": services,
            "trustHub": TrustHubMetadata(
                entity_type=entity_type,
                security_level=security_level,
                hybrid_mode=hybrid_mode,
                parent_did=parent_did,
                capabilities=capabilities or [],
                framework=framework,
                created_by=created_by,
            ),
            "created": now,
            "updated": now,
        }
    )
