"""TrustAgent — the primary public API for Trust Hub.

TrustAgent wraps any AI agent with post-quantum identity, message signing,
and audit logging. It is framework-agnostic; integrations for specific
frameworks (LangChain, Claude SDK) are in trusthub.integrations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import base58

from trusthub.audit.logger import AuditLogger
from trusthub.constants import (
    DEFAULT_SECURITY_LEVEL,
    SECURITY_LEVEL_TO_MLKEM,
    SECURITY_LEVEL_TO_MLDSA,
    EntityType,
    MLKEMLevel,
)
from trusthub.crypto.hybrid import HybridSigner
from trusthub.crypto.kem import PQCKeyExchange
from trusthub.crypto.keys import KeyPair, SignedMessage
from trusthub.crypto.signing import PQCSigner
from trusthub.exceptions import InvalidDIDError
from trusthub.identity.did import TrustHubDID
from trusthub.identity.document import TrustHubDIDDocument, build_did_document
from trusthub.identity.resolver import DIDResolver
from trusthub.keystore.store import KeyStore

if TYPE_CHECKING:
    from trusthub.credentials.issuer import CredentialIssuer
    from trusthub.credentials.models import VerifiablePresentation, W3CVerifiableCredential
    from trusthub.ledger.store import LedgerStore


class TrustAgent:
    """Framework-agnostic agent wrapper with PQC identity, signing, and audit.

    Usage:
        agent = TrustAgent.create(org="acme", entity_type="agent")
        signed = agent.sign_message(b"hello")
        verified = other_agent.verify_message(signed, agent.did)
    """

    def __init__(
        self,
        did: str | TrustHubDID,
        signing_keypair: KeyPair,
        kem_keypair: KeyPair,
        did_document: TrustHubDIDDocument,
        security_level: int = DEFAULT_SECURITY_LEVEL,
        hybrid_mode: bool = True,
        audit_logger: AuditLogger | None = None,
        resolver: DIDResolver | None = None,
    ) -> None:
        self._did = TrustHubDID(str(did)) if isinstance(did, str) else did
        self._signing_keypair = signing_keypair
        self._kem_keypair = kem_keypair
        self._did_document = did_document
        self._security_level = security_level
        self._hybrid_mode = hybrid_mode
        self._audit = audit_logger or AuditLogger()
        self._resolver = resolver or DIDResolver()

        # Set up signer
        mldsa_level = SECURITY_LEVEL_TO_MLDSA[security_level]
        self._signer = PQCSigner(mldsa_level)

        # Register self in resolver
        self._resolver.register(did_document)

    @classmethod
    def create(
        cls,
        org: str,
        entity_type: str | EntityType = EntityType.AGENT,
        security_level: int = DEFAULT_SECURITY_LEVEL,
        capabilities: list[str] | None = None,
        hybrid_mode: bool = True,
        framework: str | None = None,
        created_by: str | None = None,
        audit_path: Path | None = None,
        resolver: DIDResolver | None = None,
    ) -> TrustAgent:
        """Create a new TrustAgent with fresh PQC identity.

        This is the primary entry point for developers. Generates a new DID,
        keypairs, DID document, and returns a ready-to-use TrustAgent.

        Args:
            org: Organization identifier.
            entity_type: Type of entity (human, agent, organization, orchestrator).
            security_level: NIST security level (2, 3, or 5).
            capabilities: Agent capabilities (e.g., ["tool:payment_api"]).
            hybrid_mode: Enable ECC + PQC hybrid mode.
            framework: Agent framework name (e.g., "langchain").
            created_by: DID of the human who authorized this agent.
            audit_path: Custom path for audit log database.
            resolver: Shared DID resolver instance.

        Returns:
            A new TrustAgent ready for use.
        """
        if isinstance(entity_type, str):
            entity_type = EntityType(entity_type)

        mldsa_level = SECURITY_LEVEL_TO_MLDSA[security_level]
        mlkem_level = SECURITY_LEVEL_TO_MLKEM.get(security_level, MLKEMLevel.LEVEL_3)

        # Generate signing keypair
        signer = PQCSigner(mldsa_level)
        signing_keypair = signer.generate_keypair()

        # Generate KEM keypair
        kem = PQCKeyExchange(mlkem_level)
        kem_keypair = kem.generate_keypair()

        # Create DID from PQC public key
        did = TrustHubDID.create(org, signing_keypair.public_key)

        # Build DID document
        ecc_multibase = None
        if hybrid_mode:
            hybrid_signer = HybridSigner(mldsa_level)
            hybrid_kp = hybrid_signer.generate_keypair()
            ecc_multibase = hybrid_kp.ecc_keypair.public_key_multibase()

        did_document = build_did_document(
            did_string=str(did),
            controller=str(did),
            pqc_public_key_multibase=signing_keypair.public_key_multibase(),
            kem_public_key_multibase=kem_keypair.public_key_multibase(),
            ecc_public_key_multibase=ecc_multibase,
            entity_type=entity_type,
            security_level=security_level,
            hybrid_mode=hybrid_mode,
            capabilities=capabilities,
            framework=framework,
            created_by=created_by,
        )

        # Create audit logger
        audit = AuditLogger(path=audit_path) if audit_path else AuditLogger()

        agent = cls(
            did=did,
            signing_keypair=signing_keypair,
            kem_keypair=kem_keypair,
            did_document=did_document,
            security_level=security_level,
            hybrid_mode=hybrid_mode,
            audit_logger=audit,
            resolver=resolver,
        )

        # Log creation
        audit.log(
            agent_did=str(did),
            action="identity:create",
            result="success",
            metadata={"entity_type": entity_type.value, "security_level": security_level},
        )

        return agent

    @classmethod
    def open(
        cls,
        path: Path | str,
        passphrase: str,
        org: str,
        label: str = "agent",
        audit_path: Path | None = None,
        resolver: DIDResolver | None = None,
        **new,
    ) -> TrustAgent:
        """The same identity every time your program starts.

        The first call creates it and saves it in ``path``, encrypted with the passphrase.
        Later calls load it. Keep the passphrase in your secret manager, not next to the file.

        Args:
            path: The key file. One file can hold several identities.
            passphrase: Encrypts the private keys. A wrong one raises InvalidPassphraseError.
            org: Organization identifier. A saved identity of another organization is refused.
            label: Which identity in the file.
            **new: Passed to ``create`` the first time, such as ``entity_type``.
        """
        store = KeyStore(path)
        if store.is_initialized:
            store.unlock(passphrase)
        else:
            store.initialize(passphrase)
        saved = store.get_identity(label)
        if saved is None:
            agent = cls.create(org=org, audit_path=audit_path, **new)
            if agent.save(store, label):
                if resolver is not None:
                    agent._resolver = resolver
                    resolver.register(agent.did_document)
                return agent
            saved = store.get_identity(label)  # another process was faster: use its identity
        return cls._from_saved(*saved, org=org, audit_path=audit_path, resolver=resolver)

    def save(self, store: KeyStore, label: str = "agent") -> bool:
        """Keep this identity in an unlocked keystore. Returns False if the label is taken."""
        keys = json.dumps({
            "signing": self._signing_keypair.secret_key.hex(),
            "kem": self._kem_keypair.secret_key.hex(),
        }).encode()
        return store.store_identity(label, self._did_document.model_dump_json(by_alias=True), keys)

    @classmethod
    def _from_saved(
        cls, document_json: str, keys: bytes, org: str, audit_path: Path | None,
        resolver: DIDResolver | None,
    ) -> TrustAgent:
        document = TrustHubDIDDocument.model_validate_json(document_json)
        secret = {name: bytes.fromhex(value) for name, value in json.loads(keys).items()}
        level = document.trust_hub.security_level
        did = TrustHubDID(document.id)
        if did.org != org.lower().strip():
            raise InvalidDIDError(f"The saved identity belongs to '{did.org}', not '{org}'")

        def key(encoded: str, algorithm: str, secret_key: bytes) -> KeyPair:
            return KeyPair.create(algorithm, base58.b58decode(encoded[1:]), secret_key)

        signing = key(document.verification_method[0].public_key_multibase,
                      SECURITY_LEVEL_TO_MLDSA[level].value, secret["signing"])
        kem = next(m for m in document.verification_method if m.id == document.key_agreement[0])
        agent = cls(
            did=did,
            signing_keypair=signing,
            kem_keypair=key(kem.public_key_multibase,
                            SECURITY_LEVEL_TO_MLKEM.get(level, MLKEMLevel.LEVEL_3).value,
                            secret["kem"]),
            did_document=document,
            security_level=level,
            hybrid_mode=document.trust_hub.hybrid_mode,
            audit_logger=AuditLogger(path=audit_path) if audit_path else AuditLogger(),
            resolver=resolver,
        )
        if TrustHubDID.create(did.org, signing.public_key) != did:
            raise InvalidDIDError("The saved identity does not fit its key")
        return agent

    @property
    def did(self) -> str:
        """The agent's DID string."""
        return str(self._did)

    @property
    def did_object(self) -> TrustHubDID:
        """The agent's TrustHubDID object."""
        return self._did

    @property
    def did_document(self) -> TrustHubDIDDocument:
        """The agent's DID document."""
        return self._did_document

    @property
    def public_key(self) -> bytes:
        """The agent's PQC signing public key."""
        return self._signing_keypair.public_key

    @property
    def kem_public_key(self) -> bytes:
        """The agent's ML-KEM public key for key exchange."""
        return self._kem_keypair.public_key

    @property
    def security_level(self) -> int:
        return self._security_level

    def sign_message(self, message: bytes) -> SignedMessage:
        """Sign a message with this agent's PQC private key.

        Args:
            message: The message bytes to sign.

        Returns:
            A SignedMessage containing the message, signature, and metadata.
        """
        signed = self._signer.sign_message(message, self._signing_keypair)

        self._audit.log(
            agent_did=str(self._did),
            action="sign",
            result="success",
            action_payload=message,
        )

        return signed

    def sign_quietly(self, message: bytes) -> bytes:
        """Sign without an audit entry, for records that are themselves kept in the ledger."""
        return self._signer.sign_message(message, self._signing_keypair).signature

    def verify_message(self, signed_message: SignedMessage, peer_did: str) -> bool:
        """Verify a signed message from another agent.

        Args:
            signed_message: The SignedMessage to verify.
            peer_did: The DID of the expected signer.

        Returns:
            True if the signature is valid.
        """
        # Resolve peer's DID document to get their public key
        peer_doc = self._resolver.resolve(peer_did)
        peer_pk_multibase = peer_doc.verification_method[0].public_key_multibase

        # Decode multibase (z + base58)
        peer_pk = base58.b58decode(peer_pk_multibase[1:])  # Strip 'z' prefix

        result = self._signer.verify_signed_message(signed_message, peer_pk)

        self._audit.log(
            agent_did=str(self._did),
            peer_did=peer_did,
            action="verify",
            result="success" if result else "failure",
        )

        return result

    def export_did_document(self) -> dict:
        """Export the DID document as a JSON-serializable dict."""
        return self._did_document.model_dump(by_alias=True, mode="json")

    # --- Credentials ---

    def credential_issuer(self, ledger_store: LedgerStore | None = None) -> CredentialIssuer:
        """An issuer that signs with this identity's key. Use this DID as ``issuer_did``."""
        from trusthub.credentials.issuer import CredentialIssuer

        return CredentialIssuer(self._signer, self._signing_keypair, ledger_store)

    def present(self, credentials: list[W3CVerifiableCredential]) -> VerifiablePresentation:
        """Sign a presentation of credentials that were issued to this identity."""
        from trusthub.credentials.holder import CredentialHolder

        holder = CredentialHolder(self.did)
        for credential in credentials:
            holder.store(credential)
        return holder.create_presentation(
            [c.id for c in credentials], signer=self._signer, keypair=self._signing_keypair
        )

    # --- Ledger integration (lazy-initialized) ---

    def _ensure_ledger(self) -> None:
        """Lazily initialize ledger components."""
        if not hasattr(self, "_ledger_store") or self._ledger_store is None:
            from trusthub.ledger.store import LedgerStore
            from trusthub.ledger.credentials import CredentialManager
            from trusthub.ledger.delegation import DelegationManager
            from trusthub.ledger.scoring import TrustScorer

            self._ledger_store = LedgerStore()
            self._credential_manager = CredentialManager(
                self._ledger_store, self._signer, self._signing_keypair,
            )
            self._delegation_manager = DelegationManager(self._ledger_store)
            self._trust_scorer = TrustScorer(self._ledger_store)

    def record_trust_proof(
        self,
        peer_did: str,
        proof_type: str,
        evidence_hash: str | None = None,
    ) -> None:
        """Record a trust proof in the ledger.

        Args:
            peer_did: DID of the subject being attested.
            proof_type: Type of proof (e.g., "identity_verified").
            evidence_hash: Optional hash of supporting evidence.
        """
        self._ensure_ledger()
        from trusthub.constants import LedgerEntryType

        payload = {
            "verifier_did": self.did,
            "subject_did": peer_did,
            "proof_type": proof_type,
            "evidence_hash": evidence_hash,
            "confidence": 1.0,
        }

        signed = self.sign_message(
            f"trust_proof:{peer_did}:{proof_type}".encode()
        )

        self._ledger_store.append(
            entry_type=LedgerEntryType.TRUST_PROOF,
            issuer_did=self.did,
            subject_did=peer_did,
            payload=payload,
            signature=signed.signature.hex(),
        )

    def issue_credential(
        self,
        subject_did: str,
        credential_type: str,
        claims: dict | None = None,
        ttl_seconds: int | None = None,
    ):
        """Issue a verifiable credential to another agent.

        Args:
            subject_did: DID of the credential subject.
            credential_type: Type of credential.
            claims: Credential claims/attributes.
            ttl_seconds: Optional time-to-live.

        Returns:
            The issued VerifiableCredential.
        """
        self._ensure_ledger()
        return self._credential_manager.issue(
            issuer_did=self.did,
            subject_did=subject_did,
            credential_type=credential_type,
            claims=claims,
            ttl_seconds=ttl_seconds,
        )

    def delegate_capability(
        self,
        delegate_did: str,
        capabilities: list[str],
        ttl_seconds: int | None = None,
    ):
        """Delegate capabilities to another agent.

        Args:
            delegate_did: DID of the delegate.
            capabilities: List of capability strings to delegate.
            ttl_seconds: Optional time-to-live.

        Returns:
            The DelegationRecord.
        """
        self._ensure_ledger()
        return self._delegation_manager.delegate(
            delegator_did=self.did,
            delegate_did=delegate_did,
            capabilities=capabilities,
            ttl_seconds=ttl_seconds,
        )

    def get_trust_score(self, subject_did: str) -> float:
        """Get or compute the trust score for a subject.

        Args:
            subject_did: DID of the subject to score.

        Returns:
            Trust score between 0.0 and 1.0.
        """
        self._ensure_ledger()
        entry = self._trust_scorer.compute_score(subject_did)
        return entry.score
