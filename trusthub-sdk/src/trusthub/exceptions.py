"""Trust Hub exceptions."""


class TrustHubError(Exception):
    """Base exception for all Trust Hub errors."""


# Crypto errors
class CryptoError(TrustHubError):
    """Base exception for cryptographic operations."""


class KeyGenerationError(CryptoError):
    """Failed to generate a keypair."""


class SigningError(CryptoError):
    """Failed to sign a message."""


class VerificationError(CryptoError):
    """Signature verification failed."""


class InvalidSignatureError(VerificationError):
    """The signature is invalid for the given message and public key."""


class EncryptionError(CryptoError):
    """Failed to encrypt data."""


class DecryptionError(CryptoError):
    """Failed to decrypt data."""


# Identity errors
class IdentityError(TrustHubError):
    """Base exception for identity operations."""


class InvalidDIDError(IdentityError):
    """The DID string is malformed or invalid."""


class DIDNotFoundError(IdentityError):
    """The requested DID was not found in the registry."""


class DIDDocumentError(IdentityError):
    """Failed to construct or validate a DID document."""


# Keystore errors
class KeyStoreError(TrustHubError):
    """Base exception for key storage operations."""


class KeyStoreLockedError(KeyStoreError):
    """The keystore is locked and must be unlocked first."""


class KeyNotFoundError(KeyStoreError):
    """The requested key was not found in the keystore."""


class InvalidPassphraseError(KeyStoreError):
    """The provided passphrase is incorrect."""


# Transport errors
class TransportError(TrustHubError):
    """Base exception for transport operations."""


class HandshakeError(TransportError):
    """The PQuAKE handshake failed."""


class SessionExpiredError(TransportError):
    """The secure session has expired."""


class ReplayAttackError(TransportError):
    """A replay attack was detected (duplicate or out-of-order sequence number)."""


# Audit errors
class AuditError(TrustHubError):
    """Base exception for audit operations."""


class ChainIntegrityError(AuditError):
    """The audit chain has been tampered with."""


# Policy errors
class PolicyError(TrustHubError):
    """Base exception for policy operations."""


class PolicyDeniedError(PolicyError):
    """The request was denied by policy."""


class PolicyLoadError(PolicyError):
    """Failed to load policy configuration."""


# Gateway errors
class GatewayError(TrustHubError):
    """Base exception for gateway operations."""


class RateLimitExceededError(GatewayError):
    """Request rate limit exceeded."""


class UpstreamServiceError(GatewayError):
    """Failed to communicate with upstream service."""


# Ledger errors
class LedgerError(TrustHubError):
    """Base exception for ledger operations."""


class LedgerEntryNotFoundError(LedgerError):
    """The requested ledger entry was not found."""


class LedgerIntegrityError(LedgerError):
    """The ledger hash chain has been tampered with."""


class CredentialExpiredError(LedgerError):
    """The credential has expired."""


class CredentialRevokedError(LedgerError):
    """The credential has been revoked."""


class DelegationExpiredError(LedgerError):
    """The delegation has expired."""


class InvalidMerkleProofError(LedgerError):
    """The Merkle inclusion proof is invalid."""


# Federation errors
class FederationError(TrustHubError):
    """Base exception for federation operations."""


class FederationExpiredError(FederationError):
    """The federation agreement has expired."""


class FederationNotFoundError(FederationError):
    """The requested federation was not found."""


# ADR errors
class ADRError(TrustHubError):
    """Base exception for Agent Detection & Response operations."""


class ThreatDetectedError(ADRError):
    """A threat was detected by the behavior monitor."""


class AgentQuarantinedError(ADRError):
    """The identity has been quarantined due to threat detection."""


class BehaviorProfileError(ADRError):
    """Failed to build or update a behavior profile."""


# Skill ID errors
class SkillIDError(TrustHubError):
    """Base exception for Skill ID operations."""


class SkillNotFoundError(SkillIDError):
    """The requested skill was not found in the registry."""


class SkillTamperingError(SkillIDError):
    """The skill hash does not match the registered fingerprint."""


class SkillRegistrationError(SkillIDError):
    """Failed to register a skill in the registry."""


# AARTS errors
class AARTSError(TrustHubError):
    """Base exception for AARTS protocol operations."""


class AARTSEngineFailureError(AARTSError):
    """The AARTS security engine failed — deny-by-default applies."""


class AARTSPolicyViolationError(AARTSError):
    """The request violates AARTS runtime safety policy."""


# Beacon errors
class BeaconError(TrustHubError):
    """Base exception for threat intelligence beacon operations."""


class BeaconVerificationError(BeaconError):
    """Failed to verify a beacon's PQC signature."""


class BeaconExpiredError(BeaconError):
    """The beacon alert has expired."""


# Trust Vault errors
class VaultError(TrustHubError):
    """Base exception for Trust Vault. Messages never contain a protected value."""


class VaultAccessDeniedError(VaultError):
    """The identity may not use the vault this way."""


class VaultReleaseError(VaultAccessDeniedError):
    """A message holds values that may not go to this recipient without a person's approval."""


class VaultApprovalError(VaultError):
    """A restore approval is missing, expired, reused or for different content."""


class VaultResolverError(VaultError):
    """A sensitivity resolver failed, so nothing may be sent."""


class VaultClosedError(VaultError):
    """The vault session has ended and its values are gone."""
