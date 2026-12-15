"""Credential verification for W3C Verifiable Credentials."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import base58

from trusthub.constants import LedgerEntryType
from trusthub.credentials.models import VerifiablePresentation, W3CVerifiableCredential
from trusthub.crypto.signing import PQCSigner, verifier_for
from trusthub.exceptions import (
    CredentialExpiredError,
    CredentialRevokedError,
    VerificationError,
)
from trusthub.identity.resolver import DIDResolver
from trusthub.ledger.store import LedgerStore


class CredentialVerifier:
    """Verifies W3C Verifiable Credentials and Presentations."""

    def __init__(
        self,
        resolver: DIDResolver,
        signer: PQCSigner,
        ledger_store: LedgerStore | None = None,
    ) -> None:
        """``signer`` is not used any more: each public key decides its own security level."""
        self._resolver = resolver
        self._ledger_store = ledger_store

    def verify(self, credential: W3CVerifiableCredential) -> bool:
        """Verify a W3C Verifiable Credential.

        This shows who issued it, not that you should trust them: anyone can issue a
        credential to themselves. Compare ``credential.issuer`` with the issuers you accept.

        Checks:
        - Proof exists
        - Not expired
        - Issuer DID resolves and is not deactivated
        - Signature is valid against issuer's public key
        - Not revoked (if ledger_store provided)

        Args:
            credential: The credential to verify.

        Returns:
            True if the credential is valid.

        Raises:
            VerificationError: If proof is missing or signature verification fails.
            CredentialExpiredError: If the credential has expired.
            DIDNotFoundError: If the issuer DID cannot be resolved.
            InvalidSignatureError: If the signature is invalid.
            CredentialRevokedError: If the credential has been revoked.
        """
        # Check proof exists
        if credential.proof is None:
            return False

        # Check expiration
        if credential.expiration_date is not None:
            if credential.expiration_date <= datetime.now(timezone.utc):
                raise CredentialExpiredError(
                    f"Credential {credential.id} has expired"
                )

        self._check_signature(credential, credential.issuer)

        # Check revocation status in ledger
        if self._ledger_store is not None:
            revocations = self._ledger_store.query(
                subject_did=credential.id,
                entry_type=LedgerEntryType.REVOCATION,
            )
            if len(revocations) > 0:
                raise CredentialRevokedError(
                    f"Credential {credential.id} has been revoked"
                )

        return True

    def _check_signature(
        self, signed: W3CVerifiableCredential | VerifiablePresentation, signer_did: str
    ) -> None:
        """Raise unless ``signer_did``'s own key signed this credential or presentation."""
        doc = self._resolver.resolve(signer_did)
        if doc.deactivated:
            raise VerificationError(f"{signer_did} is deactivated")
        # Multibase: strip 'z' prefix, then base58 decode
        public_key = base58.b58decode(doc.verification_method[0].public_key_multibase[1:])
        content = signed.model_dump(by_alias=True, mode="json", exclude={"proof"})
        payload = json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
        verifier_for(public_key).verify(payload, bytes.fromhex(signed.proof.proof_value), public_key)

    def verify_presentation(
        self, presentation: VerifiablePresentation
    ) -> dict:
        """Verify a presentation: its holder signed it, and holds every credential in it.

        This stops someone from presenting a credential they copied. It does not show when
        the presentation was made, so a captured one can be shown again.

        Args:
            presentation: The presentation to verify.

        Returns:
            Dict with "valid" (bool), "results" (list of per-credential results) and, if
            the presentation itself is refused, "error". Check "valid": the dict is always truthy.
        """
        results = []
        error = None
        if presentation.proof is None:
            error = "The holder did not sign this presentation"
        elif not presentation.verifiable_credential:
            error = "The presentation has no credentials"
        else:
            try:
                self._check_signature(presentation, presentation.holder)
            except Exception as e:
                error = f"Holder signature: {e}"
        all_valid = error is None

        for cred in presentation.verifiable_credential:
            try:
                valid = self.verify(cred)
                result = {"credential_id": cred.id, "valid": valid}
                if cred.credential_subject.get("id") != presentation.holder:
                    result.update(valid=False, error="Issued to someone other than the holder")
                results.append(result)
                all_valid = all_valid and result["valid"]
            except Exception as e:
                all_valid = False
                results.append({
                    "credential_id": cred.id,
                    "valid": False,
                    "error": str(e),
                })

        return {"valid": all_valid, "results": results, **({"error": error} if error else {})}
