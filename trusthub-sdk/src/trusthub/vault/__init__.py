"""Trust Vault — keep sensitive values out of model calls.

Values are replaced with random typed tokens before a request leaves your systems, and put
back only for a person, or by the deployment's own service identity after approval. The
token map stays in memory. A model that never sees a value cannot leak it; it can still
propose harmful actions, so keep using policies, least privilege and approvals.
"""

from trusthub.vault.audit import VaultAuditReport, verify_vault_audit
from trusthub.vault.entity_tagger import LocalTaggerResolver
from trusthub.vault.resolvers import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    ERP_PATTERNS,
    STRICT_PATTERNS,
    ExternalOntologyResolver,
    FieldNameResolver,
    FieldRuleResolver,
    Finding,
    HTTPOntologyTransport,
    KnownValuesResolver,
    LocalModelResolver,
    PatternResolver,
    SensitivityResolver,
)
from trusthub.vault.streaming import StreamingDetokenizer
from trusthub.vault.tokenizer import SemanticTokenizer
from trusthub.vault.tokens import MODEL_NOTE, TokenVault
from trusthub.vault.vault import TrustVault, VaultSession, default_vault_policy

__all__ = [
    "AMOUNT_PATTERNS",
    "DEFAULT_PATTERNS",
    "ERP_PATTERNS",
    "ExternalOntologyResolver",
    "FieldNameResolver",
    "FieldRuleResolver",
    "Finding",
    "HTTPOntologyTransport",
    "KnownValuesResolver",
    "LocalModelResolver",
    "LocalTaggerResolver",
    "MODEL_NOTE",
    "PatternResolver",
    "STRICT_PATTERNS",
    "SemanticTokenizer",
    "SensitivityResolver",
    "StreamingDetokenizer",
    "TokenVault",
    "TrustVault",
    "VaultAuditReport",
    "VaultSession",
    "default_vault_policy",
    "verify_vault_audit",
]
