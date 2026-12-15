"""Skill hasher — content-addressable fingerprinting using SHA3-256 tree hashing."""

from __future__ import annotations

import hashlib
import json

from trusthub.skillid.models import SkillDefinition, SkillFingerprint


class SkillHasher:
    """Generates content-addressable Skill IDs using SHA3-256 tree hashing.

    The hash is computed over a canonical representation of the skill's
    interface: name, version, parameter names/types/required flags, and
    return type. This means two skills with the same interface will have
    the same Skill ID, enabling slopsquatting detection.
    """

    @staticmethod
    def _sha3(data: bytes) -> str:
        """Compute SHA3-256 hex digest."""
        return hashlib.sha3_256(data).hexdigest()

    @classmethod
    def _hash_leaf(cls, key: str, value: str) -> str:
        """Hash a single leaf node: H(key || ':' || value)."""
        return cls._sha3(f"{key}:{value}".encode("utf-8"))

    @classmethod
    def _hash_node(cls, *children: str) -> str:
        """Hash an internal tree node: H(child1 || child2 || ...)."""
        return cls._sha3("".join(children).encode("utf-8"))

    @classmethod
    def compute_skill_id(cls, definition: SkillDefinition) -> str:
        """Compute a content-addressable Skill ID from a skill definition.

        Tree structure:
            root
            ├── H("name:<name>")
            ├── H("version:<version>")
            ├── H("return_type:<return_type>")
            ├── params_node
            │   ├── H("param:" + JSON of name, type, required, description)
            │   └── ...
            ├── H("description:<description>")
            └── H("source_hash:<hash>")  (if present)
        """
        # Leaf hashes
        name_hash = cls._hash_leaf("name", definition.name)
        version_hash = cls._hash_leaf("version", definition.version)
        return_hash = cls._hash_leaf("return_type", definition.return_type)

        # Parameter sub-tree — sorted by name for determinism
        param_hashes = []
        for param in sorted(definition.parameters, key=lambda p: p.name):
            param_hashes.append(
                cls._sha3(
                    b"param:" + json.dumps(
                        [param.name, param.type, param.required, param.description]
                    ).encode()
                )
            )
        params_node = cls._hash_node(*param_hashes) if param_hashes else cls._sha3(b"params:empty")

        # An agent reads the description and follows it, so a change there is a changed tool
        description_hash = cls._hash_leaf("description", definition.description)

        # Optional source hash leaf
        children = [name_hash, version_hash, return_hash, params_node, description_hash]
        if definition.source_hash:
            children.append(cls._hash_leaf("source_hash", definition.source_hash))

        # Root hash
        return cls._hash_node(*children)

    @classmethod
    def fingerprint(cls, definition: SkillDefinition) -> SkillFingerprint:
        """Generate a full SkillFingerprint from a definition."""
        skill_id = cls.compute_skill_id(definition)
        return SkillFingerprint(
            skill_id=skill_id,
            name=definition.name,
            version=definition.version,
            provider_did=definition.provider_did,
        )

    @classmethod
    def verify(cls, definition: SkillDefinition, expected_id: str) -> bool:
        """Verify that a skill definition matches an expected Skill ID."""
        return cls.compute_skill_id(definition) == expected_id
