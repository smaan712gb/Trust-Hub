"""Opt-in CPU recognition of people and companies without a directory of names.

See docs/offline-names.md for the model, attribution and limits. No network client,
model download or third-party inference import is needed to import this module.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

# Horizon-Labs/pii-redactor-small, revision d68e6d89698de9bd91c1dadc49d16479024b7213.
# The label indices below are specific to this graph and tokenizer.
_TOKENIZER_SHA256 = "ac6fc8196d1db9ef82e68f6088e8d77d711b8c6f07589cec7d9d59c4adfc9a1e"
_MODEL_SHA256 = "0866ce86f352b1a1149049e87511aa68b1cb87958a3a4fa5ef5f63536d94ffa0"
_PERSON = (41, 42)  # B-PERSON, I-PERSON
_COMPANY = (35, 36)  # B-ORGANIZATION, I-ORGANIZATION
_RULE = "offline-names"

# Score the complete spelling even when just one wordpiece carries the signal.
# Keep accents, apostrophes and hyphens, without changing source coordinates.
_WORD = re.compile(r"(?:[^\W_]|[\u0300-\u036f])+(?:[-'’‐‑](?:[^\W_]|[\u0300-\u036f])+)*")
_TITLES = frozenset({"mr", "mrs", "ms", "dr", "prof", "sgt", "lt", "col", "gen", "rev", "mx"})
_CONNECTORS = frozenset({"at", "by", "for", "from", "to", "with", "via"})


def _read_checked(path: Path, expected: str) -> bytes:
    try:
        data = path.read_bytes()
    except OSError:
        raise VaultResolverError(f"Cannot read the local name model file {path.name}") from None
    if hashlib.sha256(data).hexdigest() != expected:
        raise VaultResolverError(f"Unexpected content in local name model file {path.name}")
    return data


@dataclass(frozen=True)
class _Word:
    start: int
    end: int
    person: float
    company: float

    @property
    def strength(self) -> float:
        return self.person + self.company


def _joinable(text: str, left: _Word, right: _Word) -> bool:
    gap = text[left.end : right.start]
    return gap in {" ", "&", " & ", "\u00a0"} or (left.end - left.start == 1 and gap in {".", ". "})


def _decode(text: str, words: list[_Word]) -> Iterable[Finding]:
    # Calibrated for recall on the practice sets. A pair of adjacent words
    # with company evidence can identify a business without a strong token.
    anchors = [w.strength >= 0.015 for w in words]
    for i in range(1, len(words)):
        left, right = words[i - 1], words[i]
        if min(left.company, right.company) >= 0.002 and _joinable(text, left, right):
            anchors[i - 1] = anchors[i] = True

    # Extend by at most one weaker word on either side (e.g. an initial).
    # A weak neighbour cannot promote another one down the sentence.
    def include(i: int) -> bool:
        word = words[i]
        spelling = text[word.start : word.end].casefold()
        if text.startswith(".", word.end) and spelling in _TITLES:
            return False
        # A low-confidence preposition can otherwise turn "person at firm"
        # into one PERSON token, also hiding the relationship.
        if word.strength < 0.1 and spelling in _CONNECTORS:
            return False
        if anchors[i]:
            return True
        return word.strength >= 0.001 and (
            (i > 0 and anchors[i - 1] and _joinable(text, words[i - 1], word))
            or (i + 1 < len(words) and anchors[i + 1] and _joinable(text, word, words[i + 1]))
        )

    i = 0
    while i < len(words):
        if not include(i):
            i += 1
            continue
        end = i + 1
        while end < len(words) and include(end) and _joinable(text, words[end - 1], words[end]):
            end += 1
        span = words[i:end]
        # The model often favours PERSON even for firms. Reweight only the
        # category of an accepted span, independently of detection.
        company = sum(w.company for w in span)
        person = sum(w.person for w in span)
        kind = "ORG" if 8 * company >= person else "PERSON"
        yield Finding(span[0].start, span[-1].end, kind, _RULE)
        i = end


class OfflineNameResolver:
    """English prose and forms, with a verified local ONNX model. Use with PatternResolver."""

    name = _RULE

    def __init__(self, model_dir: str | Path, *, threads: int = 4) -> None:
        if threads < 1:
            raise ValueError("threads must be positive")
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
            from tokenizers import Tokenizer
        except ImportError:
            raise VaultResolverError("Install the optional CPU name dependencies first") from None

        root = Path(model_dir)
        tokenizer = _read_checked(root / "tokenizer.json", _TOKENIZER_SHA256)
        graph = _read_checked(root / "onnx" / "model_quantized.onnx", _MODEL_SHA256)
        try:
            self._tokenizer = Tokenizer.from_buffer(tokenizer)
            self._tokenizer.no_padding()
            self._tokenizer.enable_truncation(max_length=512, stride=128)
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            ort.disable_telemetry_events()
            self._session = ort.InferenceSession(
                graph, sess_options=options, providers=["CPUExecutionProvider"]
            )
        except Exception:
            raise VaultResolverError("Could not initialize the local name model") from None

    def find(self, text: str) -> list[Finding]:
        if not text:
            return []
        try:
            return list(_decode(text, self._score(text)))
        except Exception:
            # Do not pass through backend diagnostics that could include the input.
            raise VaultResolverError("Local name detection failed") from None

    def _score(self, text: str) -> list[_Word]:
        import numpy as np

        # Token offsets refer to the original string, including in overflow
        # windows. Combine evidence before forming spans across a window edge.
        scores = np.zeros((len(text), 2), dtype=np.float32)
        encoded = self._tokenizer.encode(text)
        for window in (encoded, *encoded.overflowing):
            ids = np.asarray([window.ids], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            logits = self._session.run(["logits"], inputs)[0][0]
            if logits.shape != (ids.shape[1], 59) or not np.isfinite(logits).all():
                raise ValueError("Invalid local name model output")
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            names = np.stack([probs[:, group].sum(axis=1) for group in (_PERSON, _COMPANY)], axis=1)
            for (start, end), pair in zip(window.offsets, names, strict=True):
                scores[start:end] = np.maximum(scores[start:end], pair)

        result = []
        for match in _WORD.finditer(text):
            if any(c.isalpha() for c in match.group()):
                person, company = scores[match.start() : match.end()].max(axis=0)
                result.append(_Word(match.start(), match.end(), float(person), float(company)))
        return result

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
