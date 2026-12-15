"""Optional CPU-only PERSON / ORG detection using the local Horizon PII Redactor model."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

# Horizon-Labs/pii-redactor-base, 7f191a76e1365a9a54df1b617339835ff7e382d2.
# The label IDs below belong to these exact weights. No model code or downloads.
_TOKENIZER = "ac6fc8196d1db9ef82e68f6088e8d77d711b8c6f07589cec7d9d59c4adfc9a1e"
_MODEL = "ceaeb170adb26d595d9061fe6be8a63239dd5bbffd23bb135ebd308ea8ceac35"
_PERSON = (41, 42)  # B-PERSON, I-PERSON
_ORG = (35, 36)  # B-ORGANIZATION, I-ORGANIZATION


def _checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise VaultResolverError(f"Unexpected SHA-256 for {path.name}")
    return data


_WORD = re.compile(r"[^\W_](?:[^\W_]|[\u0300-\u036f]|[-'’](?=[^\W_]))*")
_JOIN = re.compile(r"(?:[ \t]{1,3}| ?& ?|\^|<{1,2})")
_TITLES = {"mr", "mrs", "ms", "mx", "dr", "prof", "sir", "miss", "sgt", "judge"}
_BREAKS = {"at", "by", "cc", "for", "from", "in", "is", "on", "to", "v", "vs", "with"}
_SEED = 0.02
_CONTINUATION = 0.002


def _names(text: str, people: Sequence[float], companies: Sequence[float]) -> Iterable[Finding]:
    """Recover whole words from subwords, keeping delimiters and possessives visible.

    Favor recall. A weak capitalized word can extend a stronger neighbor,
    e.g. Studio in a business name. It cannot trigger a finding by itself.
    We chose the thresholds on the practice documents in sets A to C.
    """
    start = end = last_length = 0
    peak = person = company = 0.0
    for match in _WORD.finditer(text):
        a, b = match.span()
        word = match[0]
        if word.isdecimal() or word.lower() in _TITLES:
            continue
        if word.lower().endswith(("'s", "’s")):
            b -= 2
        p, c = max(people[a:b]), max(companies[a:b])
        score = max(p, c)
        if score < (_CONTINUATION if word[0].isupper() else _SEED):
            continue
        if word in _BREAKS and score < 0.5:
            continue

        gap = text[end:a]
        if not end or not (_JOIN.fullmatch(gap) or (last_length == 1 and gap == ". ")):
            if peak >= _SEED:
                kind = "PERSON" if person >= company else "ORG"
                yield Finding(start, end, kind, LocalNameResolver.name)
            start, peak, person, company = a, 0.0, 0.0, 0.0
        end, last_length = b, len(word)
        peak = max(peak, score)
        person += p
        company += c
    if peak >= _SEED:
        kind = "PERSON" if person >= company else "ORG"
        yield Finding(start, end, kind, LocalNameResolver.name)


class LocalNameResolver:
    """Load once and pair with PatternResolver. No customer list is needed."""

    name = "local-names"

    def __init__(self, directory: str | Path) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
            from tokenizers import Tokenizer
        except ImportError:
            raise VaultResolverError("Install the local-names extra from the SDK source") from None

        root = Path(directory)
        try:
            self._tokenizer = Tokenizer.from_buffer(_checked(root / "tokenizer.json", _TOKENIZER))
            self._tokenizer.enable_truncation(max_length=512, stride=128)
            ort.disable_telemetry_events()  # Process-wide for ONNX Runtime.
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                _checked(root / "onnx/model_quantized.onnx", _MODEL),
                options,
                providers=["CPUExecutionProvider"],
            )
        except VaultResolverError:
            raise
        except Exception as exc:
            raise VaultResolverError(f"Cannot load name model ({type(exc).__name__})") from None

    def _scores(self, text: str) -> tuple[Sequence[float], Sequence[float]]:
        import numpy as np

        # Use the most confident view of a word in overlapping windows. Offsets
        # refer to the original string, even when a character takes multiple tokens.
        scores = np.zeros((2, len(text)), dtype=np.float32)
        first = self._tokenizer.encode(text)
        for window in (first, *first.overflowing):
            inputs = {
                "input_ids": np.asarray([window.ids], dtype=np.int64),
                "attention_mask": np.asarray([window.attention_mask], dtype=np.int64),
            }
            logits = self._session.run(None, inputs)[0][0]
            if not np.isfinite(logits).all():
                raise VaultResolverError("Invalid name model output")
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            names = np.stack([probs[:, labels].sum(axis=1) for labels in (_PERSON, _ORG)], axis=1)
            for (a, b), values in zip(window.offsets, names, strict=True):
                if a < b:
                    scores[:, a:b] = np.maximum(scores[:, a:b], values[:, None])
        return scores[0], scores[1]

    def find(self, text: str) -> Iterable[Finding]:
        if not text.strip():
            return ()
        try:
            return list(_names(text, *self._scores(text)))
        except Exception as exc:
            # Never include the document or any third-party error text in the message.
            raise VaultResolverError(f"Name detection failed ({type(exc).__name__})") from None

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
