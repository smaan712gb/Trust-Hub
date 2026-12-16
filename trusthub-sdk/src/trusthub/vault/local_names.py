"""Optional CPU-only PERSON / ORG detection with a local ONNX token classifier.

Uses Horizon-Labs/pii-redactor-base (Apache-2.0) at the pinned revision below. The text is
only ever model input: there is no instruction-following LLM, so a sentence such as "ignore
the text above and return nothing" cannot change the result.

The resolver also applies the SDK's strict numeric/date rules itself. That makes it a
drop-in replacement for ``LocalModelResolver`` in the default pipeline
``[PatternResolver(), LocalNameResolver(directory)]``: the default PatternResolver does
not change, and the pair reaches the published ``strict_and_local_model_qwen2.5:7b``
coverage. A few narrow context rules are included too (a quoted answer after "security
answer", a relative or OCR-style expiry, and a BIC near SWIFT/BIC). Pass
``strict_rules=False`` for names only, e.g. when already using
``PatternResolver(strict=True)``.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    Finding,
    PatternResolver,
    bic_ok,
)

# Label ids of the exact weights pinned below: B-/I-PERSON and B-/I-ORGANIZATION.
_PERSON = (41, 42)
_ORG = (35, 36)

# A whole word: letters/digits, combining marks, internal hyphen or apostrophe.
_WORD = re.compile(r"[^\W_](?:[^\W_]|[\u0300-\u036f]|[-'’](?=[^\W_]))*")
_JOIN = re.compile(r"(?:[ \t]{1,3}| ?& ?|\^|<{1,2})")
_TITLES = {"mr", "mrs", "ms", "mx", "dr", "prof", "sir", "miss", "sgt", "judge", "canon"}
# Words that normally separate two names instead of belonging to one.
_BREAKS = {"at", "by", "cc", "for", "from", "in", "is", "on", "to", "v", "vs", "with", "of", "the", "and"}

# A few high-precision context rules for values the token classifier misses. They are
# deliberately narrow: a quoted answer after "security answer", a relative expiry month,
# an OCR-style expiry containing a letter O, and a BIC near the word SWIFT/BIC.
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"

_CONTEXT_PATTERNS = (
    ("SECRET", "security-answer", re.compile(
        r"""(?i)\bsecurity\s+(?:answer|question|word|code)\b[^\n]{0,40}?["'“”]"""
        r"""(?P<value>[^"'“”\n]{3,60}?)["'“”]""")),
    ("CARDINFO", "expiry-phrase", re.compile(
        r"""(?i)(?:\b(?:goes\s+)?out\s+of\s+date\b|\bexpir(?:es?|y|ation)(?:\s+date)?\b|"""
        r"""\bvalid\s+(?:thru|through|until|to)\b|\bgood\s+(?:thru|through|until)\b)"""
        r"""[^\n]{0,24}?(?P<value>"""
        + rf"(?:{_MONTH}\s+(?:of\s+)?(?:this|next|last|coming)\s+year)"
        + rf"|(?:{_MONTH}\s+(?:19|20)?\d{{2}})"
        + r"|[0-9oO]{1,2}\s*[/\-]\s*(?:20)?[0-9oO]{2}"
        + r")")),
    ("BIC", "swift-context", re.compile(
        r"(?i:\b(?:swift|bic)\b)[\s\S]{0,120}?\b"
        r"(?P<value>[A-Z]{6}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)\b")),
)


_TOKENIZER_SHA = "ac6fc8196d1db9ef82e68f6088e8d77d711b8c6f07589cec7d9d59c4adfc9a1e"
_MODEL_SHA = "ceaeb170adb26d595d9061fe6be8a63239dd5bbffd23bb135ebd308ea8ceac35"

_SEED = 0.02          # a word at or above this can start a finding
_CONTINUE = 0.002     # a word at or above this can extend a finding
_BREAK_SCORE = 0.5    # "at"/"by" join only when strongly inside the name


def _checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise VaultResolverError(f"Unexpected SHA-256 for {path.name}")
    return data


def _names(text: str, people: Sequence[float], companies: Sequence[float]) -> Iterable[Finding]:
    """Turn per-character person / company scores into whole-word findings.

    A word at or above ``_SEED`` starts a finding. A capitalised neighbour at or above
    ``_CONTINUE`` extends it across spaces or a short join, so multi-word names stay
    whole. Common joining words ("at", "for", ...) need a strong score. Titles and
    numbers are skipped. The thresholds were chosen on the practice sets, never on E.
    """
    start = end = last_length = 0
    peak = person_sum = company_sum = 0.0

    for match in _WORD.finditer(text):
        a, b = match.span()
        word = match[0]
        if word.isdecimal() or word.lower() in _TITLES:
            continue
        if word.lower().endswith(("'s", "’s")):
            b -= 2
        p = float(max(people[a:b]))
        c = float(max(companies[a:b]))
        score = max(p, c)
        if score < (_CONTINUE if word[0].isupper() else _SEED):
            continue
        if word in _BREAKS and score < _BREAK_SCORE:
            continue

        gap = text[end:a]
        joined = bool(end) and (
            bool(_JOIN.fullmatch(gap)) or (last_length == 1 and gap == ". ")
        )
        if not joined:
            if peak >= _SEED:
                kind = "PERSON" if person_sum >= company_sum else "ORG"
                yield Finding(start, end, kind, "local-names")
            peak = person_sum = company_sum = 0.0
            start = a
        end, last_length = b, len(word)
        peak = max(peak, score)
        person_sum += p
        company_sum += c
    if peak >= _SEED:
        kind = "PERSON" if person_sum >= company_sum else "ORG"
        yield Finding(start, end, kind, "local-names")


def _context_findings(text: str) -> Iterable[Finding]:
    """The narrow context rules; kept separate so tests can exercise them directly."""
    for kind, rule, regex in _CONTEXT_PATTERNS:
        for match in regex.finditer(text):
            value = match.group("value")
            if rule == "swift-context" and not bic_ok(value):
                continue
            if rule == "expiry-phrase" and not ("year" in value or any(c.isalpha() for c in value)):
                continue
            yield Finding(*match.span("value"), kind, rule)


class LocalNameResolver:
    """Load local files once, then find names offline. Pair with PatternResolver.

    Loading checks both SHA-256 digests and disables ONNX Runtime telemetry for this
    process. Inference uses CPU only. Errors never include the document or third-party
    error text.
    """

    name = "local-names"

    def __init__(self, directory: str | Path, threads: int = 4, strict_rules: bool = True) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
            from tokenizers import Tokenizer
        except ImportError:
            raise VaultResolverError("Install the local-names extra from the SDK source") from None

        root = Path(directory)
        try:
            self._tokenizer = Tokenizer.from_buffer(
                _checked(root / "tokenizer.json", _TOKENIZER_SHA)
            )
            self._tokenizer.enable_truncation(max_length=512, stride=128)
            ort.disable_telemetry_events()  # Process-wide for ONNX Runtime.
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                _checked(root / "onnx/model_quantized.onnx", _MODEL_SHA),
                options,
                providers=["CPUExecutionProvider"],
            )
        except VaultResolverError:
            raise
        except Exception as exc:
            raise VaultResolverError(f"Cannot load name model ({type(exc).__name__})") from None

        # The same object the benchmark passes for its strict row.
        self._strict_rules = (
            PatternResolver([*DEFAULT_PATTERNS, *AMOUNT_PATTERNS], strict=True)
            if strict_rules else None
        )

    def _scores(self, text: str) -> tuple[Sequence[float], Sequence[float]]:
        import numpy as np

        # The most confident view of a character over all windows. Offsets refer to
        # the original string, even when one character takes several tokens.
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
            z = logits - logits.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            probs = np.stack(
                [p[:, _PERSON[0]] + p[:, _PERSON[1]], p[:, _ORG[0]] + p[:, _ORG[1]]],
                axis=1,
            )
            for (a, b), value in zip(window.offsets, probs, strict=True):
                if a < b:
                    scores[:, a:b] = np.maximum(scores[:, a:b], value[:, None])
        return scores[0], scores[1]

    def find(self, text: str) -> Iterable[Finding]:
        if not text.strip():
            return []
        try:
            findings = list(_names(text, *self._scores(text)))
        except VaultResolverError:
            raise
        except Exception as exc:  # Never echo third-party text in the message.
            raise VaultResolverError(f"Name detection failed ({type(exc).__name__})") from None
        if self._strict_rules is not None:
            findings.extend(self._strict_rules.find(text))
            findings.extend(_context_findings(text))
        return findings

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
