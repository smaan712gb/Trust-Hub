"""Optional local record-aware redaction. Setup and limits in docs/record-resolver.md."""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import AMOUNT_PATTERNS, Finding, PatternResolver, not_a_date_or_price

if TYPE_CHECKING:
    from numpy.typing import NDArray

    Array = NDArray[Any]

_RULE = "record-models"
_PART = re.compile(r"[\w\u0300-\u036f]+(?:['’‐‑\-][\w\u0300-\u036f]+)*")
_BREAK = re.compile(r"\n+|(?<!\b[A-Za-z])[.?!][ \t]+")
_GAPS = {" ", ".", "-", "&", " & ", ". ", ", ", "^", "\u00a0"}
_REFERENCE = re.compile(r"\b[A-Za-z]{1,5}-\d{2,4}-\d{4,10}\b")
_DISPUTE = re.compile(
    r"(?i)\b(?:settle(?:ment|ments|d|s)?|claimants?|mediation|reserves?|counter(?:ed|offer)|counsel|"
    r"defendants?|plaintiffs?|indemnity|severance|out[- ]of[- ]court|court|litigation|"
    r"damages|arbitration|lawsuit|attorneys?|dispute|restitution|privileged|negotiations?)\b"
)
_MONEY = PatternResolver(AMOUNT_PATTERNS)
_IDS = re.compile(
    r"(?i)\b(?:customers?|clients?|members?|vendors?|suppliers?|accounts?|accts?|"
    r"beneficiar(?:y|ies)|employees?|payees?|patients?|applicants?|loyalty|taxpayers?)\b"
)
_STRICT = PatternResolver((), strict=True)
# One entry per B/I pair in newmean-ai/pii-large, starting after O.
_KINDS = (
    "PERSON",
    "PERSON",
    "EMAIL",
    "PHONE",
    "ADDRESS",
    "OTHERID",
    "ACCOUNT",
    "ORG",
    "OTHERID",
    "OTHERID",
    "OTHERID",
    "DOB",
    "SECRET",
)
# Intercept and coefficients in _features order. See benchmarks/fit_record_resolver.py.
_WEIGHTS = (
    -4.309183,
    0.752205,
    -0.502273,
    0.782686,
    1.646422,
    1.148007,
    0.674748,
    0.486644,
    0.342233,
    -2.229115,
    0.765216,
    -0.508924,
    -0.135709,
    -0.573602,
    -1.179512,
    -1.382103,
    0.650068,
    1.314972,
    0.530871,
    0.995556,
    -1.285397,
    -0.567009,
    0.559543,
    1.067898,
    -0.135661,
    0.789957,
    0.746193,
    0.817415,
    0.360000,
)


def _checked(path: Path, digest: str) -> bytes:
    try:
        data = path.read_bytes()
    except OSError:
        raise VaultResolverError(f"Missing or unreadable record model file {path.name}") from None
    if hashlib.sha256(data).hexdigest() != digest:
        raise VaultResolverError(f"Unexpected record model file {path.name}")
    return data


class _Tagger:
    """One verified graph and tokenizer, loaded once. No remote model resolution."""

    def __init__(self, tok: bytes, graph: bytes, window: int, labels: int, threads: int):
        import onnxruntime as ort  # type: ignore[import-untyped]
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_buffer(tok)
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=window, stride=window // 4)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        ort.disable_telemetry_events()
        self.session = ort.InferenceSession(
            graph, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.labels = labels

    def predict(self, text: str) -> Iterable[tuple[int, int, int, float]]:
        import numpy as np

        encoded = self.tokenizer.encode(text)
        for chunk in (encoded, *encoded.overflowing):
            ids = np.asarray([chunk.ids], dtype=np.int64)
            inputs = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            logits = self.session.run(["logits"], inputs)[0]
            if (
                logits.shape != (1, ids.shape[1], self.labels)
                or len(chunk.offsets) != ids.shape[1]
                or not np.isfinite(logits).all()
            ):
                raise ValueError("Invalid record model output")
            probs = np.exp(logits[0] - logits[0].max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            scores = probs[:, 1:]
            if self.labels > 2:
                scores = scores.reshape(len(chunk.ids), len(_KINDS), 2).sum(axis=2)
            best = scores.argmax(axis=1)
            for i, (start, end) in enumerate(chunk.offsets):
                if not 0 <= start <= end <= len(text):
                    raise ValueError("Invalid tokenizer offset")
                if start < end:
                    yield start, end, int(best[i]), float(scores[i, best[i]])


def _records(text: str) -> Iterable[tuple[int, str]]:
    start = 0
    for match in _BREAK.finditer(text):
        if text[start : match.start()].strip():
            yield start, text[start : match.start()]
        start = match.end()
    if start < len(text):
        yield start, text[start:]


def _features(text: str, parts: list[re.Match[str]], scores: Array) -> tuple[Array, Array]:
    """Local and document agreement, confidence by type, then spelling and adjacency."""
    import numpy as np

    person, local_person = scores[:, 0], scores[:, 1]
    all_tags, local_tags = scores[:, 2:15], scores[:, 15:]
    doc, local = all_tags.max(axis=1), local_tags.max(axis=1)
    peak = scores.max(axis=1)
    tags = np.maximum(all_tags, local_tags)
    human = np.maximum(person, local_person)
    kinds = np.asarray(_KINDS)[tags.argmax(axis=1)]
    kinds[human > 0.15] = "PERSON"

    columns = [
        np.ones(len(parts)),
        person,
        local_person,
        np.minimum(person, local_person),
        np.minimum(doc, local),
        np.minimum(human, np.maximum(doc, local)),
        np.log1p(50 * peak),
        np.log1p(50 * np.minimum(doc, local)),
        np.log1p(50 * np.minimum(person, local_person)),
    ]
    groups = ([0, 1], [2, 3, 8, 12], [4], [5], [6], [7], [9, 10], [11])
    columns.extend(tags[:, g].max(axis=1) for g in groups)
    shape = []
    for i, part in enumerate(parts):
        word = part.group()
        size = len(word)
        digits = sum(c.isdigit() for c in word)
        neighbour = joint_org = 0.0
        titled = False
        for j in (i - 1, i + 1):
            if not 0 <= j < len(parts):
                continue
            left, right = parts[min(i, j)], parts[max(i, j)]
            if text[left.end() : right.start()] not in _GAPS:
                continue
            neighbour = max(neighbour, peak[j])
            joint_org = max(joint_org, min(tags[i, 7], tags[j, 7]))
            titled = titled or (word.istitle() and parts[j].group().istitle())
        shape.append(
            [
                titled,
                np.log1p(100 * joint_org),
                neighbour * peak[i],
                word.islower(),
                size <= 2,
                size == 1,
                digits >= 6,
                0 < digits < size,
                digits >= 5 and "-" in word,
                digits > 0 and word.isupper(),
                size >= 3 and not digits and person[i] > 0.5,
                size == 1 and neighbour > 0.5,
            ]
        )
    return np.column_stack([*columns, np.asarray(shape, dtype=float)]), kinds


def _spans(text: str, parts: list[re.Match[str]], scores: Array) -> Iterable[Finding]:
    import numpy as np

    x, kinds = _features(text, parts, scores)
    probability = 1 / (1 + np.exp(-(x @ _WEIGHTS)))
    # Keep strong direct evidence from either view, including one-word names.
    human = scores[:, :2].max(axis=1)
    firm = np.maximum(scores[:, 2 + 7], scores[:, 15 + 7])
    keep = (probability >= 0.32) | (human >= 0.55) | ((firm >= 0.65) & (probability >= 0.12))
    for i in range(1, len(parts)):
        first, second = parts[i - 1], parts[i]
        if text[first.end() : second.start()] not in _GAPS:
            continue
        pair = slice(i - 1, i + 1)
        if not all(kind in ("PERSON", "ORG") for kind in kinds[pair]):
            continue
        # Use original probabilities so one accepted pair cannot promote a chain.
        titled = first.group().istitle() and second.group().istitle()
        if min(probability[pair]) >= 0.09 and (titled or max(probability[pair]) >= 0.32):
            keep[pair] = True

    # The firm tag sometimes extends backwards over the relationship in
    # "person at firm". Require distinct, selected entities on both sides.
    for i in range(1, len(parts) - 1):
        if (
            keep[i - 1]
            and keep[i + 1]
            and kinds[i - 1] == "PERSON"
            and kinds[i + 1] == "ORG"
            and parts[i].group().casefold() in {"at", "from", "with", "for"}
            and text[parts[i - 1].end() : parts[i].start()] == " "
            and text[parts[i].end() : parts[i + 1].start()] == " "
        ):
            keep[i] = False

    pending: Finding | None = None
    for part, selected, label in zip(parts, keep, kinds, strict=True):
        if not selected:
            continue
        kind = str(label)
        start, end = part.span()
        if pending:
            gap = text[pending.end : start]
            join = gap in _GAPS or (kind not in ("PERSON", "ORG") and gap in {"@", ",", ":", "/"})
            if (
                pending.kind == kind
                and join
                and not (gap == ". " and pending.end - pending.start > 1)
            ):
                start = pending.start
            else:
                yield pending
        pending = Finding(start, end, kind, _RULE)
    if pending:
        yield pending


class RecordResolver:
    """Classify words both in their record and in the document. Pair with PatternResolver."""

    name = _RULE

    def __init__(self, model_dir: str | Path, *, threads: int = 2) -> None:
        if threads < 1:
            raise ValueError("threads must be positive")
        people = Path(model_dir) / "hm"
        pii = Path(model_dir) / "nml"
        try:
            self._people = _Tagger(
                _checked(
                    people / "tokenizer.json",
                    "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
                ),
                _checked(
                    people / "model.onnx",
                    "c98999ebc5fb586b5956fbbfbe5d19d9c70865d325ff9870b27fc895894c9307",
                ),
                512,
                2,
                threads,
            )
            self._pii = _Tagger(
                _checked(
                    pii / "tokenizer.json",
                    "547c77a3f8f9ef1373006affb044bc8d487868a11e3cd199e72e6ba2266969fa",
                ),
                _checked(
                    pii / "onnx" / "model_q4.onnx",
                    "1f5b371014423eb0c347d1eea68b5112483784b59f65ad91a9951648266e9ea1",
                ),
                256,
                27,
                threads,
            )
        except VaultResolverError:
            raise
        except ImportError:
            raise VaultResolverError("Install the optional record model dependencies") from None
        except Exception:
            raise VaultResolverError("Could not load local record models") from None

    def _scores(self, text: str, parts: list[re.Match[str]]) -> Array:
        import numpy as np

        # Two person scores, followed by 13 PII scores for each view. Allocate
        # per word, not per character. Tokenizers report original Python offsets.
        scores = np.zeros((len(parts), 2 + 2 * len(_KINDS)))
        ends = [p.end() for p in parts]

        def observe(offset: int, record: str, view: int) -> None:
            for tagger, col in ((self._people, view), (self._pii, 2 + view * len(_KINDS))):
                for start, end, label, confidence in tagger.predict(record):
                    i = bisect_right(ends, start + offset)
                    while i < len(parts) and parts[i].start() < end + offset:
                        scores[i, col + label] = max(scores[i, col + label], confidence)
                        i += 1

        observe(0, text, 0)
        for offset, record in _records(text):
            if offset == 0 and len(record) == len(text):
                # The entire document is one record. Reuse this call's observations.
                scores[:, 1] = scores[:, 0]
                scores[:, 15:] = scores[:, 2:15]
            elif _PART.search(record):
                observe(offset, record, 1)
        return scores

    def find(self, text: str) -> list[Finding]:
        parts = list(_PART.finditer(text))
        if not parts:
            return []
        try:
            findings = list(_spans(text, parts, self._scores(text, parts)))
            # Narrow additional shapes for case references and disputed amounts.
            findings.extend(Finding(*m.span(), "OTHERID", _RULE) for m in _REFERENCE.finditer(text))
            if _DISPUTE.search(text):
                findings.extend(_MONEY.find(text))
            # Long customer/vendor numbers can occur in rows far from the header.
            # Card details are already gated on a card mention by PatternResolver.
            has_ids = _IDS.search(text)
            for item in _STRICT.find(text):
                value = text[item.start : item.end]
                if item.kind == "CARDINFO" or (
                    has_ids
                    and item.kind == "NUMBER"
                    and sum(c.isdigit() for c in value) >= 5
                    and not_a_date_or_price(value)
                ):
                    findings.append(item)
            return sorted(findings, key=lambda f: f.start)
        except Exception:
            # Fail closed. Backend exceptions can contain the original input.
            raise VaultResolverError("Local record detection failed") from None

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
