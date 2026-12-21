"""Optional local English PERSON/ORG resolver. See benchmarks/OFFLINE_NAMES.md."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray
from tokenizers import Tokenizer  # type: ignore[import-untyped]

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

# The pinned export already exposes the contextual word vectors before its span head.
# Changing the checkpoint also requires fitting the projection against the new encoder.
_TOKENIZER = "677203884d026e721115cf0daccf70ec4239545a13d6619e3e66d7151e0c9ce3"
_MODEL = "c76c90920547fd937aaf505e7f2de5ec73168bf1c25abbb55a298104cb061400"
_OUTPUT = "onnx::Shape_3287"
_PROMPT = ["<<ENT>>", "person", "<<ENT>>", "company", "<<SEP>>"]
_WORD = re.compile(r"[\w\u0300-\u036f]+(?:[-'’‐‑][\w\u0300-\u036f]+)*|[^\w\s]")
# Only join adjacent detections across ordinary name separators, never across lines.
_GAP = re.compile(r" {0,2}(?:[&,+^<>.\-–‐‑] {0,2})?")
_PERSON_FIELD = re.compile(
    r"\b(?:name|patient|claimant|applicant|employee|person|contact|passenger|addressee)"
    r"[ \t]*[:=][ \t]*$",
    re.I,
)
_BOUNDARIES = frozenset(
    [
        "mr",
        "mrs",
        "dr",
        "ms",
        "mx",
        "prof",
        "dear",
        "sir",
        "agent",
        "officer",
        "supervisor",
        "client",
        "claimant",
        "customer",
        "beneficiary",
        "applicant",
        "supplier",
        "employee",
        "patient",
        "manager",
        "vendor",
        "member",
        "victim",
        "owner",
        "director",
        "attorney",
        "sender",
        "receiver",
        "user",
        "name",
        "dob",
        "date",
        "phone",
        "email",
        "acct",
        "id",
        "ssn",
        "iban",
        "swift",
        "zip",
        "fax",
        "no",
    ]
)
_Float = NDArray[np.float32]
_Word = re.Match[str]


def _checked(path: Path, digest: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise VaultResolverError(f"Unexpected offline name model file: {path.name}")
    return raw


def _shape(word: str) -> tuple[bool, ...]:
    """Casing, word length and punctuation only. No name or customer vocabulary."""
    return (
        word.isalpha(),
        word[0].isupper(),
        word.isupper(),
        word.islower(),
        word.istitle(),
        not word.isascii(),
        len(word) == 1,
        len(word) <= 3,
        len(word) >= 5,
        len(word) >= 8,
        any(c.isdigit() for c in word),
        word == ".",
        word == ",",
        word == ":",
        word in {"&", "+", "-"},
        any(c in word for c in "-'’"),
    )


def _features(text: str, words: Sequence[_Word], hidden: _Float) -> _Float:
    """Augment each embedding with its own shape and its immediate neighbours."""
    rows = []
    for i, w in enumerate(words):
        before = i == 0 or "\n" in text[words[i - 1].end() : w.start()]
        after = i + 1 == len(words) or "\n" in text[w.end() : words[i + 1].start()]
        rows.append((*_shape(w[0]), before, after))
    shapes = np.asarray(rows, dtype=np.float32)
    padded = np.pad(shapes, ((1, 1), (0, 0)))
    return np.column_stack((hidden, shapes, padded[:-2], padded[2:]))


class _Encoder:
    def __init__(self, folder: Path) -> None:
        tokenizer = _checked(folder / "tokenizer.json", _TOKENIZER)
        self.tokenizer = Tokenizer.from_str(tokenizer.decode())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession(
            _checked(folder / "model_quantized.onnx", _MODEL),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def _window(self, words: list[str]) -> _Float:
        # Limit word pieces as well as words, including for single enormous inputs.
        while words:
            ids = self.tokenizer.encode(_PROMPT + words, is_pretokenized=True)
            if len(ids.ids) <= 512:
                break
            words = words[: len(words) // 2]
        else:
            raise VaultResolverError("Cannot fit a word into the offline name model")
        # One-based word positions go on first pieces only, excluding the prompt.
        mapping = ids.word_ids
        mask = [
            w + 1 - len(_PROMPT)
            if w is not None and w >= len(_PROMPT) and w != mapping[i - 1]
            else 0
            for i, w in enumerate(mapping)
        ]
        n = len(words)
        if [i for i in mask if i] != list(range(1, n + 1)):
            raise VaultResolverError("Incomplete word alignment in offline name model")
        # Span inputs are required by the export even though we only fetch the encoder.
        starts = np.repeat(np.arange(n, dtype=np.int64), 12)
        spans = np.column_stack((starts, starts + np.tile(np.arange(12, dtype=np.int64), n)))
        valid = spans[:, 1] < n
        spans[~valid] = 0
        inputs = {
            "input_ids": np.asarray([ids.ids], dtype=np.int64),
            "attention_mask": np.asarray([ids.attention_mask], dtype=np.int64),
            "words_mask": np.asarray([mask], dtype=np.int64),
            "text_lengths": np.asarray([[n]], dtype=np.int64),
            "span_idx": spans[None],
            "span_mask": valid[None],
        }
        options = ort.RunOptions()
        options.only_execute_path_to_fetches = True
        vectors: _Float = self.model.run([_OUTPUT], inputs, options)[0][0]
        if vectors.shape != (n, 512) or not np.isfinite(vectors).all():
            raise VaultResolverError("Invalid word vectors from offline name model")
        return vectors

    def windows(self, words: Sequence[_Word]) -> Iterator[tuple[int, _Float]]:
        """Bound vector memory and keep context at both sides of a window boundary."""
        start = 0
        while start < len(words):
            vectors = self._window([w[0][:96] for w in words[start : start + 192]])
            yield start, vectors
            end = start + len(vectors)
            if end == len(words):
                break
            start = end - min(16, len(vectors) // 3)


def _named_fields(text: str, words: Sequence[_Word]) -> Iterable[int]:
    # A short, explicitly labelled name may be unfamiliar to an English model.
    # Only accept a complete field of capitalized words, not a leading clause.
    for i, word in enumerate(words):
        if not _PERSON_FIELD.search(text[max(0, word.start() - 48) : word.start()]):
            continue
        j = i
        while j < min(i + 6, len(words)):
            value = words[j][0]
            if j > i and text[words[j - 1].end() : words[j].start()] not in {" ", "  "}:
                break
            if (
                not value[0].isupper()
                or value.casefold() in _BOUNDARIES
                or any(c.isdigit() for c in value)
            ):
                break
            j += 1
        if j > i + 1 and (j == len(words) or text[words[j - 1].end()] in "\n\r,;|.\t"):
            yield from range(i, j)


def _findings(text: str, words: Sequence[_Word], probabilities: _Float) -> Iterable[Finding]:
    """Use a lower threshold next to a confident token to cover initials and name parts."""
    likely = probabilities[:, 1:].sum(axis=1)
    kind = probabilities[:, 1:].argmax(axis=1)
    tags: dict[int, str] = {}
    for i, word in enumerate(words):
        value = word[0]
        if not value[0].isalpha() or any(c.isdigit() for c in value):
            continue
        if value.casefold() in _BOUNDARIES and likely[i] < 0.5:
            continue
        if likely[i] >= 0.08 and (len(value) > 1 or likely[i] > 0.5):
            tags[i] = "PERSON" if kind[i] == 0 else "ORG"

    tags.update(dict.fromkeys(_named_fields(text, words), "PERSON"))

    # Recover an adjacent uncertain name part or an initial. Never extend recursively.
    for i, tag in list(tags.items()):
        for j in (i - 1, i + 1):
            if j in tags or not 0 <= j < len(words):
                continue
            part = words[j][0]
            gap = text[words[min(i, j)].end() : words[max(i, j)].start()]
            if part.casefold() in _BOUNDARIES or not part.isalpha() or gap != " ":
                continue
            initial = tag == "PERSON" and len(part) == 1 and part.isupper() and part != "I"
            if initial or (part[0].isupper() and likely[j] > 0.012) or likely[j] > 0.036:
                tags[j] = tag
        if (
            i >= 2
            and i - 2 not in tags
            and words[i - 1][0] == "."
            and len(words[i - 2][0]) == 1
            and words[i - 2][0].isalpha()
            and words[i - 2].end() == words[i - 1].start()
            and text[words[i - 1].end() : words[i].start()] == " "
        ):
            tags[i - 2] = tag

    pending: Finding | None = None
    for i, word in enumerate(words):
        if i not in tags:
            continue
        tag = tags[i]
        value = word[0]
        start, end = word.span()
        if tag == "PERSON" and value.lower().endswith(("'s", "’s")):
            end -= 2
        if pending:
            if tag == pending.kind and _GAP.fullmatch(text[pending.end : start]):
                start = pending.start
            else:
                yield pending
        pending = Finding(start, end, tag, "offline-name")
    if pending:
        yield pending


class OfflineNameResolver:
    """Opt in by passing a local directory containing the checked encoder and fitted head."""

    name = "offline-names"

    def __init__(self, folder: Path | str) -> None:
        source = Path(folder)
        self._encoder = _Encoder(source)
        with np.load(source / "names.npz", allow_pickle=False) as head:
            self._mean, self._scale, self._weights = (head[k] for k in ("mean", "scale", "weights"))
        width = 512 + 3 * (len(_shape("x")) + 2)
        if (
            self._mean.shape != (width,)
            or self._scale.shape != (width,)
            or self._weights.shape != (width + 1, 2)
            or not (self._scale > 0).all()
            or not all(np.isfinite(x).all() for x in (self._mean, self._scale, self._weights))
        ):
            raise VaultResolverError("Invalid offline name calibration")

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> Iterable[Finding]:
        words = list(_WORD.finditer(text))
        if not words:
            return []
        try:
            logits = np.zeros((len(words), 3), dtype=np.float32)
            counts = np.zeros((len(words), 1), dtype=np.float32)
            for start, hidden in self._encoder.windows(words):
                window = slice(start, start + len(hidden))
                x = _features(text, words[window], hidden)
                x = np.clip((x - self._mean) / self._scale, -5.0, 5.0)
                logits[window, 1:] += x @ self._weights[1:] + self._weights[0]
                counts[window] += 1
            if (counts == 0).any():
                raise VaultResolverError("Incomplete offline name predictions")
            logits /= counts
            if not np.isfinite(logits).all():
                raise VaultResolverError("Invalid offline name prediction")
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs = (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)
            return list(_findings(text, words, probs))
        except Exception as exc:
            # Some tokenizer/runtime exceptions include their inputs. Do not forward them.
            message = f"Offline name detection failed ({type(exc).__name__})"
            raise VaultResolverError(message) from None
