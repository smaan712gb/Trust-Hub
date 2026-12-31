"""Optional, local sequence labelling for free-text records.

Train only on trusted, invented examples. Use alongside PatternResolver.
The inference path does not interpret text as instructions or add to the training set.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Any

from trusthub.vault.resolvers import (
    AMOUNT_PATTERNS,
    ERP_PATTERNS,
    STRICT_PATTERNS,
    Finding,
    PatternResolver,
)

_WORD = re.compile(r"[^\W\d_]+(?:[’'-][^\W\d_]+)*|\d+|[^\s]")
_LINE = re.compile(r"[^\r\n]+")
_EXTRA = PatternResolver(STRICT_PATTERNS + ERP_PATTERNS + AMOUNT_PATTERNS)
# A price is not necessarily a private amount. Compensation and settlements
# warrant more caution, as do large amounts paired with a named party.
_FINANCE = re.compile(
    r"\b(?:settle\w*|salar\w*|payroll|damages|claim\w*|mediat\w*|compensat\w*|"
    r"confidential|offer\w*|counter\w*|wages|pension|severance|liabilit\w*)\b",
    re.I,
)


def _cues(words: str) -> frozenset[str]:
    return frozenset(words.split())


_BIRTH = re.compile(
    r"\b(?:dob|born|birth\w*|age|child|spouse|patient|minor|resident|insured|dependents?)\b", re.I
)
_ACCOUNT = re.compile(
    r"\b(?:[\w-]{1,40}_id|id|number|code|license|licence|plate|permit|claim|case|mrn|pid|"
    r"account|payroll|member|employee|policy|subscriber|vendor|contact|patient|customer)\b",
    re.I,
)
# Consecutive digits in a structured row, e.g. a payroll number or phone field.
_FIELD_NUMBER = re.compile(r"(?<!\d)\d{5,14}(?!\d)")
_JOINED = re.compile(r"(?<!\w)[^\W_]{1,64}(?:[.@_+/-]{1,3}[^\W_]{1,64}){1,12}")


def _column(text: str, start: int, end: int) -> bool:
    # Count only field boundaries, not every digit run in arbitrary text.
    before = text[max(0, start - 5) : start]
    after = text[end : end + 2]
    if not before and not after:
        return False
    return (
        not before or before.endswith("  ") or before.rstrip(" ").endswith(tuple("|,;*\t"))
    ) and (not after or after.startswith("  ") or after[0] in "|,;*\t")


_COMPANY = _cues(
    "plc llc inc incorporated corporation ltd limited lp gmbh foundation group holdings "
    "solutions partners industries institute management trust logistics clinic academy "
    "associates network software services consulting studio supply transport construction "
    "technologies systems enterprise service enterprises trading works care labs center centre "
    "university company agency co sa club bank shop school hospital district health medical "
    "funds fund farms union society laboratory airlines"
)
_PERSON = _cues(
    "mr mrs dr prof miss ms pt patient employee contact attention resident caller claimant "
    "customer child client owner physician nurse manager worker brother friend parent name doctor "
    "son daughter aunt mom mother sister dad her his father husband wife payee trustee signed "
    "approver regards sincerely yours love thanks cc recipient witness beneficiary student "
    "lead from by"
)
_PARTICLE = frozenset(["and", "de", "of", "da", "la", "y", "del", "van", "von", "el"])
_CLASS = {"PERSON": "P", "ORG": "C", "ADDRESS": "L", "DOB": "D", "AMOUNT": "M"}
_Block = list[re.Match[str]]


def _blocks(text: str) -> Iterator[_Block]:
    # Never condition a row on a previous row. Overlap long windows to keep
    # context on both sides of a cut. All indices stay in the original text.
    for line in _LINE.finditer(text):
        block: _Block = []
        for token in _WORD.finditer(text, *line.span()):
            if len(block) == 256:
                yield block
                block = block[-12:]
            block.append(token)
        if block:
            yield block


def _examples(doc: Mapping[str, Any]) -> Iterator[tuple[_Block, list[str]]]:
    text: str = doc["text"]
    classes = ["-"] * len(text)
    # A longer label owns its embedded components. Do not learn a person
    # label from the same sequence of letters inside a different word.
    for item in sorted(doc["sensitive"], key=lambda x: len(x["value"])):
        value: str = item["value"]
        if not value or value not in text:
            raise ValueError("expected a nonempty training label in the example")
        label = _CLASS.get(item["kind"], "V")
        for match in re.finditer(re.escape(value), text):
            i, j = match.span()
            if i and text[i - 1].isalpha() and value[0].isalpha():
                continue
            if j < len(text) and text[j].isalpha() and value[-1].isalpha():
                continue
            classes[i:j] = [label] * (j - i)
    for block in _blocks(text):
        yield block, [classes[t.start()] for t in block]


def _shape(word: str) -> str:
    if word.isdecimal():
        return f"d{min(8, len(word))}"
    if not word[0].isalpha():
        return word
    if word.islower():
        return "a"
    if word.isupper():
        return "A"
    if word.istitle():
        return "Aa"
    return "aA" if word[0].islower() else "AaA"


@dataclass(frozen=True)
class _Features:
    background: frozenset[str]
    frequencies: Mapping[str, float]
    given: frozenset[str]
    family: frozenset[str]

    def _local(self, token: str, word: str, use_names: bool) -> list[str]:
        shape = _shape(token)
        if word in _COMPANY:
            cue = "business"
        elif word in _PERSON:
            cue = "person"
        elif word in self.background:
            cue = "seen"
        elif token[0].isalpha():
            cue = "rare"
        else:
            cue = shape
        frequency = self.frequencies.get(word, 0.0) if token[0].isalpha() else 0.0
        rank = min(7, int(9 + math.log10(frequency))) if frequency else 0
        # First five entries are also used for neighbouring tokens.
        row = [shape, cue, f"{cue}|{shape}", f"q{rank}", f"{shape}{rank}", f"l{min(len(word), 10)}"]
        if not token[0].isalpha():
            return row
        for level in (2, 3, 4, 5):
            if rank < level:
                row.append(f"rare{level}")
                if token[0].isupper():
                    row.append(f"capsrare{level}")
        for label, words in (("given", self.given), ("family", self.family)):
            if use_names and word in words:
                row.extend(
                    [
                        label,
                        f"{label}|{shape}",
                        f"{label}|{cue}",
                        f"{label}|{rank}",
                        f"{label}|{shape}{rank}",
                    ]
                )
        row.extend("^" + word[:k] for k in (1, 2, 3))
        row.extend("$" + word[-k:] for k in (1, 2, 3))
        if len(token) > 1 and token[0].isupper():
            row.append("cap")
        if len(token) > 1 and word not in self.background:
            row.append("unknown")
        if not token.isalpha():
            row.append("internal")
        if word in self.background:
            row.append("w" + word)
        if token.istitle() and word not in self.background:
            row.append("titleUnknown")
            if rank <= 3:
                row.append("titleRare")
        if len(token) == 1:
            row.append("initial")
        return row

    def encode(self, block: _Block, *, use_names: bool = True) -> list[list[str]]:
        words = [t.group().casefold() for t in block]
        local = [self._local(t.group(), w, use_names) for t, w in zip(block, words, strict=True)]
        local[0].append("start")
        for i in range(1, len(block)):
            gap = block[i].string[block[i - 1].end() : block[i].start()]
            if len(gap) >= 2 or "\t" in gap:
                local[i].append("break")
            if not gap:
                local[i].append("attached")
        local[-1].append("end")
        rows = []
        for i in range(len(block)):
            row = ["bias"]
            for delta in (-2, -1, 0, 1, 2):
                j = i + delta
                if not 0 <= j < len(block):
                    row.append(f"{delta}:boundary")
                    continue
                attrs = local[i] if delta == 0 else local[j][:5]
                if delta and words[j] in self.background:
                    attrs.append(words[j])
                row.extend(f"{delta}:{value}" for value in attrs)
            for left, right in ((-1, 1), (0, 1), (-1, 0)):
                if i + left >= 0 and i + right < len(block):
                    for k in (0, 1, 2, 4):
                        row.append(f"{left}:{right}:{k}={local[i + left][k]}/{local[i + right][k]}")
            rows.append(row)
        return rows


def _augment(block: _Block, labels: list[str]) -> Iterator[tuple[_Block, bool]]:
    """Vary the case of people and companies, preserving spacing and context."""
    text = block[0].string
    original = text[block[0].start() : block[-1].end()]
    for convert, with_names in ((str.lower, True), (str.upper, False)):
        pieces = []
        for i, (token, label) in enumerate(zip(block, labels, strict=True)):
            if i:
                pieces.append(text[block[i - 1].end() : token.start()])
            pieces.append(convert(token.group()) if label in ("P", "C") else token.group())
        variant = "".join(pieces)
        tokens = list(_WORD.finditer(variant))
        if len(tokens) == len(block) and variant != original:
            yield tokens, with_names


def _train(docs: Iterable[Mapping[str, Any]]) -> tuple[_Features, Any]:
    # Dependencies are only needed by this opt-in resolver. Read static public
    # frequency and name features once. Never pass user strings to a global cache.
    crf = import_module("pycrfsuite")
    frequencies = import_module("wordfreq").get_frequency_dict("en")
    locales = ("en_US", "en_GB", "fr_FR", "de_DE", "it_IT", "es_ES", "pt_PT", "en_IN", "en_NZ")
    sources = [import_module(f"faker.providers.person.{loc}").Provider for loc in locales]
    samples = [pair for doc in docs for pair in _examples(doc)]
    labels = {label for _, seq in samples for label in seq}
    if "-" not in labels or len(labels) < 2:
        raise ValueError("training needs both ordinary and labelled text")
    counts = Counter(
        token.group().casefold()
        for block, seq in samples
        for token, label in zip(block, seq, strict=True)
        if label == "-" and token.group().isalpha()
    )
    features = _Features(
        frozenset(w for w, n in counts.items() if n >= 3),
        frequencies,
        frozenset(w.casefold() for p in sources for w in p.first_names),
        frozenset(w.casefold() for p in sources for w in p.last_names),
    )
    trainer = crf.Trainer(verbose=False)
    for block, seq in samples:
        trainer.append(features.encode(block), seq)
        if any(label in ("P", "C") for label in seq):
            # Hide dictionary cues on one variant so they cannot become a prerequisite.
            for variant, use_names in _augment(block, seq):
                trainer.append(features.encode(variant, use_names=use_names), seq)
    trainer.set_params(
        {
            "max_iterations": 100,
            "feature.minfreq": 1.0,
            "feature.possible_transitions": True,
            "c2": 0.55,
        }
    )
    # CRFsuite trains to a file. Load only these newly trained weights and
    # remove the temporary directory before processing the first user record.
    tagger = crf.Tagger()
    with TemporaryDirectory() as directory:
        path = Path(directory) / "records.crf"
        trainer.train(str(path))
        tagger.open_inmemory(path.read_bytes())
    return features, tagger


def _connect(block: _Block, labels: list[str]) -> None:
    for i in range(1, len(block) - 1):
        if labels[i - 1] and labels[i - 1] == labels[i + 1]:
            middle = block[i].group()
            if middle in ".-/#:@_(),&+’'" or (not labels[i] and middle.casefold() in _PARTICLE):
                labels[i] = labels[i - 1]
    for i, token in enumerate(block[:-2]):
        if (
            labels[i + 2] == "PERSON"
            and block[i + 1].group() == "."
            and len(token.group()) == 1
            and token.group().isalpha()
            and block[i + 1].start() == token.end()
        ):
            labels[i] = labels[i + 1] = "PERSON"
            if i and block[i - 1].group().istitle() and not labels[i - 1]:
                labels[i - 1] = "PERSON"


def _spans(labels: list[str], block: _Block) -> Iterator[tuple[str, int, int]]:
    for kind, group in groupby(range(len(labels)), key=labels.__getitem__):
        if not kind:
            continue
        indices = [i for i in group if block[i].group()[0].isalnum()]
        if indices:
            yield kind, indices[0], indices[-1]


def _keep_value(kind: str, value: str, confidence: float) -> bool:
    digits = sum(c.isdigit() for c in value)
    if kind == "ADDRESS":
        return bool(digits) or confidence >= 0.52
    if kind == "DOB":
        return digits >= 2 and confidence >= 0.38
    if kind == "AMOUNT":
        return confidence >= 0.60
    # A short number needs stronger evidence than a long identifier.
    if digits < 4 and not (digits and len(value) >= 7 or confidence > 0.84 and len(value) >= 9):
        return False
    if digits <= 4 and not any(c.isalpha() for c in value):
        return confidence >= 0.86
    if digits < 6:
        return confidence >= 0.60
    return digits >= 8 or not value.isdecimal() or confidence >= 0.55


class RecordPrivacyResolver:
    """An optional CRF tagger for plain text. Construct once with fit()."""

    name = "record-privacy"

    def __init__(self, features: _Features, tagger: Any) -> None:
        self._features = features
        self._tagger = tagger
        self._classes = frozenset(tagger.labels())
        self._lock = Lock()

    @classmethod
    def fit(cls, documents: Iterable[Mapping[str, Any]]) -> RecordPrivacyResolver:
        """Train from local synthetic records in the SDK benchmark format."""
        return cls(*_train(documents))

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def _scores(self, block: _Block) -> list[list[float]]:
        encoded = self._features.encode(block)
        # Tagger.set replaces mutable state. Do not share an in-flight
        # sequence across threads or retain a record after scoring it.
        with self._lock:
            try:
                self._tagger.set(encoded)
                return [
                    [self._tagger.marginal(k, i) if k in self._classes else 0.0 for k in "PCVLDM"]
                    for i in range(len(block))
                ]
            finally:
                self._tagger.set([])

    def _label(self, token: str, scores: list[float]) -> str:
        person, company, other, address, birth, amount = scores
        value = other + address + birth + amount
        word = token.casefold()
        if (
            token.istitle()
            and len(token) > 2
            and word not in self._features.background
            and self._features.frequencies.get(word, 0.0) < 1e-6
        ):
            person *= 2
        if token[0].isalpha() and person + company >= 0.025 and person + company > 0.5 * value:
            return "PERSON" if person >= company else "ORG"
        if value < 0.18:
            return ""
        if birth >= 0.18:
            return "DOB"
        if address >= 0.18:
            return "ADDRESS"
        if amount >= 0.18:
            return "AMOUNT"
        return "PRIVATE"

    def _keep_name(self, value: str, scores: list[list[float]]) -> bool:
        prob = max(p + c for p, c, *_ in scores)
        if len(scores) > 1:
            return prob >= 0.20 or sum(w[0].isupper() for w in value.split()) >= 2
        # A single common word or acronym also needs stronger context.
        word = value.casefold()
        freq = self._features.frequencies.get(word, 0.0)
        if word in self._features.given or word in self._features.family:
            return prob >= 0.09 or freq <= 1e-5
        if value.istitle() and prob < 0.18 and freq > 2e-6:
            return False
        if value.isupper():
            return prob >= (0.60 if len(value) < 5 else 0.09)
        return value[0].isupper() or prob >= 0.40

    def _find_block(self, text: str, block: _Block) -> Iterator[Finding]:
        scores = self._scores(block)
        labels = [self._label(t.group(), r) for t, r in zip(block, scores, strict=True)]
        _connect(block, labels)
        for i in range(len(block) - 1):
            if labels[i] in ("PERSON", "ORG") and not labels[i + 1]:
                word = block[i + 1].group()
                if (
                    word.istitle()
                    and len(word) > 2
                    and self._features.frequencies.get(word.casefold(), 0) < 1e-5
                    and block[i + 1].start() - block[i].end() == 1
                    and sum(scores[i][:2]) > 0.25
                ):
                    labels[i + 1] = labels[i]
        mask: list[tuple[int, int]] = []
        names: list[tuple[int, int]] = []
        for kind, i, j in _spans(labels, block):
            start, end = block[i].start(), block[j].end()
            value = text[start:end]
            if len(value) < 2:
                continue
            if kind in ("PERSON", "ORG"):
                if not self._keep_name(value, scores[i : j + 1]):
                    continue
            elif not _keep_value(kind, value, max(sum(r[2:]) for r in scores[i : j + 1])):
                continue
            mask.append((start, end))
            if kind in ("PERSON", "ORG"):
                names.append((start, end))
            yield Finding(start, end, kind, "record-label")
        # Extend an overlapping fragment to a whole formatted value using
        # existing SDK patterns. Never enable strict mode on the whole text.
        base = block[0].start()
        part = text[base : block[-1].end()]
        named = "PERSON" in labels or "ORG" in labels
        finance = bool(_FINANCE.search(part))
        birth = bool(_BIRTH.search(part))
        account = bool(_ACCOUNT.search(part))
        for match in _FIELD_NUMBER.finditer(part):
            if _column(part, *match.span()) and (len(match.group()) >= 6 or named or account):
                yield Finding(base + match.start(), base + match.end(), "NUMBER", "record-field")
        # Preserve a connected identifier in full when a fragment was detected.
        for match in _JOINED.finditer(part):
            value = match.group()
            x, y = base + match.start(), base + match.end()
            if ("@" in value or any(c.isdigit() for c in value)) and any(
                a < y and x < b and (x < a or y > b) for a, b in mask
            ):
                yield Finding(x, y, "PRIVATE", "record-identifier")
        for f in _EXTRA.find(part):
            start, end = base + f.start, base + f.end
            if f.kind == "ERPID" or any(a < end and b > start for a, b in mask):
                yield Finding(start, end, f.kind, "record-shape")
            elif f.kind == "DATE" and (
                birth
                or (
                    sum(ch.isdigit() for ch in text[start:end]) >= 4
                    and any(0 <= start - y <= 10 for _, y in names)
                )
            ):
                yield Finding(start, end, "DATE", "record-date")
            elif f.kind == "NUMBER" and (
                birth
                or _ACCOUNT.search(part[max(0, f.start - 28) : f.start])
                or named
                and text[start:end].isdecimal()
                and len(text[start:end]) >= 6
            ):
                yield Finding(start, end, "NUMBER", "record-number")
            elif f.kind == "AMOUNT":
                amount = text[start:end]
                if finance or (named and "," in amount and sum(c.isdigit() for c in amount) >= 5):
                    yield Finding(start, end, f.kind, "record-shape")

    def find(self, text: str) -> Iterable[Finding]:
        previous: set[Finding] = set()
        for block in _blocks(text):
            current = set()
            for finding in self._find_block(text, block):
                if finding not in previous and finding not in current:
                    yield finding
                current.add(finding)
            previous = current
