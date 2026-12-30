"""Optional CPU name resolver for short English business documents.

The caller supplies two local files. No client, model download or directory of names.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

# tinylens/pii-detection-small, revision 7628024ea46af27f06306d947b8dedde3774b5a7.
_FILES = {
    "tokenizer.json": "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
    "onnx/model_quantized.onnx": "3e79aae5b09261f3508a938e43792ea47d0826004fe4bd8a8ac4ed31dca38b66",
}
_WORD = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")
_NEIGHBOR = re.compile(r"(?:[ \t]|[ \t]{0,2}[-'’.,&^][ \t]{0,2})")


def _terms(text: str) -> frozenset[str]:
    return frozenset(text.split())


_STOP = _terms(
    "a about all am an and april are as at august be been by can december did do does "
    "february for friday from get had has have he her here hers hi his how if in into "
    "is it its january july june march may me monday my no not november now october "
    "of on or our out saturday september she sunday that the their them then there "
    "they this thursday to tuesday us was we wednesday were what when where who will "
    "with would you your"
)
_CUES = _terms(
    "brother called caller child claimant client customer dad daughter dear dr employee "
    "father hello hey hi husband its judge miss mom mother mr mrs ms name named nurse "
    "officer owner partner patient recipient regarding signed sister son speaking "
    "tenant vendor wife witness"
)
_FIELDS = _CUES | _terms(
    "account acct address agency agent amount assistant bank beneficiary billing birth "
    "card case city claim code company contact date department dob due email fax file "
    "first home iban id information invoice last mobile name note notes number office "
    "order pay payment phone pin ref reference request service ssn state status street "
    "support tax total transfer zip"
)
_VERB = _terms(
    "approved asked called confirmed filed gave lives notified phoned replied reported "
    "requested said says sent signed stated states transferred wants works wrote"
)
_TAIL = _terms(
    "associates clinic co corp corporation enterprises gmbh group holdings inc incorporated "
    "limited llc llp ltd partners plc sa services solutions trust"
)
# A capitalized instruction next to a name is not evidence of a longer name.
_LABELS = (
    _FIELDS
    | _STOP
    | _terms(
        "ask assign attention call cc confirm copy deliver discuss find forward inform invite "
        "message notify please reach remind reply review send sign speak tell text thank thanks "
        "today tomorrow update verify yesterday"
    )
)

# Coefficients of a regularized word classifier. See benchmarks/calibrated_names.py
# for the complete fit on practice sets A, B and C. No name strings go into this vector.
_WEIGHTS = (
    -1.7609205,
    2.2196744,
    0.5629397,
    1.0406369,
    -0.4214364,
    0.1303543,
    0.9937060,
    1.1784064,
    -0.7555854,
    -1.1867939,
    0.5470808,
    -0.8169611,
    0.8177780,
    2.1419846,
    2.0642168,
    0.1526541,
    1.3414160,
    1.0050762,
    -1.9039026,
    0.7576254,
)


@dataclass(frozen=True)
class _Word:
    value: str
    start: int
    end: int
    person: float
    company: float
    mean: float
    pieces: int


_Piece = tuple[int, int, float, float]


def _words(text: str, pieces: Sequence[_Piece]) -> Iterator[_Word]:
    """Put scores back on the original spelling, including hyphens and apostrophes."""
    index = 0
    for match in _WORD.finditer(text):
        a, b = match.span()
        while index < len(pieces) and pieces[index][1] <= a:
            index += 1
        end = index
        while end < len(pieces) and pieces[end][0] < b:
            end += 1
        group = pieces[index:end]
        if group:
            person = max(p for _, _, p, _ in group)
            company = max(q for _, _, _, q in group)
            mean = sum(p + q for _, _, p, q in group) / len(group)
            yield _Word(match.group(), a, b, person, company, mean, len(group))


def _capital(word: _Word | None, gap: str) -> bool:
    return bool(
        word
        and _NEIGHBOR.fullmatch(gap)
        and word.value[0].isupper()
        and word.value.casefold() not in _STOP
    )


def _features(text: str, words: Sequence[_Word], i: int) -> tuple[float, ...]:
    """The encoder is uncased. Supply case, layout and context from the original string."""
    w = words[i]
    left = words[i - 1] if i else None
    right = words[i + 1] if i + 1 < len(words) else None
    before = text[left.end if left else 0 : w.start]
    after = text[w.end : right.start if right else len(text)]
    prev = left.value.casefold() if left and len(before) <= 3 else ""
    following = right.value.casefold() if right and len(after) <= 3 else ""
    lead = prev in _CUES or (
        i >= 2
        and words[i - 2].value.casefold() in _CUES
        and prev in {"is", "was", "by", "to", "for", "of", "as", "and"}
    )
    value = w.value
    lower = value.casefold()
    caps = value.isupper()
    title = value[0].isupper() and not caps
    capital = _capital(left, before) or _capital(right, after)
    first = i == 0 or any(c in before for c in ".!?\n")
    digit = (w.start > 0 and text[w.start - 1].isdigit()) or text[w.end : w.end + 1].isdigit()
    quoted = before.endswith(("(", '"', "“", "'", "[")) or after.startswith(
        (")", '"', "”", "]", ",")
    )
    prob = max(0.0, min(1.0, w.mean))
    evidence = math.log((prob + 1e-5) / (1.00001 - prob)) / 4
    return (
        1,
        evidence,
        title,
        title and not first,
        caps,
        min(w.pieces - 1, 3),
        len(value) == 1,
        len(value) == 1 and after.startswith("."),
        lower in _STOP,
        digit,
        lead,
        following in _VERB,
        lower in _TAIL,
        title and capital,
        caps and capital,
        title and quoted,
        any(c in before + after for c in "|;^"),
        after.startswith(":"),
        lower in _FIELDS,
        title and w.pieces > 1,
    )


def _score(text: str, words: Sequence[_Word], i: int) -> float:
    logit = sum(x * w for x, w in zip(_features(text, words, i), _WEIGHTS, strict=True))
    return 1.0 / (1.0 + math.exp(-logit))


def _linked(left: _Word, gap: str) -> bool:
    return gap in {" ", " & ", "&", "-"} or (len(left.value) == 1 and gap == ". ")


def _selected(text: str, words: Sequence[_Word], scores: Sequence[float], i: int) -> bool:
    """Use stronger evidence for field names, acronyms and isolated initials."""
    w = words[i]
    v = w.value
    label = v.casefold() in _LABELS
    threshold = 0.16
    if label or (v.isupper() and 1 < len(v) < 5):
        threshold = 0.55
    if len(v) == 1 and text[w.end : w.end + 1] != ".":
        threshold = 0.45
    if not label and len(v) >= 3:
        if v.istitle() and (w.pieces > 1 or w.person > 0.005):
            threshold = 0.105
        if v.isupper() and any(c in text[max(0, w.start - 1) : w.end + 1] for c in "|^"):
            threshold = 0.16
    if scores[i] >= threshold:
        return True
    # One word of a name often gets a weak score. Only extend to a direct neighbor.
    for j in (i - 1, i + 1):
        if not 0 <= j < len(words) or scores[j] < 0.16:
            continue
        other = words[j].value
        if other.casefold() in _LABELS:
            continue
        left, right = words[min(i, j)], words[max(i, j)]
        gap = text[left.end : right.start]
        if gap != "^" and not _linked(left, gap):
            continue
        capitals = v[0].isupper() and other[0].isupper() and not label
        initials = len(v) == 1 or (len(other) == 1 and gap in {". ", "^"})
        if (capitals or initials) and scores[i] >= 0.16 / 7:
            return True
    return False


def _spans(text: str, words: Sequence[_Word]) -> Iterator[Finding]:
    """Join adjacent parts without consuming table delimiters, newlines or label colons."""
    scores = [_score(text, words, i) for i in range(len(words))]
    start = 0
    last: _Word | None = None
    person = company = 0.0
    for i, word in enumerate(words):
        if not _selected(text, words, scores, i):
            continue
        if last:
            gap = text[last.end : word.start].casefold()
            bridge = gap in {" de ", " la ", " van ", " von ", " da "} or (
                gap in {" and ", " of "} and word.company + company > 0.1
            )
            if not bridge and not _linked(last, gap):
                kind = "PERSON" if person >= company else "ORG"
                yield Finding(start, last.end, kind, "word-names")
                last = None
        if not last:
            start = word.start
            person = company = 0.0
        last = word
        person += word.person
        company += word.company
    if last:
        kind = "PERSON" if person >= company else "ORG"
        yield Finding(start, last.end, kind, "word-names")


def _checked(folder: Path, filename: str) -> bytes:
    data = (folder / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != _FILES[filename]:
        raise VaultResolverError(f"Unexpected local name model file: {filename}")
    return data


class CalibratedNameResolver:
    """Opt-in English PERSON and ORG spans. Use alongside the existing pattern resolver.

    Construct once with a local copy of the pinned TinyLens files. No documents, vocabulary
    of contacts or per-request state are retained by this resolver.
    """

    name = "word-names"

    def __init__(self, folder: Path) -> None:
        tokenizer = _checked(folder, "tokenizer.json")
        model = _checked(folder, "onnx/model_quantized.onnx")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_buffer(tokenizer)
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(max_length=512, stride=64)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def _pieces(self, text: str) -> list[_Piece]:
        import numpy as np

        encoded = self._tokenizer.encode(text)
        # Offsets in overflow windows are still relative to the original string.
        # Prefer the prediction farther from the edge for each overlapping piece.
        best: dict[tuple[int, int], tuple[int, float, float]] = {}
        for window in (encoded, *encoded.overflowing):
            ids = np.asarray([window.ids], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
            raw = self._session.run(["logits"], feed)[0]
            if raw.shape != (1, ids.size, 111) or not np.isfinite(raw).all():
                raise ValueError("Invalid result from local name classifier")
            logits = raw[0]
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            # B/I columns in the pinned config: first_name, last_name, company_name.
            people = probs[:, [49, 50, 63, 64]].sum(axis=1)
            companies = probs[:, [17, 18]].sum(axis=1)
            for i, (a, b) in enumerate(window.offsets):
                if (a, b) == (0, 0):
                    continue
                if not 0 <= a < b <= len(text):
                    raise ValueError("Invalid local name offsets")
                margin = min(i, ids.size - i - 1)
                if (a, b) not in best or best[a, b][0] < margin:
                    best[a, b] = margin, float(people[i]), float(companies[i])
        return [(a, b, p, q) for (a, b), (_, p, q) in sorted(best.items())]

    def _analyze(self, text: str) -> list[_Word]:
        return list(_words(text, self._pieces(text)))

    def find(self, text: str) -> Iterable[Finding]:
        if not text.strip():
            return []
        try:
            return list(_spans(text, self._analyze(text)))
        except Exception:
            # Third-party errors can include the input. Do not expose it or return a prefix.
            raise VaultResolverError("Local name detection failed") from None
