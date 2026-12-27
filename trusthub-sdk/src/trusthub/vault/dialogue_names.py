"""Opt-in detection of people and organizations from local model files.

The encoders disagree about word boundaries and capitalization. Project their
scores to the original character offsets first, then decide which adjacent
words form a name. The resolver does not build a name list or use previous documents.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding


@dataclass(frozen=True)
class _Spec:
    repo: str
    revision: str
    tokenizer_hash: str
    weights: str
    weights_hash: str
    person: tuple[int, ...]
    org: tuple[int, ...]


MODELS = {
    "finance": _Spec(
        "jkomyno/minilmv2-l6-h384-ner-en-it-q8",
        "61dd72a5cac8e8d3e2702b57cba8154a8720c2af",
        "7b62d797c95d1563d3467f48daad0eca3e150f2d587e7e687b557c9ef1b25473",
        "model_quantized.onnx",
        "d1fb8efd376b7026faeba43aa60b602d28902d3a99ca9bfa19bce1edcbded5a8",
        (5, 6),
        (3, 4),
    ),
    "uncased": _Spec(
        "onnx-community/bert-small-pii-detection-ONNX",
        "6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "model_int8.onnx",
        "40e94266f077c088d3dda3e12fe7be8faa1cae862c3e3fe84b799439c509095a",
        (29, 30),
        (25, 26),
    ),
    "privacy": _Spec(
        "sheltron-ai/privacy-filter-ettin-32m",
        "4a7b43147d2127e989d7e1a436becd605c98a417",
        "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
        "model_quantized.onnx",
        "94df68db240d5d5f8c892dca3451c9e72b13398a0ed1e224aaabbcd04b249e6e",
        (17, 18, 19, 20),
        (),
    ),
}


def _read(path: Path, digest: str) -> bytes:
    with path.open("rb") as f:
        buf = f.read(40_000_000)
    if hashlib.sha256(buf).hexdigest() != digest:
        raise VaultResolverError("Wrong local name model or tokenizer. Check the pinned files.")
    return buf


class _Encoder:
    """A bounded CPU session. No network client, remote code or model-hub import."""

    def __init__(self, path: Path, spec: _Spec) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.spec = spec
        self.tokenizer = Tokenizer.from_buffer(_read(path / "tokenizer.json", spec.tokenizer_hash))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=384, stride=64)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(
            _read(path / "onnx" / spec.weights, spec.weights_hash),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.keys = [field.name for field in self.session.get_inputs()]

    def spans(self, text: str) -> Iterable[tuple[int, int, float, float]]:
        import numpy as np

        first = self.tokenizer.encode(text)
        for block in (first, *first.overflowing):
            fields = {
                "input_ids": block.ids,
                "attention_mask": block.attention_mask,
                "token_type_ids": block.type_ids,
            }
            inputs = {k: np.asarray([fields[k]], dtype=np.int64) for k in self.keys}
            logits = self.session.run(["logits"], inputs)[0][0]
            if not np.isfinite(logits).all():
                raise VaultResolverError("The local name model returned non-finite scores.")
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            person = probs[:, self.spec.person].sum(axis=1)
            org = probs[:, self.spec.org].sum(axis=1)
            for (start, end), p, o in zip(
                block.offsets, person.tolist(), org.tolist(), strict=True
            ):
                if end > start and max(p, o) >= 0.01:
                    yield start, end, p, o


# Keep a hyphenated surname, apostrophe or combined diacritic in one word.
_LETTER = r"[^\W\d_]"
_RUN = rf"(?:{_LETTER}[\u0300-\u036f]*)+"
_WORD = re.compile(rf"{_RUN}(?:['’\u2010\u2011-]{_RUN})*")
_LINK = re.compile(r"(?:[ \t]{1,3}|[ \t]*[&^][ \t]*)")


def _terms(words: str) -> frozenset[str]:
    return frozenset(words.split())


_LABEL = _terms(
    "dr mr mrs ms prof sir madam officer ofc doctor agent client customer caller contact rep "
    "patient pt mgr manager defendant plaintiff witness vendor claimant applicant employee "
    "appellant juror name member account beneficiary owner partner supervisor attorney "
    "spoke support desk wife husband mother father sister brother victim landlord cust "
    "daughter son family neighbor grandmother grandfather niece nephew cousin granddaughter "
    "grandson parent child assistant borrower recipient consignee requester representative "
    "respondent resident spouse stepdad stepmom father-in-law mother-in-law son-in-law "
    "daughter-in-law "
    "mobile tel ext address billing payment reference age acct attn secretary "
    "reviewer pharmacist surgeon administrator "
    "phone email fax number date dob ssn mrn id amount tin case ticket invoice copy details"
)
_GLUE = _terms("de la van von del der da dos du al y of the and en")
_STOP = _terms(
    "an for on at to with is my me its his her he she we i in this please can are has have "
    "thanks thank good hey hi ok yes no hello dear morning afternoon evening today tomorrow "
    "it from as was were that by will be your or you us our their they call back there here "
    "now then do just so all out again review see need help send about more what up down via "
    "how not wants open reply thx am pm yep btw asap dot under per"
)
_INTRO = re.compile(
    r"(?:\b(?:hi|hey|hello|dear|thanks|regards|sincerely|signed|attn|attention|ask for|"
    r"spoke (?:to|with)|this is|my name is|i['’]?m|it['’]?s|name|called|contact|patient|"
    r"agent|client|customer|vendor|supplier|work|employer|company|dr|ms|mr|mrs|ofc|rep|caller|aunt|uncle|dba)\b|"
    r"\bw/)\s*[.,:=-]?\s*$",
    re.I,
)
_SUFFIX = _terms(
    "llc llp lp ltd limited co company gmbh plc corp corporation incorporated inc sarl ag bv"
)


_SPEAKER_PREFIX = re.compile(
    r"(?:^|\n)[ \t]*(?:(?:\[[^\]\n]{1,35}\]|\d{1,2}:\d{2}(?::\d{2})?)[ \t]+)?$"
)
_TIMED = re.compile(r"(?:^|\n)[ \t]*\[?\d{1,2}:\d{2}(?::\d{2})?\]?[ \t]+$")
_SIGNOFF = re.compile(r"(?:^|\n)[ \t]*[-–—][ \t]+$")


def _parts(text: str, inputs: Sequence[Iterable[tuple[int, int, float, float]]]) -> list[Finding]:
    # Each word has one vote per model. Overlapping windows and repeated
    # wordpieces cannot create a second independent vote.
    if len(inputs) != 3:
        raise VaultResolverError("All three local name detectors must be available.")
    words = list(_WORD.finditer(text))
    ends = [m.end() for m in words]
    scores = [[(0.0, 0.0)] * len(inputs) for _ in words]
    for j, spans in enumerate(inputs):
        for a, b, p, q in spans:
            i = bisect_right(ends, a)
            while i < len(words) and words[i].start() < b:
                prev = scores[i][j]
                scores[i][j] = max(prev[0], p), max(prev[1], q)
                i += 1

    def joins(i: int) -> bool:
        if not 0 < i < len(words):
            return False
        gap = text[ends[i - 1] : words[i].start()]
        if gap in {".", ". ", ".  "}:
            return len(words[i - 1].group()) == 1
        return bool(_LINK.fullmatch(gap))

    chosen: set[int] = set()
    weak: set[int] = set()
    glue: set[int] = set()
    speakers: set[str] = set()
    values = [m.group().casefold() for m in words]
    for i, word in enumerate(words):
        raw, stem = word.group(), values[i]
        if stem in _LABEL or stem in _STOP:
            continue
        f, u, v = [max(pair) for pair in scores[i]]
        top = max(f, u, v)
        support = sorted((f, u, v))[1]
        left = text[max(0, word.start() - 52) : word.start()]
        right = text[ends[i] : ends[i] + 24]
        if stem in _GLUE:
            if support >= 0.18 or top >= 0.65:
                weak.add(i)
            glue.add(i)
            continue
        if len(raw) == 1:
            if (
                top >= 0.12
                or (raw.isupper() and right.startswith((".", "&")))
                or left.endswith(("&", "^"))
            ):
                weak.add(i)
            continue
        proper = raw.istitle() or (raw[0].isupper() and not raw.isupper())
        speaker = bool(_SPEAKER_PREFIX.search(left) and re.match(r"[ \t]*:", right))
        cue = bool(_INTRO.search(left) or (not right.strip() and _SIGNOFF.search(left)))
        # Prefer corroboration across models. Lowercase words in speaker tags
        # and introductions need less evidence than standalone prose.
        compound = scores[i][1][1] >= 0.5 and joins(i + 1) and scores[i + 1][1][1] >= 0.10
        if (
            support >= 0.32
            or f >= 0.88
            or u >= 0.985
            or v >= 0.995
            or (support >= 0.12 and top >= 0.47)
            or (scores[i][1][0] >= 0.65 and len(raw) > 2)
            or compound
            or (proper and (top >= 0.72 or support >= 0.10))
            or (proper and top >= 0.38 and _TIMED.search(left))
            or (cue and top >= 0.05)
            or (speaker and (top >= 0.16 or support >= 0.04))
        ):
            chosen.add(i)
            if speaker:
                speakers.add(stem)
        elif top >= 0.13 or (proper and top >= 0.025) or stem in _SUFFIX:
            weak.add(i)

    # A proper noun after a comma can be the other half of a surname-first
    # record. Keep the two spans separate for lossless restoration.
    for i in range(1, len(words)):
        if (
            i in weak
            and i - 1 in chosen
            and words[i].group()[0].isupper()
            and text[ends[i - 1] : words[i].start()] in {",", ", "}
            and max(max(pair) for pair in scores[i]) >= 0.4
        ):
            chosen.add(i)

    # Another turn in this document may supply a much clearer signal.
    for i, stem in enumerate(values):
        if (
            stem in speakers
            and text[ends[i] : ends[i] + 1] == ":"
            and _SPEAKER_PREFIX.search(text[max(0, words[i].start() - 52) : words[i].start()])
        ):
            chosen.add(i)

    keep = set(chosen)
    for i in weak:
        if (joins(i) and i - 1 in chosen) or (joins(i + 1) and i + 1 in chosen):
            keep.add(i)
    # A cluster of company wordpieces can be strong in aggregate even when
    # only its head was confidently recognized. Require an organization vote
    # at every step and stop at separators or a change of class.
    for i in chosen:
        if scores[i][1][1] < 0.45:
            continue
        for j in range(i + 1, min(i + 4, len(words))):
            if (
                not joins(j)
                or values[j] in _STOP
                or values[j] in _LABEL
                or scores[j][1][1] < 0.035
                or scores[j][1][0] > scores[j][1][1]
            ):
                break
            keep.add(j)
    # Bridge up to two short particles or initials, never through a line end.
    for i in range(len(words)):
        if i not in keep or not joins(i + 1):
            continue
        j = i + 1
        while (
            j < len(words)
            and j <= i + 2
            and joins(j)
            and (j in glue or (len(values[j]) == 1 and j in weak))
        ):
            j += 1
        if j > i + 1 and j in keep and joins(j):
            keep.update(range(i + 1, j))

    # Initials in dotted abbreviations and two-part surnames at a field
    # boundary may precede or follow a word already restored above.
    for i in tuple(keep):
        for j, direction in ((i - 1, -1), (i + 1, 1)):
            if j not in weak or not joins(max(i, j)):
                continue
            if (
                (len(values[j]) == 1 and max(max(pair) for pair in scores[j]) >= 0.5)
                or (
                    len(values[j]) == 1
                    and direction == 1
                    and text[ends[i] : words[j].start()] == "^"
                )
                or (
                    words[j].group().istitle()
                    and words[i].group().istitle()
                    and max(max(pair) for pair in scores[j]) >= 0.25
                )
                or (j in glue and direction == -1 and values[j] not in {"and", "of", "the"})
            ):
                keep.add(j)

    output = []
    for i in sorted(keep):
        if i - 1 in keep and joins(i):
            continue
        j = i
        while j + 1 in keep and joins(j + 1):
            j += 1
        org = sum(q for row in scores[i : j + 1] for _, q in row[:2])
        who = sum(p for row in scores[i : j + 1] for p, _ in row[:2])
        kind = "ORG" if org > who or values[j] in _SUFFIX else "PERSON"
        end = ends[j]
        if kind == "ORG" and values[j] in _SUFFIX and text[end : end + 1] == ".":
            end += 1
        output.append(Finding(words[i].start(), end, kind, "dialogue-names"))
    return output


class DialogueNameResolver:
    """Opt-in CPU name resolver. Construct once and reuse across documents."""

    name = "dialogue-names"

    def __init__(self, directory: str | Path) -> None:
        try:
            self._encoders = [
                _Encoder(Path(directory) / key, MODELS[key])
                for key in ("finance", "uncased", "privacy")
            ]
        except Exception:
            raise VaultResolverError(
                "Cannot load local name models. Check dependencies, directory and file digests."
            ) from None

    def find(self, text: str) -> list[Finding]:
        if not text.strip():
            return []
        try:
            return _parts(text, [e.spans(text) for e in self._encoders])
        except Exception:
            raise VaultResolverError("Local name detection failed.") from None

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
