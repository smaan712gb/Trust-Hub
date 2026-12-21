"""Opt-in local entity tagging. Importing the SDK never loads a model or downloads files."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import chain
from math import log
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import (
    AMOUNT_PATTERNS,
    FieldNameResolver,
    Finding,
    PatternResolver,
)

# Horizon-Labs/pii-redactor-base at 7f191a76e1365a9a54df1b617339835ff7e382d2 (Apache-2.0).
# This binds the graph, offset tokenizer and label order together. No executable model code.
_FILES = {
    "config.json": "45b2fbde495ed4232caa73ecf10363dbf324de5927b1cbad693649f8e12fe17d",
    "tokenizer.json": "ac6fc8196d1db9ef82e68f6088e8d77d711b8c6f07589cec7d9d59c4adfc9a1e",
    "onnx/model_quantized.onnx": "ceaeb170adb26d595d9061fe6be8a63239dd5bbffd23bb135ebd308ea8ceac35",
}
# Use the vault's existing kinds. A date, age, city or URL alone is too broad.
_KINDS = {
    "PERSON": "PERSON",
    "ORGANIZATION": "ORG",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "STREET_ADDRESS": "ADDRESS",
    "DATE_OF_BIRTH": "DOB",
    "MEDICAL_ID": "HEALTHID",
    "BANK_ACCOUNT": "ACCOUNT",
    "CREDIT_CARD": "CARD",
    "CREDIT_CARD_CVV": "CARDINFO",
    "ACCOUNT_ID": "OTHERID",
    "NATIONAL_ID": "GOVID",
    "DRIVER_LICENSE": "GOVID",
    "LICENSE_NUMBER": "GOVID",
    "PASSPORT": "GOVID",
    "TAX_ID": "TAXID",
    "IP_ADDRESS": "IP",
    "DEVICE_ID": "OTHERID",
    "MAC_ADDRESS": "OTHERID",
    "VEHICLE_ID": "OTHERID",
    "PASSWORD": "SECRET",
    "SECRET": "SECRET",
    "USERNAME": "USER",
}
# Missing a name is costlier than replacing a few extra words. Multiply the odds
# for a name relative to the other tags before decoding, in log space. Use the
# same cost for B and I to avoid cutting off the rest of the name.
_NAME_COST = {"ORGANIZATION": 100, "PERSON": 10}
_GAP = re.compile(r"\r?\n[ \t]*\r?\n")
_HINT = re.compile(
    r"(?i)\b(salar\w*|wage\w*|pay(?:ment)?s?|reimburse\w*|claim\w*|bonus\w*|settle\w*"
    r"|offer\w*|compensation|deduct\w*|damages?|authority|fees?|counteroffers?|legal|injur\w*"
    r"|negotiat\w*|insurer|dismissal)\b"
)
_BIRTH = re.compile(r"(?i)\b(?:birth|born|dob|birthdays?|birthdate|bday)\b")
_UNLABELLED_DATE = re.compile(
    r"(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[-./]\d{1,2}[-./](?:\d{2}|\d{4}))"
)
_FIELD_EDGE = re.compile(r"(?:[,;|\t(\[]| {2,})[ \t]*$")
_REFERENCE = re.compile(
    r"(?i)\b(?:id|identifi\w*|docket|case|account|acct|passport|social|ssn\w*|record|ref(?:erence)?"
    r"|license|insured|bank|codes?|number|routing|client|employee|plaintiff|driver|patient"
    r"|claim\w*|vend\w*|supplier|customer)\b|\w{1,32}_id\b"
)
_DATE = re.compile(r"\d{1,4}[-./]\d{1,2}[-./]\d{1,4}(?:[Tt].*)?")
_HINTED = PatternResolver(AMOUNT_PATTERNS, strict=True)
_Token = tuple[int, int, str]


def _verify(directory: Path) -> None:
    for name, expected in _FILES.items():
        digest = hashlib.sha256()
        with (directory / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise VaultResolverError(f"Unexpected local tagger file: {name}")


def _paragraphs(text: str) -> Iterator[tuple[int, str]]:
    # Keep an unrelated preface or footer out of a paragraph's attention window.
    # Bound tokenizer memory even in a single very long paragraph.
    start = 0
    gaps = ((m.start(), m.end()) for m in _GAP.finditer(text))
    for end, after in chain(gaps, [(len(text), len(text))]):
        while end - start > 4096:
            yield start, text[start : start + 4096]
            start += 3840
        if start < end:
            yield start, text[start:end]
        start = after


_POSTAL = re.compile(r"[,^ \t]+[A-Z]{2}[ \t^]+(?:\d{5}(?:-\d{4})?|[A-Z]\d[A-Z] ?\d[A-Z]\d)\b")
_UNIT = re.compile(r"(?i)\b(?:unit|apt|suite|flat)\.?[ \t]+#?(?:[a-z]|[a-z]?\d[\w-]{0,7}),[ \t]*$")


_JOIN = re.compile(
    r"[ \t]+(?:(?:&|and|de|van|von|da|of)[ \t]+)?"
    r"(?P<word>[^\W\d_][\w'’.-]{0,47})(?!\w)"
)
_ENDING = re.compile(r"(?i)\b(?:inc|corp|co|llc|ltd|plc|gmbh|limited|incorporated|corporation)\.?$")


def _tail(text: str, end: int, kind: str) -> int:
    # Continue only a tagged name and stay on its line. A broken tokenization
    # at an ampersand or before a legal suffix is common in organization names.
    for _ in range(4 if kind == "ORG" else 2):
        m = _JOIN.match(text, end)
        if not m or not m["word"][0].isupper() or text.startswith(":", m.end()):
            break
        if kind == "PERSON" and text[end : m.start("word")].strip() in {"&", "and", "of"}:
            break
        end = m.end()
        if m[0].endswith(".") or _ENDING.search(m["word"]):
            break
    # A trailing full stop belongs to the sentence, including after a suffix.
    while end and not _word(text[end - 1]):
        end -= 1
    return end


def _word(c: str) -> bool:
    return c.isalnum() or unicodedata.category(c).startswith("M")


def _span(text: str, a: int, b: int, kind: str) -> Finding | None:
    # Byte-level pieces may include a leading space or stop inside a word.
    while a < b and not _word(text[a]):
        a += 1
    while b > a and not _word(text[b - 1]):
        b -= 1
    if a == b:
        return None
    while a and _word(text[a - 1]):
        a -= 1
    while b < len(text) and _word(text[b]):
        b += 1
    if kind in ("PERSON", "ORG") and not any(c.isalpha() for c in text[a:b]):
        return None
    if kind in ("PERSON", "ORG"):
        b = _tail(text, b, kind)
    elif kind == "ADDRESS":
        # A street or city tag may leave an adjacent unit or region exposed.
        prefix = max(a - 24, 0)
        if unit := _UNIT.search(text, prefix, a):
            a = unit.start()
        if postal := _POSTAL.match(text, b):
            b = postal.end()
    if b - a < 3 and kind not in ("PERSON", "ORG", "SECRET"):
        return None
    return Finding(a, b, kind, "local-tagger")


def _entities(text: str, tokens: Iterable[_Token]) -> Iterator[Finding]:
    start = end = 0
    street = -1
    current = None
    for a, b, tag in tokens:
        if a == b:
            continue
        if not 0 <= a < b <= len(text):
            raise VaultResolverError("Invalid local tagger offset")
        label = tag[2:]
        kind = _KINDS.get(label)
        if (
            label in ("LOCATION", "POSTCODE")
            and 0 <= street <= a <= street + 6
            and not text[street:a].strip(" \n\r\t,^")
        ):
            # A locality directly following a street is part of the address.
            kind = "ADDRESS"
        if kind == "ADDRESS":
            street = b
        new_entity = tag.startswith("B-") and (a > end or text[a].isspace())
        if current and (current != kind or "\n" in text[end:a] or new_entity):
            if found := _span(text, start, end, current):
                yield found
            current = None
        if kind:
            if not current:
                start = a
            current = kind
            end = b
    if current and (found := _span(text, start, end, current)):
        yield found


_SSN_SUFFIX = re.compile(r"(?i)\bssn[ _-]?(?:last[ _-]?)?4\b[ \t:=#-]{1,6}(\d{4})\b")
# The SDK recognizes compact VAT IDs. Keep the country prefix with digits
# when the source uses spaces as grouping separators in a tax record.
_TAX_RECORD = re.compile(r"(?i)\b(?:vat|tax|ust|tva|btw)\b")
_VAT = re.compile(
    r"\b(?:ATU|BE|BG|CY|CZ|DE|DK|EE|EL|ES|FI|FR|GB|HR|HU|IE|IT|LT|LU|LV|MT|NL|PL|PT|RO|SE|SI|SK)"
    r"[ \t]+(?:\d{8,12}|\d{3}(?:[ .]\d{3}){2,3}|\d(?: \d){7,11})\b"
)
_DATE_PREFIX = re.compile(r"\d{4}-\d\d-\d\d[Tt]\d\d:\d\d")
_HOUR = re.compile(r"(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?")

# A pasted table inside prose has no CSV file extension. Keep the SDK's header
# classifications and also recognize explicitly labelled staff numbers.
_CELLS = re.compile(r'"(?:[^"]|"")*"|[^,;\t|"\r\n]+|[,;\t|]')
_HEADER = re.compile(r"[^\W\d][\w .()/-]{0,62}")


def _cells(line: str, separator: str) -> list[tuple[int, int]]:
    start = end = 0
    cells = []
    for m in _CELLS.finditer(line):
        if m.start() != end:
            return []  # unmatched quote
        end = m.end()
        if m.group() == separator:
            cells.append((start, m.start()))
            start = end
    return [*cells, (start, end)] if end == len(line) else []


_STAFF_ID = re.compile(r"(?i)(?:employee|staff|emp)[ _-]*(?:id|no|number|num)")
_TABLE_RULE = re.compile(r"[ \t:|+-]+")


def _column_type(header: str, kind: str | None) -> str | None:
    return "OTHERID" if kind is None and _STAFF_ID.fullmatch(header) else kind


def _columns(text: str) -> Iterator[Finding]:
    fields = FieldNameResolver()
    columns: list[str | None] = []
    sep = ""
    for row in re.finditer(r"[^\r\n]+|(?:\r?\n){2,}", text):
        line = row.group()
        # A Markdown alignment row or SQL horizontal rule carries no values.
        if (
            columns
            and sep == "|"
            and "-" in line
            and line.count("+") + line.count("|") + 1 == len(columns)
            and _TABLE_RULE.fullmatch(line)
        ):
            continue
        cells = _cells(line, sep) if columns else []
        if columns and len(cells) == len(columns):
            for (a, b), kind in zip(cells, columns, strict=True):
                if not kind:
                    continue
                raw = line[a:b]
                clean = raw.strip(' \t"')
                if clean and any(c.isalnum() for c in clean):
                    left = row.start() + a + raw.index(clean)
                    yield Finding(left, left + len(clean), kind, "local-tagger-column")
            continue
        columns = []
        sep = max(",;\t|", key=line.count)
        if sep not in line:
            continue
        cells = _cells(line, sep)
        headers = [line[a:b].strip(' \t"') for a, b in cells]
        # Skip the outside pipes for header validation only. Keep the original
        # cell indices for the offsets used in each subsequent record.
        names = headers
        if sep == "|" and names:
            if not names[0]:
                names = names[1:]
            if names and not names[-1]:
                names = names[:-1]
        if len(names) < 2 or not all(_HEADER.fullmatch(h) for h in names):
            continue
        paths = ["$[*]." + h.replace(".", " ") for h in headers]
        kinds = fields.classify_fields(paths)
        columns = [_column_type(h, kinds.get(p)) for h, p in zip(headers, paths, strict=True)]
        if not any(columns):
            columns = []


def _other_values(text: str, kinds: set[str]) -> Iterator[Finding]:
    # Cover reference codes in exports and amounts in private correspondence.
    # Don't apply the SDK's broadest number and date rules to every document.
    yield from _columns(text)
    for m in _SSN_SUFFIX.finditer(text):
        yield Finding(*m.span(1), "SSN", "local-tagger-suffix")
    if _TAX_RECORD.search(text) or "TAXID" in kinds:
        for m in _VAT.finditer(text):
            yield Finding(*m.span(), "TAXID", "local-tagger-tax")
    personal = "PERSON" in kinds or bool(_REFERENCE.search(text))
    financial = _HINT.search(text)
    for f in _HINTED.find(text):
        value = text[f.start : f.end]
        if f.kind == "AMOUNT":
            if financial:
                yield f
        elif f.kind == "DATE":
            # Accept a date without a birth label as a separate identity field.
            # A person and ID elsewhere in prose do not make every date private.
            if _BIRTH.search(text[max(f.start - 96, 0) : f.start]) or (
                "PERSON" in kinds
                and ("GOVID" in kinds or "OTHERID" in kinds)
                and _UNLABELLED_DATE.fullmatch(value)
                and _FIELD_EDGE.search(text[max(f.start - 10, 0) : f.start])
            ):
                yield f
        elif f.kind == "CARDINFO" and (personal or "CARD" in kinds):
            yield f
        elif f.kind == "NUMBER" and not _DATE.fullmatch(value):
            # Strict number patterns can take part of an ordinary timestamp.
            if _HOUR.fullmatch(value) or _DATE_PREFIX.match(text, f.start):
                continue
            digits = sum(c.isdigit() for c in value)
            if f.rule == "any-spoken-number":
                yield f
                continue
            if not personal or re.fullmatch(r"\d+[.,]\d{1,3}", value):
                continue
            # Keep short numbers (years, prices, quantities) unless they look
            # like a reference or start a cell in a record.
            near = _REFERENCE.search(text[max(0, f.start - 26) : f.start])
            column = f.start == 0 or text[f.start - 1] in "\n;,|\t"
            if digits < 4:
                if near and re.fullmatch(r"[A-Z]{2,8}[-/]?\d{3}", value):
                    yield f
            elif value.isdigit():
                if digits >= 7 or (digits >= 5 and (near or column)):
                    yield f
            elif (
                digits >= 7
                or near
                or any(c.isalpha() for c in value)
                or (digits >= 5 and f.rule == "any-spaced-number")
            ):
                yield f


class LocalTaggerResolver:
    """Tag text on CPU using a preinstalled model, with no generative instruction channel.

    Use alongside PatternResolver. The model receives only a paragraph's token ids and
    attention mask. It makes a prediction at each input position. No answers are parsed
    from document text, and recognized spans refer to the unmodified input.
    """

    name = "local-tagger"

    def __init__(self, directory: str | Path) -> None:
        try:
            import numpy as np
            import onnxruntime as rt
            from tokenizers import Tokenizer
        except ImportError:
            raise VaultResolverError("Install the entity-tagger extra for this resolver") from None
        root = Path(directory)
        try:
            _verify(root)
            tags = json.loads((root / "config.json").read_bytes())["id2label"]
            self._tags = tuple(tags[str(i)] for i in range(len(tags)))
            self._bias = np.asarray(
                [log(_NAME_COST.get(tag[2:], 1)) for tag in self._tags], dtype=np.float32
            )
            self._tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
            self._tokenizer.enable_truncation(max_length=256, stride=64)
            opts = rt.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = rt.InferenceSession(
                str(root / "onnx/model_quantized.onnx"),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._np = np
        except Exception:
            raise VaultResolverError("Could not verify or open local tagger files") from None

    def _windows(self, block: str) -> Iterator[list[_Token]]:
        np = self._np
        encoded = self._tokenizer.encode(block)
        for part in (encoded, *encoded.overflowing):
            ids = np.asarray([part.ids], dtype=np.int64)
            mask = np.asarray([part.attention_mask], dtype=np.int64)
            (scores,) = self._session.run(None, {"input_ids": ids, "attention_mask": mask})
            if scores.shape != (1, len(part.ids), len(self._tags)) or not np.isfinite(scores).all():
                raise VaultResolverError("Invalid local tagger predictions")
            best = (scores[0] + self._bias).argmax(axis=-1)
            yield [(a, b, self._tags[i]) for (a, b), i in zip(part.offsets, best, strict=True)]

    def find(self, text: str) -> Iterable[Finding]:
        try:
            for offset, block in _paragraphs(text):
                if block.isspace():
                    continue
                kinds = set()
                for window in self._windows(block):
                    for f in _entities(block, window):
                        kinds.add(f.kind)
                        yield Finding(offset + f.start, offset + f.end, f.kind, f.rule)
                for f in _other_values(block, kinds):
                    yield Finding(offset + f.start, offset + f.end, f.kind, f.rule)
        except Exception:
            raise VaultResolverError("Could not check the text with the local tagger") from None

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return FieldNameResolver().classify_fields(paths)
