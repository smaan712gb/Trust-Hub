"""Opt-in, offline protection for English free text and short record exports."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

from trusthub.exceptions import VaultResolverError

from ._record_tags import CONTACTS, RECORDS, Span, Tagger
from .resolvers import AMOUNT_PATTERNS, Finding, PatternResolver

_FIELD = re.compile(
    r"(?i)\b(?:name|surname|last|first|family|middle|holder|person|employee|member|patient|"
    r"contact|client|customer|vendor|supplier|applicant|company|business|child|sender|author|"
    r"attorney|beneficiary|spouse|appellee|plaintiff|defendant|recipient|maiden|borrower|"
    r"guardian|employer|dependent|user|caregiver|caller|principal|assignee|witness|driver|"
    r"owner|goes by|this is|speaking with|guest|mom|mother|dad|father)"
    r"(?: (?:is|was|of))?\b[ \t:=\"'#\[\]{}-]{1,14}$"
)
_INTRO = re.compile(
    r"(?i)\b(?:from|given|contact|payee|wife|husband|son|daughter|called|buyer|witnesses|"
    r"participant|passenger|dear|hi|hey|rep|signed|sincerely|yours|on behalf of|for|it's|its)"
    r"(?:\s+is)?[\s.\[\"'(=:,#-]{1,9}$"
)
_RECORD = re.compile(
    r"(?i)\b(?:social|ssn|card|passport|company|customer|member|dependent|personal|vendor|"
    r"bank|iban|birth|dob|mrn|applicant|application|beneficiary|name|address|recipient|"
    r"benefit|employee|hearing|case|spouse|account|contract|claim|counsel|tenant|claimant|"
    r"invoice|supplier|client|payment|payee|purchase|routing|contractor|salary|person|"
    r"plaintiff|wage|deposit|compensation|rent|insurer|signature|insurance|legal|injury|"
    r"sales|loan|hospital|patient|visa|identity|witness)\b"
)
_CLAIMS = re.compile(
    r"(?i)\b(?:settle\w*|mediat\w*|plaintiff|litig\w*|lawsuit|counsel|under seal|damages|"
    r"defendant|attorney|case (?:no|number)|severance|arbitration|claims?|claimants?|"
    r"reserve|confidential)\b"
)
_AMOUNTS = PatternResolver(patterns=AMOUNT_PATTERNS)


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


_NON_NAMES = _words(
    "the a an hey our i my your his her id hi their of from at if or but it they you he she "
    "that for on to and in this yes no date number name we client customer phone email account "
    "birth office form contact member policy dear by thanks see last first please am pm case "
    "order ticket hello january february march april may june july august september october "
    "november december monday tuesday wednesday thursday friday saturday sunday"
)
_PLACE = re.compile(
    r"(?i)\b(?:road|street|avenue|district|county|lane|drive|place|boulevard|way|court|"
    r"circle|city|park|authority|department|state|administration)\b"
)
_MENU = re.compile(
    r"(?i)\b(?:click|choose|select|open|press|save|view|tap|show|download|upload|print|submit|"
    r"add|edit|remove|update|create|delete|export|import)"
    r"(?: the)?[ \t]+$"
)
_TITLE = r"[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:[-'’][A-ZÀ-ÖØ-Þ]?[a-zà-öø-ÿ]+)*"
_PAIR = re.compile(rf"(?<![\w'-]){_TITLE}(?:[ \t]+(?:&[ \t]+)?{_TITLE}){{1,4}}(?!\w)")
_CASE = re.compile(r"(?<![\w-])[A-Z]{1,6}(?:[-/.][0-9]{1,10}){2,4}(?![\w-])")
_WORD = re.compile(r"[^\W_]+(?:[-’'^./][^\W_]+){0,8}")
_COMPLETE = _words(
    "PERSON ORG ACCOUNT OTHERID CUSTOMERID VENDORID GOVID SSN CARD CARDINFO PHONE TAXID "
    "CASE HEALTHID MRN DOB ADDRESS"
)


@dataclass(frozen=True)
class _Context:
    table: bool
    record: bool

    @classmethod
    def read(cls, text: str) -> _Context:
        table = bool(re.search(r"[|;^\t][^\n|;^\t]{0,70}[|;^\t]|\d{4} {2,}\S", text))
        return cls(table, table or bool(_RECORD.search(text)))


def _accept(text: str, c: _Context, p: Span, contacts: bool) -> str | None:
    value = text[p.start : p.end]
    before = text[max(0, p.start - 50) : p.start]
    field = bool(_FIELD.search(before))
    letters = sum(ch.isalpha() for ch in value)
    words = len(value.split())
    score = p.confidence
    kind = p.kind
    if kind == "USERNAME" and contacts:
        # The contact vocabulary sometimes tags lowercase signatures as handles.
        if (
            letters >= 4
            and value.islower()
            and re.fullmatch(r"[\w'’. -]+", value)
            and value not in _NON_NAMES
            and (score >= 0.47 or score > 0.23 and (words > 1 or field or _INTRO.search(before)))
        ):
            return "PERSON" if value.isalpha() or words > 1 else "OTHERID"
        return None
    if kind in {"PERSON", "ORG"}:
        if (
            not letters
            or value.casefold() in _NON_NAMES
            or (words == 1 and letters < 3 and not field)
        ):
            return None
        upper = value.isupper()
        field_like = field or (c.table and upper and letters >= 3)
        if not contacts and not field_like and words == 1 and score < 0.75:
            return None
        # Uppercase headers often look like people. Keep explicit fields and table cells.
        if (
            upper
            and not field_like
            and "^" not in value
            and "," not in value
            and (score < 0.88 or not before or before.endswith("\n") or not c.record)
        ):
            return None
        if words > 1:
            if letters <= 3 or words > 6 or (not c.record and score <= 0.36):
                return None
            return kind if score > (0.06 if kind == "ORG" else 0.15) else None
        return kind if score > (0.08 if field_like else 0.48 if c.record else 0.53) else None

    digits = sum(ch.isdecimal() for ch in value)
    if kind in {"ACCOUNT", "OTHERID"}:
        if "$" in value or len(value) > 58 or re.fullmatch(r"\d{1,2}[:/-]\d{1,2}", value):
            return None
        if not c.record and re.fullmatch(r"\d{1,2}[:/-]\d{1,2}[/.-]\d{2,4}", value):
            return None
        plausible = digits >= 4 or (digits >= 2 and letters > 0 and len(value) >= 4)
        return kind if plausible and score >= (0.51 if c.record else 0.95) else None
    if kind == "USERNAME":
        login = field or re.search(r"(?i)\b(?:user|login|account)\b", before[-24:])
        return kind if login and score > 0.51 else None
    if kind == "ADDRESS":
        return kind if score >= 0.86 and len(value) >= 6 and (digits or words >= 2) else None
    if kind == "DOB":
        return kind if score >= 0.86 and (digits >= 4 or len(value) > 9) else None
    if kind == "PHONE":
        return kind if score >= 0.50 and (digits >= 6 or len(value) > 18) else None
    return kind if score >= 0.70 and len(value) >= 3 else None


def _columns(text: str) -> Iterator[Finding]:
    """Carry explicit ID headings only through adjacent, simple delimited rows."""
    types = {
        "ssn": "SSN",
        "ssnlast4": "SSN",
        "last4ssn": "SSN",
        "taxid": "TAXID",
        "mrn": "MRN",
        "customerid": "CUSTOMERID",
        "vendorid": "VENDORID",
        "memberid": "OTHERID",
        "patientid": "HEALTHID",
    }
    schema: list[str | None] = []
    previous = ""
    offset = 0
    for line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(line)
        sep = max(("\t", "|", ";", ","), key=line.count)
        if sep not in line or '"' in line:
            schema = []
            continue
        cells = line.rstrip("\r\n").split(sep)
        headings = [types.get(re.sub(r"[- _]", "", v.strip().lower())) for v in cells]
        if any(headings):
            schema, previous = headings, sep
        elif sep == previous and len(cells) == len(schema):
            for value, kind in zip(cells, schema, strict=True):
                code = value.strip()
                if (
                    kind
                    and re.fullmatch(r"[\w./-]{4,36}", code)
                    and any(ch.isdigit() for ch in code)
                ):
                    a = start + len(value) - len(value.lstrip())
                    yield Finding(a, a + len(code), kind, "record-column")
                start += len(value) + 1
        else:
            schema = []


def _structured(text: str, c: _Context) -> Iterator[Finding]:
    yield from _columns(text)
    if _CLAIMS.search(text):
        yield from _AMOUNTS.find(text)
    for match in _CASE.finditer(text):
        if sum(ch.isdigit() for ch in match.group()) >= 6:
            yield Finding(*match.span(), "CASE", "record-case")
    for match in _PAIR.finditer(text):
        before = text[max(0, match.start() - 50) : match.start()]
        after = text[match.end() : match.end() + 8]
        if not (
            c.record
            or _FIELD.search(before)
            or _INTRO.search(before)
            or before.endswith(("(", '"'))
        ):
            continue
        words = match.group().split()
        # A nearby menu action is evidence against the capitalization heuristic
        # only. It cannot cancel a model or pattern finding.
        if _MENU.search(before) or _MENU.search(words[0] + " "):
            continue
        if _PLACE.search(match.group()) or any(w.casefold() in _NON_NAMES for w in words):
            continue
        if (
            (not before or before.endswith("\n"))
            and len(words) == 2
            and not re.search(r"^[ ,.\t]+(?:[.$\d]|[a-z])", after)
        ):
            continue
        kind = "ORG" if len(words) > 2 else "PERSON"
        yield Finding(*match.span(), kind, "record-title")


def _complete(text: str, findings: Iterable[Finding]) -> Iterator[Finding]:
    """Finish clipped words, then join punctuation between fragments of one field."""
    words = [match.span() for match in _WORD.finditer(text)]
    starts = [a for a, _ in words]
    joined: list[Finding] = []
    for finding in findings:
        if finding.kind not in _COMPLETE:
            yield finding
            continue
        a, b = finding.start, finding.end
        left, right = bisect_right(starts, a) - 1, bisect_right(starts, b - 1) - 1
        if left >= 0 and a < words[left][1] and a - words[left][0] < 25:
            a = words[left][0]
        if right >= 0 and b < words[right][1] and words[right][1] - b < 25:
            b = words[right][1]
        if (
            finding.kind == "PERSON"
            and text[b - 1].isupper()
            and text[b : b + 1] == "."
            and (b - a == 1 or text[b - 2].isspace())
        ):
            b += 1
        if finding.kind == "DOB" and text[a].isalpha():
            day = re.search(r"\b\d{1,2} $", text[max(0, a - 4) : a])
            if day:
                a -= len(day.group())
        joined.append(replace(finding, start=a, end=b))

    current = None
    for part in sorted(joined, key=lambda f: (f.kind, f.start, f.end)):
        if current and current.kind == part.kind and part.end - current.start <= 100:
            bridge = text[current.end : part.start]
            if part.start <= current.end or (
                part.kind in {"PERSON", "ORG", "ADDRESS"}
                and bridge in {", ", ",", "^", "-", ' "', "“"}
            ):
                current = replace(current, end=max(current.end, part.end))
                continue
        if current:
            yield current
        current = part
    if current:
        yield current


def _views(text: str) -> Iterator[tuple[int, str]]:
    yield 0, text
    # Keep both the whole-record context and the predictions made without other rows.
    offset = 0
    for row in text.splitlines(keepends=True):
        body = row.rstrip("\r\n")
        if body and body != text and not body.isspace():
            yield offset, body
        offset += len(row)


class RecordPrivacyResolver(PatternResolver):
    """Explicit, CPU-only replacement for the default patterns plus a prompted model.

    Pass [RecordPrivacyResolver(model_directory)] to SemanticTokenizer. This includes
    the SDK's ordinary (not strict) patterns. No request ever chooses a model or policy.
    """

    name = "record-privacy"

    def __init__(self, model_directory: str | Path) -> None:
        super().__init__()
        self._taggers = (
            Tagger(Path(model_directory), RECORDS),
            Tagger(Path(model_directory), CONTACTS),
        )

    def _candidates(self, text: str) -> Iterator[Finding]:
        context = _Context.read(text)
        yield from _structured(text, context)
        for offset, view in _views(text):
            for tagger in self._taggers:
                for p in tagger.spans(view):
                    a, b = p.start, p.end
                    if not 0 <= a < b <= len(view):
                        raise ValueError("Invalid model offset")
                    while a < b and view[a] in " \t\n\r:,;()[]{}\"'":
                        a += 1
                    while a < b and view[b - 1] in " \t\n\r:,;.!?()[]{}\"'":
                        b -= 1
                    if b > a:
                        span = replace(p, start=a + offset, end=b + offset)
                        kind = _accept(text, context, span, tagger.contacts)
                        if kind:
                            rule = "record-contact" if tagger.contacts else "record-field"
                            yield Finding(span.start, span.end, kind, rule)

    def find(self, text: str) -> Iterable[Finding]:
        if len(text) > 32_768 or len(text.splitlines()) > 256:
            raise VaultResolverError("Split long records before using record privacy")
        if not text.strip():
            return []
        try:
            # Preserve the exact original matches too. The tokenizer uses them to find
            # repetitions even when a longer finding ultimately covers this occurrence.
            original = list(super().find(text))
            completed = _complete(text, [*original, *self._candidates(text)])
            return list(dict.fromkeys([*original, *completed]))
        except Exception:
            # Neither leak record content in errors nor silently fall back to weaker protection.
            raise VaultResolverError("Record privacy could not process this text") from None
