"""Read explicit name fields in pasted records, retaining source offsets."""

from __future__ import annotations

import re
from collections.abc import Iterator

_PERSON = frozenset(
    """first firstName last lastName name fullName given givenName family familyName surname
    legalName foreName middleName contact contactName employee employeeName applicant assignee
    patient patientName customerName submittedBy recipient accountHolder cardholder payer payerName
    payee payeeName beneficiary primaryContact visitor guardian nameOnFile physician
    reviewedBy approvedBy supervisor owner accountOwner assignedTo assignedBy contactPerson
    nameOnCard manager secondaryContact""".casefold().split()
)
_ORG = frozenset(
    """org orgName organization organizationName organisation organisationName company
    companyName vendor vendorName supplier supplierName employer currentEmployer businessName
    firmName workplace legalEmployer""".casefold().split()
)
# Some roles alone can be categories or status fields. Recognize them only
# when the key specifically asks for a name, as in "child_name".
_NAMED_ROLES = frozenset(
    """attendee author child client contactFirst contactLast driver familyMember
    member parent passenger representative staff teacher tenant witness"""
    .casefold().split()
)
_PLACEHOLDERS = frozenset(
    {
        "none", "null", "false", "true", "yes", "no", "yep", "unknown", "withheld", "declined",
        "unavailable", "missing", "pending", "approved", "rejected", "redacted", "anonymous",
        "undefined", "na", "tbd", "required", "optional", "not available", "not supplied",
        "unassigned", "not set", "not yet reviewed", "not disclosed", "not recorded", "system",
        "to be determined", "no one", "the team", "the staff", "n.a.",
        "not provided", "not applicable", "n/a", "on file", "not present", "not known", "no data",
    }
)
_OTHER_COLUMNS = frozenset(
    {"address", "amount", "date", "department", "due", "email", "id", "job", "phone",
     "ref", "role", "status", "title", "type"}
)

# Match a quoted property, not arbitrary title-cased prose. Keep punctuation in
# the value but leave surrounding quotes and separators outside the replacement.
_PAIR = re.compile(
    r"""(?P<q>["'])(?P<key>[\w. -]{1,40})(?P=q)[ \t]*:[ \t]*"""
    r"""(?:"(?P<dq>[^"\r\n\\]{1,96})"|'(?P<sq>[^'\r\n\\]{1,96})')"""
)
_ASSIGNMENT = re.compile(
    r"(?:^|[?&|;])[ \t]{0,16}(?P<key>\w[\w. -]{0,35}?)(?: #?\d{1,2})?"
    r"(?:[ \t]*[:=–—]|[ \t]*\.{2,}|[ \t]+[-/])[ \t]*"
    r"(?P<value>[^|;&\r\n]{1,96})(?=[|;&]|\r?$)", re.M,
)
_ELEMENT = re.compile(r"<([\w-]{1,36})>([^<>\r\n]{1,96})</\1>")
_WORDS = re.compile(r"[\w.'’\u0300-\u036f +&,‐‑-]+")
_SEP = re.compile(r"[-_. ]")
# Distinguish an initial or corporate suffix from a prose sentence ending.
_ABBREVIATION = re.compile(r"(?:^| )(?:[^\W\d_]|co|corp|inc|ltd|jr|sr)\.$", re.I)
_CELLS = {
    sep: re.compile(r'(?:"([^"]*)" *|([^"' + re.escape(sep) + r']*))(?:' + re.escape(sep) + r'|\Z)')
    for sep in (",", "\t", ";", "|")
}


def _kind(label: str) -> str | None:
    key = _SEP.sub("", label.casefold())
    key = re.sub(r"^(?:primary|secondary|alternate|selected|previous)(?=.+name$)", "", key)
    root = key.removesuffix("name")
    if key in _ORG or root in _ORG:
        return "ORG"
    if key in _PERSON or root in _PERSON or (root != key and root in _NAMED_ROLES):
        return "PERSON"
    return None


def _cells(line: str, delimiter: str) -> list[tuple[int, str]]:
    """One physical row only. Leave malformed and multiline fields to the text pass."""
    values: list[tuple[int, str]] = []
    pos = 0
    while pos < len(line):
        while pos < len(line) and line[pos] == " ":
            pos += 1
        match = _CELLS[delimiter].match(line, pos)
        if not match:
            return []
        idx = 1 if match[1] is not None else 2
        values.append((match.start(idx), match[idx].rstrip()))
        pos = match.end()
    if line.endswith(delimiter):
        values.append((len(line), ""))
    return values


def _columns(text: str) -> Iterator[tuple[int, str, str | None]]:
    delimiter = ""
    header: list[str | None] = []
    labels: list[str] = []
    offset = 0
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        start, offset = offset, offset + len(raw)
        if not delimiter or delimiter not in line:
            delimiter = next((s for s in ("\t", "|", ";", ",") if s in line), "")
            if not delimiter:
                continue
            row = _cells(line, delimiter)
            header = [_kind(value) for _, value in row]
            # A role and one literal value can also look like a two-column header.
            # Require another known column before interpreting later lines as records.
            named = sum(bool(kind) for kind in header)
            if not named or (named == 1 and not any(
                value.casefold() in _OTHER_COLUMNS for _, value in row
            )):
                delimiter = ""
            else:
                labels = [value.casefold() for _, value in row]
                for pos, value in row:
                    yield start + pos, value, None
            continue
        row = _cells(line, delimiter)
        if not row or len(row) > len(header):
            continue
        # A pasted export can repeat its header at page breaks.
        if [value.casefold() for _, value in row] == labels:
            for pos, value in row:
                yield start + pos, value, None
            continue
        for kind, (pos, value) in zip(header[:len(row)], row, strict=True):
            if kind:
                yield start + pos, value, kind


def _values(text: str) -> Iterator[tuple[int, str, str | None]]:
    for match in _PAIR.finditer(text):
        if kind := _kind(match["key"]):
            yield match.start("key"), match["key"], None
            key = "dq" if match["dq"] is not None else "sq"
            yield match.start(key), match[key], kind
    for pattern in (_ASSIGNMENT, _ELEMENT):
        for match in pattern.finditer(text):
            if kind := _kind(match[1]):
                yield match.start(1), match[1], None
                yield match.start(2), match[2], kind
    yield from _columns(text)


def record_ranges(text: str) -> Iterator[tuple[int, int, str | None]]:
    """Yield candidate spans. Recognized labels and placeholders have no kind."""
    for pos, raw, kind in _values(text):
        value = raw.strip()
        if not value:
            continue
        start = pos + len(raw) - len(raw.lstrip())
        if len(value) > 1 and value[0] in {"'", '"'} and value[-1] == value[0]:
            inside = value[1:-1]
            start += 1 + len(inside) - len(inside.lstrip())
            value = inside.strip()
            if not value:
                continue
        if not kind or value.casefold() in _PLACEHOLDERS:
            yield start, start + len(value), None
        elif (
            2 <= len(value) <= 96 and len(value.split()) <= 7
            and (not value.endswith(".") or _ABBREVIATION.search(value))
            and any(c.isalpha() for c in value) and _WORDS.fullmatch(value)
        ):
            yield start, start + len(value), kind
