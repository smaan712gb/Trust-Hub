"""Span and sentence features shared by training and local inference."""

from __future__ import annotations

import re
from collections.abc import Iterator

import numpy as np

from trusthub.vault.resolvers import Finding

from ._fields import FIELD, private, window
from ._models import Encoder, Match, Vector, Views

TYPES = {
    "person": "PERSON",
    "company": "ORG",
    "name": "PERSON",
    "organization": "ORG",
    "address": "ADDRESS",
    "date of birth": "DOB",
    "case number": "CASE",
    "customer id": "CUSTOMERID",
    "bank account number": "ACCOUNT",
    "money": "AMOUNT",
}
NAMES = {"PERSON", "ORG"}

NAME = re.compile(r"[A-Za-z][A-Za-z'’.\-]*(?:[ \t]+(?:&|[A-Za-z][A-Za-z'’.\-]*)){0,4}")


def usable(t: str, a: int, b: int) -> bool:
    v = t[a:b]
    return (
        3 <= len(v) <= 60
        and NAME.fullmatch(v) is not None
        and not (a and t[a - 1].isalnum() or b < len(t) and t[b].isalnum())
    )


CAP = r"[A-Z][A-Za-z'’\-]+"
BRIDGE = r"(?:[ \t]+(?:&|and|of|the|de|van))?"
CHUNK = re.compile(r"(?<![\w'@.])" + CAP + "(?:" + BRIDGE + r"[ \t]+" + CAP + r"){0,4}(?![\w'@])")
OPEN = re.compile(
    r"(?i)^(?:Dear|Mr|Mrs|Miss|Dr|Ms|Professor|Prof|Sir|Hello|Hi|From|To|Subject|Cc|"
    r"Please|The|Our|An|My|New|Your|Agent|Client|Account|Customer|Employer|Buyer|"
    r"Supplier|Representative|Invoice|For|At|By|With|Ask|On|Of|Contact|Name|Signed|"
    r"Recipient|Head|Manager|President|Payee|Company|Owner|Vendor)[ \t]+"
)
SPEAKER = re.compile(r'\s*[:：]\s*(?:["“\'‘]?[A-Za-z0-9])')


def speaker(t: str, a: int, b: int) -> bool:
    if not 2 <= len(t[a:b].split()) <= 4:
        return False
    if not SPEAKER.match(t, b):
        return False
    return not t[max(t.rfind("\n", 0, a) + 1, a - 52) : a].strip()


def proposed(t: str) -> Iterator[tuple[int, int]]:
    if len(t) > 32768:
        return
    for m in CHUNK.finditer(t):
        a, b = m.span()
        if a and t[a - 1] in "/\\":
            continue
        if b < len(t) and t[b] in "/\\":
            continue
        v = t[a:b]
        # A greeting or role is not part of the name that follows it.
        first = OPEN.match(v)
        if first and b - a - first.end() >= 3:
            a += first.end()
        if not usable(t, a, b):
            continue
        if t[a:b].isupper() and len(t[a:b]) < 4:
            continue
        yield a, b


LEGAL = re.compile(
    r"(?i)\b(?:ltd|limited|gmbh|llc|inc|corporation|co|plc|corp|incorporated|sarl|llp|"
    r"ag)\.?$"
)
GENERIC = re.compile(
    r"(?i)\b(?:tab|heading|title|button|screen|option|preface|font|menu|caption|text|"
    r"chapter|section|display|guide|glossary|category|dictionary|manual|column|template|"
    r"reading|phrase|story|label|banner|describes|tutorial)\b"
)
DEAL = re.compile(
    r"(?i)\b(?:company|supplier|vendor|importer|client|attn|creditor|sponsor|invoice|"
    r"contract|beneficiary|buyer|agent|trading|payment|payer|sold|ordered|employee|owed|"
    r"owes|delegate|insurer|account|authorized|payee|payroll|refund|representative|"
    r"director|employer|employed|founder|insur\w+|recipient|manager)\b"
)
GREETING = re.compile(
    r"(?i)\b(?:hello|hi|dear|mr|mrs|mx|ms|prof|dr|sincerely|regards|thanks|from|by|via|"
    r"for|cc|signed|contact)\b\.?[ ,:\n\t]*$"
)
LABEL = re.compile(
    r"(?i)\b(?:employee|official|given|full|first|last|company|legal|preferred|middle|"
    r"family|customer|account|recipient|vendor|client|user|patient|person|insured|"
    r"dependent|applicant|employer|care of|representative|firm|payee|parent|child|name|"
    r"referred by|doctor|driver)(?: name)?\s*[:=\-–—|]\s*$"
)


def weight(v: float) -> list[float]:
    return [v * 4.0, min(5.0, np.log1p(45 * v)), 2.0 * (v >= 0.24), 2.0 * (v >= 0.48)]


def evidence(rows: list[Match], a: int, b: int, single: int, wide: int) -> list[float]:
    scores = [0.0] * 8
    for x in rows:
        if x.end <= a or b <= x.start:
            continue
        exact = x.start == a and x.end == b
        val = x.score
        kind = TYPES[x.label]
        if kind not in NAMES:
            scores[7] = max(scores[7], val)
            continue
        p = int(kind == "ORG")
        if exact:
            scores[p] = max(scores[p], val)
        if x.start <= a and x.end >= b:
            scores[2 + p] = max(scores[2 + p], val)
        if x.start >= a and x.end <= b:
            scores[4 + p] = max(scores[4 + p], val)
        if not exact:
            scores[6] = max(scores[6], val)
    best = max(scores[:2])
    return [y for v in scores for y in weight(v)] + [
        best * 2,
        single * best * 3.0,
        wide * best * 3.0,
        2 * (best > scores[6]),
        (max(scores[2:6]) - best) * 4.0,
    ]


def eligible(t: str, a: int, b: int) -> bool:
    if b <= a or b - a > 74 or "\n" in t[a:b] or "\r" in t[a:b]:
        return False
    x = t[a:b]
    return sum(c.isalpha() for c in x) >= 2 and not any(c in "@:/\\{}<>" for c in x)


def features(t: str, a: int, b: int, proposals: list[Finding], views: Views) -> Vector:
    left = t[max(0, a - 68) : a]
    right = t[b : b + 60]
    v = t[a:b]
    words = v.split()
    single = int(len(words) == 1)
    wide = int(len(t) >= 150)
    contacts = [h for h in proposals if a < h.end and h.start < b]
    exact = any(h.start == a and h.end == b for h in contacts)
    shape: list[float] = [
        v.istitle(),
        v.isupper(),
        v.islower(),
        v[0].isupper(),
        v[-1].isalpha(),
        all(w[0].isupper() for w in words),
        any(c.isdigit() for c in v),
        "-" in v,
        "&" in v,
        "." in v,
        "," in v,
        "'" in v or "’" in v,
        len(v) <= 3,
        len(v) <= 6,
        single,
        len(words) == 2,
        len(words) >= 3,
        len(words) > 4,
        wide,
        len(t) < 70,
        len(t) > 300,
        not left.strip(),
        not right.strip(),
        len(left) < 12,
        len(right) < 10,
        left.rstrip().endswith((":", "=", "|")),
        right.lstrip().startswith((":", "=", "|")),
        speaker(t, a, b),
        bool(FIELD.search(left)),
        private(left),
        bool(LABEL.search(left)),
        bool(GREETING.search(left)),
        bool(LEGAL.search(v)),
        bool(GENERIC.search(left + " " + right)),
        bool(DEAL.search(left)),
        bool(DEAL.search(right)),
        bool(contacts),
        exact,
        any(h.kind == "ORG" for h in contacts),
        any(h.kind == "PERSON" for h in contacts),
        any(h.kind not in NAMES for h in contacts),
        any(h.start < a or h.end > b for h in contacts),
        min(1.0, len(v) / 24),
        min(1.0, len(t) / 450),
    ]
    for q in views:
        shape.extend(evidence(q, a, b, single, wide))
    return np.asarray(shape, dtype=np.float32)


def proposals(t: str, prior: list[Finding], groups: Views) -> list[tuple[int, int]]:
    boxes = {(x.start, x.end) for x in prior if x.kind in NAMES}
    for view in groups:
        for h in view:
            if TYPES[h.label] in NAMES and h.score >= 0.095:
                boxes.add((h.start, h.end))
    return sorted((a, b) for a, b in boxes if eligible(t, a, b))


# Context predicates, no candidate-name dictionaries.
PRE = re.compile(
    r"(?i)\b(?:offer|quote|order|agreement|arrangement|invoice|receipt|purchase|work|job|"
    r"contract|project|bid|credit|buyer|refund|payment|donation|discount|order|service|"
    r"funding|letter|agent|client|deal|appointment|obligation|complaint|employment|claim|"
    r"salary|cheque|representative|enquiry|assignment|relationship|tender|e-?mail|"
    r"message|statement|package|parcel|notice|return|copy|"
    r"gift)\b[\w\s,/-]{0,23}\b(?:with|by|at|to|from|of|for|on|against|via)\s+$"
)
VERB = re.compile(
    r"(?i)\b(?:contact|notify|engage|retain|select|choose|telephone|approach|join|"
    r"appoint|nominate|pay|call|charge|invoice|refund|hire|quote|ask|email|mail|tell|"
    r"meet|write|assign|welcome|invite|visit|commission|introduce|support|thank|"
    r"interview|represent|employ|work for|sue|bill|recommend|accept|reserve|consult|"
    r"ring)(?:e?d|s|ing)?\s+$|\b(?:chose|paid|hired|met|told|wrote|sent|working for|"
    r"spoke to|spoke with|represents)\s+$"
)
SUBJECT = re.compile(
    r"(?i)^\s+(?:accept(?:s|ed)?|emailed|called|answer(?:s|ed)?|submits?|submitted|sent|"
    r"signed|supplies|supplied|pays?|paid|deliver(?:s|ed)?|billed|offered|provided|"
    r"contributed|ordered|requested|returns?|forwarded|negotiated|wrote|agreed|replied|"
    r"confirmed|visited|shipped|owes?|invoiced|charged|notified|delayed|purchased|"
    r"represents|thanked|issued|is our|is the (?:client|author|supplier|customer))\b"
)
HEADING = re.compile(
    r"(?i)\b(?:called|marked|entitled|titled|labelled|named|reads|shows?|press|select|"
    r"click|tick|use|check|load|choose|open|read|chapter|step|lesson|topic|part|option|"
    r"headline|page|phrase|heading|label|section|button|field|column|product|device|"
    r'brand|picture|file|folder)\s*["“‘:=/-]*\s*$'
)
ROLE = re.compile(
    r"(?i)\b(?:trade name|business name|business|employee|recipient|vendor|contractor|"
    r"assignee|counterparty|agent|customer|person|organization|organisation|legal entity|"
    r"firm|buyer|seller|landlord|payee|employer|author|supplier|representative|client|"
    r"payer|manufacturer|partner|shipper|sender|company|patient|driver|consultant|"
    r"technician|signatory|approver|worker|attendee|designer|manager|director|insurer|"
    r"tenant|officer|lender|name)\s*(?:[:=,/|>–—-]|\bis\b|\bwas\b)?\s*$"
)


def embedded(model: Encoder, t: str, a: int, b: int) -> Vector:
    left, right = window(t, a, b)
    v = t[a:b]
    vec = model.context(left, v, right)
    fmt = [
        v.islower(),
        v.isupper(),
        v.istitle(),
        len(v.split()) == 1,
        len(v.split()) == 2,
        len(v.split()) > 2,
        "." in v,
        "&" in v,
        "-" in v,
        not left.strip(),
        not right.strip(),
        bool(FIELD.search(left)),
        left.rstrip().endswith((":", "=", "|")),
        right.lstrip().startswith((":", "=", "|")),
    ]
    return np.concatenate([*vec, np.array(fmt, dtype=np.float32)])


def extended(t: str, a: int, b: int, old: list[Finding], views: Views, model: Encoder) -> Vector:
    f = features(t, a, b, old, views)
    left, right = window(t, a, b)
    flags = [bool(p.search(left)) for p in (PRE, VERB, HEADING, ROLE)] + [
        bool(SUBJECT.search(right))
    ]
    seen: list[float] = []
    vector: list[float] = []
    for group in views:
        v = [
            max(
                [0.0]
                + [m.score for m in group if m.start == a and m.end == b and TYPES[m.label] == k]
            )
            for k in ("PERSON", "ORG")
        ]
        seen.append(max(v))
        vector.extend([max(v) * 3.0, (v[0] - v[1]) * 2.0])
    low = min(seen)
    vector.extend(
        [
            low * 4.0,
            abs(seen[0] - seen[1]) * 3.0,
            2.0 * (low > 0.4),
            2.0 * (low > 0.65),
            1.0 * t[a:b].istitle() * (low > 0.5),
            2.0 * (left.strip() == "" and right.strip() == ""),
        ]
    )
    for hint in flags:
        vector.extend([1.5 * hint, hint * low * 3.0])
    x = embedded(model, t, a, b)
    return np.concatenate((f, np.asarray(vector, dtype=np.float32), x))
