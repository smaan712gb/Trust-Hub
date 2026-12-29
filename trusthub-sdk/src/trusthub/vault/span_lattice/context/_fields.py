"""Explicit field boundaries and narrow exclusions for optional measurements."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date

from trusthub.vault.resolvers import Finding

# At most one field separator or a newline. Do not join distant labels and codes.
SEP = r"(?:[ \t]{0,9}(?:[:#=|]|\r?\n|—|–)[ \t]{0,9}|[ \t]{1,9})"
TAG = r"(?:no\.?|num(?:ber)?|id|ref(?:erence)?|code|#)"
GOV = (
    r"(?:dln|(?:driver(?:'s)?|driving)[ \t]+licen[cs]e|permit|passport|national id|"
    r"identity card|id card|documento de identidade|cartão de cidadão)"
)
CUST = r"(?:customer|membership|subscriber|tenant|member|client|policyholder|patient|passenger)"
VEND = r"(?:supplier|vendor|provider|service partner|contractor)"
REF = r"(?:tracking|case|claim|matter|file|incident|docket|application|ticket|request|reference)"
LABELS = re.compile(
    r"\b(?:(?P<GOVID>" + GOV + r")(?:[ \t]+" + TAG + r")?|"
    r"(?P<VENDORID>" + VEND + r")[ \t]+" + TAG + r"|"
    r"(?P<CUSTOMERID>" + CUST + r")(?:[ \t]+" + TAG + r")?|"
    r"(?P<CASE>" + REF + r")(?:[ \t]+" + TAG + r")?)" + SEP,
    re.I,
)
# Upper-case reference blocks can be followed by numeric groups but never
# consume an unlabelled word. Keep terminal sentence punctuation out.
CODE = re.compile(
    r"(?:(?:[0-9][ \t]){2,7}[0-9](?:[ \t]?[./*-][ \t]?[A-Z][ \t]?[./*-][ \t]?(?:"
    r"[0-9][ \t]){1,7}[0-9])?"
    r"|[A-Z0-9]{1,16}(?:[./*-][A-Z0-9]{1,14}){0,4}(?:[ \t][0-9]{2,6}){0,3})"
    r"(?![\w/*-]|[.]\w)"
)
BIRTH = re.compile(
    r"\b(?:d\.?o\.?b\.?|date of birth|birth date|birthdate|born(?: on)?|"
    r"fecha de nacimiento|date de naissance)"
    + SEP
    + r"(?P<val>(?:19|20)[0-9]{2}[-/][0-9]{1,2}[-/][0-9]{1,2})(?![\w/-])",
    re.I,
)
BANK = re.compile(
    r"\b(?:sort[ -]?code|bank routing|routing(?: (?:number|code|no\.?))?|BACS(?: routing| code)?)"
    + SEP
    + r"(?P<val>[0-9]{2}(?P<sep>[- ])[0-9]{2}(?P=sep)[0-9]{2})(?![\w/-])",
    re.I,
)
# The two groups in a bank table are a sort code and a local account.
PAIR = re.compile(
    r"(?<![\w/-])(?P<val>[0-9]{2}-[0-9]{2}-[0-9]{2})[ \t]{0,4}/[ \t]{0,4}[0-9]{8}(?!\w)"
)
IN_BANK = re.compile(
    r"(?i)\b(?:gb|uk|britain|banks?|payment|acct|account|remittance|transfer|payroll|"
    r"bacs)\b"
)
EXPIRY = re.compile(
    r"\b(?:exp\.?|expir(?:es|y|ation)(?: date)?|valid (?:thru|through|to|until)|"
    r"good (?:to|until)|until|till|runs out)"
    + SEP
    + r"(?P<val>(?:0?[1-9]|1[012])(?:[ /.-]| of )(?:20)?\d{2})(?![\w/-]|[.]\d)",
    re.I,
)
PAYMENT = re.compile(
    r"(?i)\b(?:card(?:holder)?|credit|debit|payment method|visa|mastercard|cv[c2v]+|amex|"
    r"expiry on file)\b"
)
OTHER = re.compile(
    r"(?i)\b(?:rebate|coupon|special offer|admission|paper|token|hold|tax|lease|pass|"
    r"badge|lock|conference|page|permit|tour|contract|passport|season|award|message|"
    r"promotion|discount|voucher|gift card|sale|grant)\b"
)


def anchored(t: str) -> Iterator[Finding]:
    if len(t) > 32768:
        return
    seen: set[tuple[int, int]] = set()

    def result(a: int, b: int, kind: str | None) -> Iterator[Finding]:
        if (a, b) in seen or b <= a or kind is None:
            return
        seen.add((a, b))
        yield Finding(a, b, kind, "labelled-field")

    for m in LABELS.finditer(t):
        v = CODE.match(t, m.end())
        if v is None:
            continue
        txt = v[0]
        count = sum(c.isdigit() for c in txt)
        if len(txt) > 46 or count < 1 or len(txt) < 4:
            continue
        if count < 2 and not re.fullmatch(r"[A-Z]{2,8}[-/]\d", txt):
            continue
        # A bare noun next to a quantity is insufficient evidence for an ID.
        if not re.search(r"[A-Z/*-]", txt) and not re.search(
            r"(?i)\b(?:id|code|no|number|ref|reference|dln)\b", m[0]
        ):
            continue
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", txt):
            continue
        yield from result(*v.span(), m.lastgroup)
    for m in BIRTH.finditer(t):
        try:
            date(*map(int, re.split("[-/]", m["val"])))
        except ValueError:
            continue
        yield from result(*m.span("val"), "DOB")
    for m in BANK.finditer(t):
        yield from result(*m.span("val"), "ROUTING")
    for m in PAIR.finditer(t):
        lead = t[max(0, m.start() - 64) : m.start()].split("\n")[-1]
        if IN_BANK.search(lead):
            yield from result(*m.span("val"), "ROUTING")
    for m in EXPIRY.finditer(t):
        lead = t[max(0, m.start() - 74) : m.start()]
        if PAYMENT.search(lead) and not OTHER.search(lead):
            yield from result(*m.span("val"), "CARDINFO")


def contact(u: Finding, v: Finding) -> bool:
    return u.start < v.end and v.start < u.end


_ID = re.compile(
    r"(?i)\b(?:routing(?: number)?|aba|bank code|transit number|sort code|passport|ssn|"
    r"account|acct|driver.s licen[sc]e|personal (?:number|id)|tax id|license number|"
    r"insurance id|member id|medical record|patient no)\b"
)
_BIRTH = re.compile(r"(?i)\b(?:birth(?:day|date)?|born|dob|d\.o\.b|bday)\b")
_CARD = re.compile(
    r"(?i)\b(?:card(?:holder)?|valid thru|security code|expir\w*|cv[cv]\d?|cvc|"
    r"verification digits|valid to|expires?|last (?:four|4)|valid until)\b"
)
_STRONG = re.compile(
    r"(?i)\b(?:patient|payroll|phone|mobile|bank|account|identity|social security|PIN|"
    r"password|passcode|authentication|member id|tax|routing|invoice|customer id|"
    r"reference no|employee id|citizen|resident|medical record|wire|security number|"
    r"national id|DOB|birth|date of birth)\b"
)


def private(left: str) -> bool:
    return any(rx.search(left) for rx in (_ID, _BIRTH, _CARD, _STRONG))


FIELD = re.compile(
    r"(?i)\b(?:name|company|contact|tenant|vendor|owner|signed|person|agent|sender|"
    r"recipient|policyholder|passenger|patient|client|customer|employer|employee|bank|"
    r"dob|birth|credit|account|id|case|secret|security|visa|tax|licen[cs]e|passport|code|"
    r"mobile|password|ssn|salary|claim|invoice|card|record|routing)\s*(?:no\.?|"
    r"number)?\s*[:#.=-]?\s*$"
)


def window(text: str, a: int, b: int) -> tuple[str, str]:
    left = text[max(0, a - 93) : a]
    right = text[b : b + 85]
    # Include the first character of the value in the zero-width lookahead.
    # Otherwise "Hint. Winter" does not split when Winter is our focus.
    left = re.split(r"[\n;!?]|\.\s+(?=[A-Z])", left + text[a])[-1][:-1]
    right = re.split(r"[\n;!?]|\.\s+(?=[A-Z])", right)[0]
    return left, right


PRIVATE = re.compile(
    r"(?i)\b(?:name|contact|patient|client|customer|member|employee|birth\w*|dob|born|"
    r"naissance|personal|identification|subscriber|home|personnel|SSN|policy|passport|"
    r"licen[cs]e|insurance|payroll|transaction|routing|invoice|account|bank|salary|tax|"
    r"visa|debit|credit|card|driver|beneficiary|sort code|receipt|private|confidential|"
    r"mobile|phone|verification|mail|password)\b"
)
SEP_META = r"[\s.:#|=,-]{1,8}$"
DATE_TAG = re.compile(
    r"(?i)\b(?:release (?:date|schedule)|publication date|date of publication|"
    r"published(?: on)?|date de publication|discovery date|date of discovery|"
    r"first appeared on|date (?:the |of the )?(?:archive|museum|library|park|"
    r"exhibit) opened|edition (?:date|number)|public event date|public holiday)" + SEP_META
)
CARTON = re.compile(
    r"(?i)\b(?:units? in stock|quantity in stock|print run|inventory (?:batch|quantity)|"
    r"catalog(?:ue)? (?:no|number)|model|model number|part|part number|batch|revision|"
    r"section|chapter|figure|table|slide|rack|shelf|capacity|length|duration|runs for|"
    r"version|page count|series|isbn(?:-1[03])?|eissn|issn)" + SEP_META
)
VALUE = re.compile(r"(?:[A-Z]{1,6}[ /-]?)?\d[ \d.A-Z/-]{0,28}\d")
CAL = re.compile(r"[12]\d{3}-\d\d-\d\d")
CLOCK = re.compile(r"(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d")
LOG = re.compile(r"(?i)\b(?:INFO|WARN|DEBUG|ERROR|TRACE|FATAL|NOTICE)\s+\d{4}-\d\d-\d\d[ T]$")


def metadata(t: str, h: Finding, hard: list[Finding]) -> bool:
    if h.kind not in ("NUMBER", "DATE"):
        return False
    a, b = h.start, h.end
    if b - a > 34 or (a and t[a - 1].isalnum()) or (t[b : b + 1].isalnum()):
        return False
    if any(hh.start < b and a < hh.end for hh in hard):
        return False
    raw = t[a:b]
    pre = t[max(a - 86, 0) : a]
    if CLOCK.fullmatch(raw) and LOG.search(pre):
        return True
    if PRIVATE.search(pre + " " + t[b : b + 27]):
        return False
    if DATE_TAG.search(pre) and CAL.fullmatch(raw):
        try:
            date.fromisoformat(raw)
        except ValueError:
            return False
        return True
    if not VALUE.fullmatch(raw) or CAL.fullmatch(raw) or not CARTON.search(pre):
        return False
    if re.fullmatch(r"\d{4,6}", raw) and re.search(r"(?i)\b(?:batch|rack|shelf|part)\b", pre):
        return (
            re.search(
                r"(?i)\b(?:inventory|warehouse|stock|units?|pallet)\b", pre + " " + t[b : b + 36]
            )
            is not None
        )
    return len(raw) <= 9 or re.search(r"(?i)\b(?:isbn|issn)", pre) is not None


VAT = re.compile(
    r"(?<![\w@])(?:ATU\s?\d{8}|(?:GB|DE|ES|EE|FR|PT|CZ|EL|NL)\s\d{9}|(?:DK|LU|SI|HU|MT|"
    r"FI)\s\d{8}|(?:PL|SK|BE)\s\d{10}|(?:IT|LV|HR)\s\d{11}|(?:SE)\s\d{12})(?!\w)"
)
FILING = re.compile(
    r"(?i)\b(?:docket|affaire|cause|case|proceeding|file|application|référence|notice|"
    r"appeal|reference|record|hearing)(?:\s+(?:n[o°]|numéro|number|"
    r"id))?[ \t.:#=-]{1,5}([a-z]{1,5}[ \t]\d{1,6}[/\-]\d{3,8})(?![\w/-])"
)
SUFFIX = re.compile(
    r"(?i)(?:\b(?:co|ltd|inc|corp|gmbh|llp|sarl|ltda|llc|plc|bros|pty|ag)|\b[spl]\.[a-z])$"
)
MORE = re.compile(r"(?:\.(?:[a-zA-Z]\.)?|(?:\.[a-zA-Z]){1,2}\.)(?=$|[\s;,)\]!?])")
LOC = re.compile(
    r"(?i)(?<!\w)\d{1,5}[a-z]?(?:[-/]\d{1,5})?(?:[ \t]+[\w'.-]+){1,6}[ \t]+(?:avenue|ave|"
    r"place|plaza|street|st|rd|road|parade|court|drive|lane|circle|crescent|mews|"
    r"boulevard|blvd|parkway|terrace|trail|close)\b"
)
DIST = re.compile(
    r"(?i)^(?:[kcmµnu]?m|[km]g|miles?|k?hz|k?wh|kmh|km/h|mph|meters?|metres?|yards?|feet|"
    r"lbs?|oz|lb|inches|mb|gb|gib|mib|kib|kbps|mbps|gbps|milliseconds?|minutes?|"
    r"kilometers?|centimetres?|liter[s]?|litre[s]?)$"
)
QTY = re.compile(r"(?:^|\s)[-+]?\d{1,6}(?:[.,]\d{1,5})?\s*$")
TECH = re.compile(
    r"(?i)\b(?:console|modem|uart|baud|serial(?: port)?|speed)(?: is| at| rate)?[\s,:=-]+$"
)
ELAPSED = re.compile(
    r"(?i)\b(?:elapsed|duration|runtime|progress|time remaining|processing time|uptime|"
    r"running time)\s*[:=]?\s*$"
)
STAMP = re.compile(
    r"(?i)\b(?:crc(?:16|32|64)?|checksum|digest|pixel (?:color|colour)|"
    r"hex(?:adecimal)? (?:color|value))\s*[:=]?\s*$"
)


def measurements(t: str, h: Finding, hard: list[Finding]) -> bool:
    a, b = h.start, h.end
    if h.rule not in ("span-lattice", "any-code", "any-spaced-number"):
        return False
    if any(contact(h, x) for x in hard):
        return False
    left = t[max(0, a - 85) : a]
    right = t[b : b + 28]
    v = t[a:b]
    if private(left) or PRIVATE.search(left + " " + right) or FIELD.search(left):
        return False
    if DIST.fullmatch(v) and QTY.search(left) and (not right or not right[0].isalnum()):
        return True
    if h.kind != "NUMBER":
        return False
    if (
        TECH.search(left)
        and v.isdecimal()
        and re.match(r"(?i)\s+(?:[5-8][NEMS][12]|baud|bits?/s|bps)\b", right)
    ):
        return True
    if ELAPSED.search(left) and re.fullmatch(r"\d{1,3}:[0-5]\d:[0-5]\d", v):
        return True
    return bool(
        STAMP.search(left) and re.fullmatch(r"[A-Fa-f0-9]{6,12}", v) and re.search("[a-fA-F]", v)
    )


def additions(t: str, earlier: list[Finding]) -> Iterator[Finding]:
    for pat, group, kind in ((VAT, 0, "TAXID"), (FILING, 1, "CASE"), (LOC, 0, "ADDRESS")):
        for m in pat.finditer(t):
            a, b = m.span(group)
            yield Finding(a, b, kind, "whole-field")
    for h in earlier:
        if h.kind != "ORG":
            continue
        suffix = SUFFIX.search(t[h.start : h.end])
        dot = MORE.match(t, h.end)
        if suffix and dot:
            yield Finding(h.start, dot.end(), "ORG", "whole-suffix")


def guarded(t: str, current: list[Finding]) -> list[Finding]:
    seen = {(h.start, h.end) for h in current}
    for h in additions(t, current.copy()):
        if (h.start, h.end) in seen:
            continue
        if any(contact(x, h) and (x.start < h.start or x.end > h.end) for x in current):
            continue
        seen.add((h.start, h.end))
        current.append(h)
    return current
