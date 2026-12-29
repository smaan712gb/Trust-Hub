"""Local payment cues. No raw amount is an input to the sentence encoder."""

from __future__ import annotations

import math
import re

import numpy as np
from numpy.typing import NDArray

from trusthub.vault.resolvers import Finding

from ._fields import private
from ._models import Encoder

ISO = (
    r"(?:USD|EUR|JPY|CNY|RMB|CAD|SGD|AUD|NZD|HKD|GBP|MYR|INR|CHF|MXN|KRW|PHP|NGN|KES|"
    r"ZAR|AED|PLN|BRL|SEK|TWD|VND|THB|IDR|DKK|NOK|RON|ILS|TRY|PKR)"
)
SIGN = r"(?:[£$€¥₹₦₱₩₫฿]|(?:US|CA|HK|NZ|AU|NT|S|R|A|C)\$)"
N = (
    r"(?:\d{1,3}(?:[,\u202f\u00a0]\d{3}){1,5}(?:\.\d{1,4})?|"
    r"\d{1,3}(?:\.\d{3}){1,5}(?:,\d{1,2})?|\d{1,16}(?:[.,]\d{1,4})?)(?:[km]|"
    r"[ \t]+(?:million|thousand|billion))?"
)
MONEY = re.compile(
    r"(?<![\w$€£#@])(?<!\d[.,])(?:(?:" + SIGN + "|" + ISO + r")[ \t]{0,3}" + N + "|"
    r"" + N + r"[ \t]{0,3}(?:" + ISO + r"|dollars?|pounds?|euros?|rupees?|yuan|[€£¥]))(?![\w/]|"
    r"[.,]\d)",
    re.I,
)
SPLIT = re.compile(r"(?:\s*[\r\n;!?]+\s*|(?<!\d)\.\s+|(?<=\d)\.(?=\s|$))")

# Bound the decision to one service, product, record, or sentence.
EDGE = re.compile(
    r"(?:(?<!\d)[.,]\s+|(?<=\d)\.\s+|[\n;!?|]|,\s+(?:but|while|although|however|"
    r"whereas)\b)",
    re.I,
)
PERSONAL = re.compile(
    r"(?i)\b(?:i|me|my|mine|he|him|his|she|her|hers|we|our|us|you|your|yours|their|them|"
    r"client|claimant|customer|employee|employer|worker|patient|resident|applicant|"
    r"member|subscriber|borrower|lender|tenant|recipient|owner|contractor|manager|"
    r"beneficiary|seller|buyer)\b"
)
HELD = re.compile(
    r"(?i)\b(?:confidential|privately|private|personal|paystub|payslip|paycheck|payroll|"
    r"statement|outstanding|overdue|delinquent|arrears|salary|salaries|savings|stipend|"
    r"alimony|inheritance|severance|settlement|child support|pension|compensation|income|"
    r"expenses?|debts?|bonuses?|bonus|surcharge|account balance|due now|total due|"
    r"amount due|balance due|bill due|to pay|past due|agreed|negotiated|take[ -]home)\b"
)
ACTUAL = re.compile(
    r"(?i)\b(?:paid|spent|gave|pays|deducted|credited|remitted|invoiced|billed|earned|"
    r"earns|owe[sd]?|withdrew|withdrawn|transferred|withdrawal|received|collected|"
    r"settled|reimbursed|charged|debited|sent|accepted|donated|deposited|refunded|"
    r"advanced|awarded|purchased|sold to|repaid|approved|borrowed|loaned|elected|saved|"
    r"debit of|autopay|out of pocket|deposit of|agreed on|received from|payment from|"
    r"balance of|left to pay|invoice|receipt)\b"
)
GENERIC = re.compile(
    r"(?i)\b(?:all|always|anyone|everyone|normally|usually|suggested|list price|maximum|"
    r"minimum|public|published|displayed|posted|catalog\w*|advertis\w*|market|median|"
    r"average|commonly|typical\w*|policy|limit|statutory|national|by law|regulation|"
    r"rates?|statistics|survey|standard|general|sample|demo|textbook|exercise|assume\w*|"
    r"hypothetical|training|model|fictional|illustrative|tutorial|example|for sale|"
    r"brochure|membership|website|available|as low as|coupon|starting at|per (?:customer|"
    r"box|entry|person|unit|item|participant)|ticket\w*|retail|up to|for as little|"
    r"discount code|on sale|scholarship|contest|prizes?|grant|competition)\b"
)
PRIVATE_PREFIX = re.compile(
    r"(?i)\b(?:confidential|private|personal|payroll|receipt|paystub|invoice|balance due|"
    r"salary|member id|patient id|account number|employee id|tax return|claim no|"
    r"billing statement)\b"
)
DEAL = re.compile(
    r"(?i)\b(?:transfer|negotiated|approved|payment|paid|reimbursement|charge|rent|"
    r"balance|award|price|discount|credit|refund|salary|bill|loan|invoice|earnings|"
    r"purchase|deductible|fee|repay|debit|funds?|check|total|amount|tuition|allowance|"
    r"cost|quote|receiv\w*|insurance|compensation|cash|tax|payout|repairs?|deposits?)\b"
)


def classify(t: str, m: re.Match[str]) -> int:
    """Return 1 for likely private, -1 only for explicitly generic, else 0."""
    a, b = m.span()
    left = t[max(0, a - 142) : a]
    right = t[b : b + 96]
    p = EDGE.split(left)[-1][-110:]
    q = EDGE.split(right)[0][:84]
    if MONEY.search(p):
        p = MONEY.split(p)[-1]
    if MONEY.search(q):
        q = MONEY.split(q)[0]
    near = p + " @ " + q
    private = PRIVATE_PREFIX.search(MONEY.split(left)[-1]) is not None
    actor = PERSONAL.search(near) is not None
    paid = ACTUAL.search(near) is not None
    generic = GENERIC.search(near) is not None
    personal = HELD.search(near) is not None
    if (
        actor
        and paid
        or private
        and (
            not generic
            or re.search(
                r"(?i)\b(?:confidential|personal|private|paystub|payroll)\b", MONEY.split(left)[-1]
            )
        )
    ):
        return 1
    if private:
        return 0
    if generic:
        if paid or actor or personal:
            return 0
        return -1
    if (
        personal
        or paid
        or actor
        and (DEAL.search(near) or re.search(r"\b(?:was|came to|is|of|for|at|got|had)\s*$", p, re.I))
    ):
        return 1
    return 0


def contexts(t: str, a: int, b: int) -> tuple[str, str]:
    left = t[max(a - 162, 0) : a]
    right = t[b : b + 122]
    local_left = SPLIT.split(left)[-1][-102:]
    local_right = SPLIT.split(right)[0][:84]
    # Keep a preceding line only for short labelled table rows.
    if len(local_left.strip()) + len(local_right.strip()) < 16:
        local_left = " ".join(SPLIT.split(left)[-2:])[-98:]

    def clean(s: str) -> str:
        s = MONEY.sub(" price ", s)
        return " ".join(re.sub(r"\d+(?:[.,]\d+)*", "3", s).split())

    p = clean(local_left)
    q = clean(local_right)
    return p, q


PUBLIC = re.compile(
    r"(?i)\b(?:prize|awards?|competition|advertis\w*|public|open to|tickets?|retail|tour|"
    r"on sale|all (?:visitors|users|orders|plans|passengers|teams?|new|flights|attendees|"
    r"entrants|customers|students|participants|members)|everyone|membership|universal|"
    r"anyone|generally|normally|usual\w*|common|catalog\w*|standard|sample|demo\w*|"
    r"examples?|training|price(?:s)?|pricing|charges? (?:an?|the) |lists?|maximum|"
    r"minimum|average|median|statute|by law|national|regional|policy|typically|rate\w*|"
    r"research|scholarship\w*|starts? (?:from|at)|starting (?:from|at)|per (?:person|"
    r"entry|item|unit|month|student|night|page|square|visitor|box)|as (?:little|low) as|"
    r"on (?:the |our )?(?:site|website|homepage)|shop|markets?|sells?|sold|coupons?|"
    r"classroom|calculator|tutorial|grant\w*|suggested donation|available (?:from|for)|"
    r"brochures?|model (?:case|account)|hypothetical|assume|up to)\b"
)
PRIVATE = re.compile(
    r"(?i)\b(?:your|yours|i|my|mine|her|his|their|we paid|we owe|owed|overdue|"
    r"outstanding|receive[d]?|accepted|accepts|approved|charged|settled|secret|"
    r"confidential|privately|account number|invoice|receipt|delinquent|tax return|"
    r"paystub|payslip|personnel|Employee ID|balance due|charged to|passbook)\b"
)
CONFLICT = re.compile(
    r"(?i)\b(?:personal|our|your|my|employee|client|patient|buyer|specific|private|"
    r"individually|actually|negotiated|contracted|refund|bonus|charged|gave|paid|"
    r"paid for|owes?|owing|deposit|settlement|reimburs\w*|debit(?:ed)?|credit(?:ed)?|"
    r"payroll|bill|insurance|order no|total due)\b"
)
PRIVATE_LEDGER = re.compile(
    r"(?i)\b(?:private|personal|payroll|paystub|paycheck|payslip|confidential|"
    r"beneficiary|billing statement|employee|claimant|patient|invoice|"
    r"statement of account|amount owed|outstanding balance)\b"
)
PAYROLL_ROW = re.compile(
    r"(?i)\b(?:wages?|pay|bonus|salary|deductions?|tips?|reimbursement|earnings?|pension|"
    r"benefits?|overtime|expenses?|mileage|severance|cash advance|commission|"
    r"compensation|tax withheld|net amount)(?:\s+(?:due|paid|received|owed|"
    r"total))?\s*[:=|/-]?\s*$"
)


def _payment_signal(model: Encoder, w: NDArray[np.float64], text: str, a: int, b: int) -> float:
    x = model.payment(*contexts(text, a, b))
    # Only cutoffs .02 and .92 are used. Avoid large arguments to exp.
    z = float(x @ w[:-1] + w[-1])
    if not math.isfinite(z):
        raise ValueError("Invalid amount score")
    return 1.0 / (1.0 + math.exp(-min(60.0, max(-60.0, z))))


def _evidence(text: str, a: int, b: int) -> tuple[bool, bool]:
    """Identify price cues in the original clause, before feature normalization."""
    left = text[max(0, a - 170) : a]
    current = MONEY.split(EDGE.split(left)[-1])[-1]
    part = current + " " + MONEY.split(EDGE.split(text[b : b + 100])[0])[0]
    public = bool(PUBLIC.search(part) or GENERIC.search(part))
    label = bool(PAYROLL_ROW.search(current))
    strong = bool(
        re.search(r"(?i)\b(?:private|confidential|personal|paystub|payroll)\b", current) or label
    )
    earlier = bool(PRIVATE_LEDGER.search("\n".join(left.splitlines()[-5:])))
    restricted = strong or (not public and (earlier or bool(HELD.search(part))))
    return restricted, public


def amounts(
    text: str,
    base: list[Finding],
    hard: list[Finding],
    model: Encoder,
    coefficients: NDArray[np.float64],
) -> list[Finding]:
    """Resolve monetary expressions atomically. Never remove fixed pattern hits."""
    keep = base.copy()
    for i, match in enumerate(MONEY.finditer(text)):
        if i >= 60:
            break
        a, b = match.span()
        if b - a > 45 or any(h.start < b and a < h.end for h in hard):
            continue
        contacts = [h for h in keep if h.start < b and a < h.end]
        end = text[b : b + 1] == "." and (b + 1 == len(text) or text[b + 1].isspace())
        if any(
            h.kind not in ("AMOUNT", "NUMBER")
            or h.start < a
            or (h.end > b and (not end or h.kind != "AMOUNT" or h.end != b + 1))
            for h in contacts
        ):
            continue
        covered = any(h.start == a and h.end >= b for h in contacts)
        restricted, public = _evidence(text, a, b)
        choice = classify(text, match)
        if restricted or choice > 0:
            if not covered:
                keep.append(Finding(a, b, "AMOUNT", "private-payment"))
            continue
        score = None
        if not covered:
            score = _payment_signal(model, coefficients, text, a, b)
            if score >= 0.92 and choice >= 0:
                keep.append(Finding(a, b, "AMOUNT", "private-payment"))
                continue
        if not (public and contacts):
            continue
        if any(
            a - 48 < x.end and x.start < b + 48 and x.kind not in ("DATE", "NUMBER", "AMOUNT")
            for x in hard
        ):
            continue
        left, right = contexts(text, a, b)
        near = left + " amount " + right
        # The statistical head may recognize a price. It cannot authorize
        # omission without a separate indication in the original text.
        if choice >= 0 and (private(left) or PRIVATE.search(near) or CONFLICT.search(near)):
            continue
        if score is None:
            score = _payment_signal(model, coefficients, text, a, b)
        if choice < 0 or score < 0.020:
            keep = [x for x in keep if x not in contacts]
    return keep
