"""Fit a semi-Markov model on invented practice documents only."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from trusthub.vault.resolvers import PatternResolver
from trusthub.vault.span_lattice._fields import fields
from trusthub.vault.span_lattice._segments import KIND, records, spans

CORPUS = Path(__file__).resolve().parent / "corpus"


def load(omit):
    """Fixed practice split. Set D is reserved for the diagnostic pass."""
    keys = [key for key in "abc" if key != omit]
    return [
        d
        for key in keys
        for d in json.loads(
            (CORPUS / f"set_{key}.json").read_text(encoding="utf-8").replace("<join>", "")
        )
    ]


# Extra invented practice records. Square brackets indicate a person,
# braces a business. Unmarked records are deliberate negative examples.
PRACTICE = """\
Agent called [Olin Mariset] on arrival. [Olin] asked for a reminder next week.
The first name is [Fenri]. His preferred phone is temporarily out of service.
Please add [Lavine] and [Kolva] to the list of passengers.
Call [Alne Roake] on Monday.
Custodian [Ono] signed for her son, [Vesmir].
her brother [qellan] came in with the receipt today
please talk to [ireni stok] before you run it again
[rotha] can no longer sign for [hezal].
Mail goes to [E. Yaro], care of {Asterlo Drafting}.
Visit confirmed by [Kelm] at the front desk.
Spoke with [Zaru]. No matching record on file.
[Fera Delven] told me the invoice belongs to {Cedar Yard Signs}.
Where can I find the order for [Nevrail]?
[Emlyn P. Iveron] reported a late shipment.
Direct deposit setup for [YANDA FOXLEY] at {GLEANFORD INC}.
OWNER [PERO MINVEL] DEPT RETAIL
[Hillen, Miri] | Teacher | Temporary
[Verlen] | [Ora] | Pending review
[OLU] | [MARVEI] | active
FIRST | LAST | NOTES
Customer surname [Korren], given [Vian].
Requested by [Leroi] / assigned to [Tianzo].
[Risa] and [Antha] have different mailing addresses.
Dr. [Farik Al-Dolen] approved the revised booking.
Parent [Osa] and dependent [Jevan] attended.
Member [Pilo] paid by check. Ship to [Ilo Runnel].
[MELQ] | [HASKIN] | Reissue
One more call for [Dovi] this afternoon.
[pervin oll] | [seba oll] | age shown in months
Reassigned to [Darra Le-Venn] by {Ovira Food Cooperative}.
Please call [Marlie] at {Terra Loom LLC} regarding this balance.
Vendor is {Belden Arch Works}, no secondary contacts.
Billing contact [Aniel] at {Evenshore & Gale}.
Legal entity {Mower Point Shipping}. Business name on old checks differs.
The invoice from {Feralite} looks correct.
employer changed to {keen valley paper} in june
Account opened by {Birch & Ink Trading}. Previous signatory [Ozra Tilley].
{HALVEX DATA} wired the deposit on Tuesday.
Contract for {Varena Metal Supply} signed by [Yale Porrin].
{Risol Homes} / {Swiftbeam Oils}
From [Mazra] to [Yonne] re shipping.
Document No. | Day | Change | Department
Review Time and Date
Estimate of Benefits
Status of Application
Order Ready for Collection
User Guide for Online Filing
Summary of Account Activity
Example Invoice
Sales Tax and Total Due
Receipt for payment, please retain this copy.
Credit Card Statement
Delivery Address (Optional)
Emergency Contact Name
Bank Account Holder
Signature of Parent or Legal Guardian
Officer of the Court
Account Reconciliation Report
Name of Former Employer
Master Service Agreement
How To File an Appeal
Support Ticket Closed
Do you have a copy of the hearing notes?
Refund Pending. Try contacting support again on Friday.
General Intake Form
Income and Expenses
Holiday Closing Schedule
Late Payment Notice
Address line two is blank.
Contact Customer Service
Reimbursement Request
Contract Review
Savings Account Balance
Release Notes
Benefits Summary. The document is available online.
File Type, Description, Size
District Office Locations
Second Notice of Change
Paid in Full
Date of Service
Tax Year Ending
Expected Result
Customer Support Team
Online Order Status
End of Report
Verification Complete
For Internal Use Only
Please Retain a Copy for Your Records
Next Business Day
An urgent matter requires your attention.
Procedural History
Total Purchase Price
General Terms and Conditions
Network Maintenance
No changes were made today.
Any new issues should be reported through the portal.
The full list of requirements is available online.
If the wrong address is printed, contact the department.
The daily limit for online transfers has been reached.
Dates are shown in local time.
This system runs every evening after the nightly update.
How often should the supplier send a revised estimate?
All outstanding invoices now appear on the second page.
We have approved your request for a different plan.
Shipping is free for the rest of the week.
"""


def practice():
    for row in PRACTICE.splitlines():
        parts = []
        tags = []
        pos = 0
        for m in re.finditer(r"\[([^\]]+)\]|\{([^}]+)\}", row):
            value = m[1] or m[2]
            parts.extend([row[pos : m.start()], value])
            tags.append(dict(value=value, kind=KIND[int(m[2] is not None)]))
            pos = m.end()
        yield dict(text="".join(parts) + row[pos:], sensitive=tags)


def lines(documents):
    examples = []
    cnt = Counter()
    protected = set()
    for d in documents:
        text = d["text"]
        gold = [
            (m.start(), m.end(), KIND.index(x["kind"]))
            for x in d["sensitive"]
            if x["kind"] in KIND
            for m in re.finditer(re.escape(x["value"]), text)
        ]
        positive_words = set()
        background = set()
        for line in records(text):
            selected = []
            for lft, rgt, kind in sorted(gold, key=lambda z: z[0] - z[1]):
                if lft > line[-1].end or rgt < line[0].begin:
                    continue
                ids = [i for i, w in enumerate(line) if w.begin >= lft and w.end <= rgt]
                if not ids:
                    continue
                positive_words.update(line[i].lower for i in ids)
                lo, hi = min(ids), max(ids) + 1
                if any(lo < y and hi > x for x, y, _ in selected):
                    continue
                selected.append((lo, hi, kind))
            background.update(
                w.lower for w in line if w.form == "l" and len(w.lower) > 1 and w.role == "?"
            )
            examples.append((line, {(i, j): c for i, j, c in selected}))
        cnt.update(background - positive_words)
        protected.update(positive_words)
    # Common lower-case words help distinguish a line of prose from two
    # adjacent unrecognized names. Never export any labelled names.
    vocab = frozenset(
        w for w, n in cnt.items() if w not in protected and n >= 2 and len(w) < 21 and w.isalpha()
    )
    return examples, vocab


def variants(examples):
    """Vary only the surface casing, retaining the original group of each word."""
    for words, gold in examples:
        yield words, gold
        for mode in ("U", "l"):
            alt = [
                w._replace(form=("I" if mode == "U" else "i") if len(w.lower) == 1 else mode)
                for w in words
            ]
            if alt != words:
                yield alt, gold


def design(examples, vocab):
    all_rows = []
    counts = Counter()
    total = 0
    for row, (line, gold) in enumerate(examples):
        total += len(gold)
        for lo, hi, feats in spans(line, vocab):
            counts.update(feats)
            all_rows.append((row, lo, hi, feats, gold.get((lo, hi), -1)))
    keys = sorted(f for f, n in counts.items() if n >= 6)
    idx = {k: i for i, k in enumerate(keys)}
    nodes = [0]
    columns = []
    y = np.zeros((len(all_rows), 2), dtype=np.float64)
    starts = np.empty(len(all_rows), dtype=np.int32)
    stops = np.empty_like(starts)
    size = max(len(line) for line, _ in examples) + 1
    for i, (row, lo, hi, feats, target) in enumerate(all_rows):
        columns.extend(idx[k] for k in feats if k in idx)
        nodes.append(len(columns))
        if target >= 0:
            y[i, target] = 1.0
        starts[i] = row * size + lo
        stops[i] = row * size + hi
    matrix = sparse.csr_matrix(
        (np.ones(len(columns)), columns, nodes), shape=(len(all_rows), len(keys))
    )
    print(
        len(examples),
        "blocks",
        len(keys),
        "features",
        len(vocab),
        "background words",
        int(y.sum()),
        "of",
        total,
        "annotations",
        matrix.shape,
        flush=True,
    )
    return keys, y, matrix, starts, stops, (len(examples), size)


def objective(y, matrix, starts, stops, shape, penalty):
    # Pack independent records into a (records x padded boundaries) array.
    # The only path through padding is a zero-cost background continuation.
    n, size = shape
    groups = []
    for s in range(1, size):
        i = np.flatnonzero((stops % size) == s)
        b = np.flatnonzero((starts % size) == size - s - 1)
        groups.append((i, starts[i], stops[i], b, starts[b], stops[b]))
    score = np.zeros((n, size))
    rev = np.zeros_like(score)
    final = np.arange(n) * size + (size - 1)

    def evaluate(w):
        # The same scalar background energy (zero) at each word anchors
        # both channels. Share statistical evidence between the two tags.
        block = w.reshape((-1, 3))
        raw = matrix @ (block[:, :1] + block[:, 1:])
        val = np.logaddexp(raw[:, 0], raw[:, 1])
        score.fill(0.0)
        rev.fill(0.0)
        sf = score.ravel()
        rb = rev.ravel()
        for s, (t, prev, next_, u, left, right) in enumerate(groups, 1):
            score[:, s] = score[:, s - 1]
            np.logaddexp.at(sf, next_, sf[prev] + val[t])
            rev[:, -s - 1] = rev[:, -s]
            np.logaddexp.at(rb, left, rb[right] + val[u])
        logz = sf[final]
        diff = sf[starts] + rb[stops] - logz[starts // size]
        obj = logz.sum() - (raw * y).sum() + 0.5 * penalty * w.dot(w)
        grad = matrix.T @ (np.exp(raw + diff[:, None]) - y)
        return obj, np.column_stack((grad.sum(axis=1), grad)).ravel() + penalty * w

    return evaluate


def fit_names(rows):
    penalty = 2.75
    data = rows + list(practice())
    examples, vocab = lines(data)
    features, *pack = design(list(variants(examples)), vocab)
    f = objective(*pack, penalty)
    w = np.zeros(len(features) * 3)
    w[features.index("bias") * 3] = -7.0
    opt = minimize(
        f, w, method="L-BFGS-B", jac=True, options={"maxiter": 340, "ftol": 1e-9, "gtol": 1e-5}
    )
    print(
        "optimum",
        opt.nit,
        opt.message,
        round(float(opt.fun), 4),
        round(float(np.abs(opt.jac).max()), 5),
        flush=True,
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    block = opt.x.reshape((-1, 3))
    coeff = block[:, :1] + block[:, 1:]
    return dict(
        words=sorted(vocab),
        weights={
            f: [round(float(q), 4) for q in pair] for f, pair in zip(features, coeff, strict=True)
        },
    )


def amount_records():
    """Small counterexamples distinguish personal finances from list prices."""
    positive = [
        ("Annual salary", "$48,200"),
        ("Settlement", "$31,009.81"),
        ("amount awarded", "$620"),
        ("pension income", "800 USD"),
        ("wages", "$41.52"),
        ("compensation due", "$92,551"),
        ("Checking balance", "$5,964.88"),
        ("owed", "$200.15"),
        ("Agreed to pay damages of", "$8440"),
        ("expenses reimbursed", "$100"),
        ("Their net paycheck was", "$2,302.10"),
        ("credit limit", "$5000"),
        ("Deposit", "$505"),
        ("Income", "$19,994"),
        ("take home pay", "$909.14"),
        ("Bonus", "$450"),
        ("balance outstanding", "$120.00"),
        ("alimony agreement", "200 dollars"),
        ("Savings", "$1,602"),
    ]
    for title, value in positive:
        yield dict(text=title + " " + value, sensitive=[dict(kind="AMOUNT", value=value)])
    for row in (
        "Admission is $10",
        "Purchase price $9.30",
        "Subtotal $18",
        "Pencils are $1 per pack",
        "The shipping rate is $34.71",
        "Retail price $100.20",
        "Freight charge $13",
        "Cart $59.80",
        "Today only $139",
        "Estimated costs $510.00",
        "Quantity discount $2.80",
        "Free shipping for orders over $80",
        "$54.99 per item",
        "Unit cost $8",
        "Coffee costs 2 dollars",
        "Shown in the catalog for $57.20",
        "List price $78",
        "Replacement parts $890",
        "Day pass $5",
        "Invoice subtotal $400.10",
    ):
        yield dict(text=row, sensitive=[])


def field_examples(data):
    base = PatternResolver()
    for doc in data:
        text = doc["text"]
        inside = {
            i
            for t in doc["sensitive"]
            for m in re.finditer(re.escape(t["value"]), text)
            for i in range(m.start(), m.end())
        }
        taken = {i for h in base.find(text) for i in range(h.start, h.end)}
        for h, feats in fields(text):
            residue = set(range(h.start, h.end)) - taken
            if not residue:
                continue
            yield (feats, int(bool(residue & inside)))


def fit_fields(data):
    entries = list(field_examples(data + list(amount_records())))
    count = Counter(w for feats, _ in entries for w in feats)
    vocab = sorted(w for w, q in count.items() if q >= 4)
    index = {k: i for i, k in enumerate(vocab)}
    matrix = np.zeros((len(entries), len(vocab)))
    y = np.array([t for f, t in entries])
    for i, (f, _) in enumerate(entries):
        for k in f:
            if k in index:
                matrix[i, index[k]] = 1.0

    def loss(w):
        u = matrix @ w
        return (np.logaddexp(0, u) - u * y).sum() + w @ w, matrix.T @ (expit(u) - y) + 2 * w

    p = minimize(
        loss,
        np.zeros(len(vocab)),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1.0e-6, "ftol": 1.0e-10, "maxiter": 175},
    )
    print("fields", matrix.shape, y.sum(), p.nit, p.success, flush=True)
    if not p.success:
        raise RuntimeError(p.message)
    return {k: round(float(v), 5) for k, v in zip(vocab, p.x, strict=True)}


def render(model):
    """Keep each coefficient pair on its own line for readable diffs."""
    raw = json.dumps(model, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
    raw = re.sub(r"\[\n\s+([-0-9.]+),\n\s+([-0-9.]+)\n\s+\]", r"[\1, \2]", raw)
    return raw + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Where to write the fitted weights (new file)")
    parser.add_argument(
        "--omit",
        choices=["a", "b", "c"],
        help="Exclude one practice set from both fits and score on that set",
    )
    args = parser.parse_args()
    records = load(args.omit)
    model = fit_names(records)
    model["fields"] = fit_fields(records)
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(render(model))
    if args.omit:
        from span_lattice import read_set, score

        from trusthub.vault.span_lattice import SpanLatticeResolver, _Model

        # Isolate this diagnostic from the default cached coefficient object.
        resolver = SpanLatticeResolver()
        resolver._model = _Model(
            frozenset(model["words"]),
            {k: tuple(v) for k, v in model["weights"].items()},
            model["fields"],
        )
        report, _, _ = score(read_set(args.omit), [PatternResolver(), resolver])
        print(args.omit, json.dumps(report))


if __name__ == "__main__":
    main()
