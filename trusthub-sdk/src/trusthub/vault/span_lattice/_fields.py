"""Calibrate the optional broad field patterns against nearby record context."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping

from trusthub.vault.resolvers import AMOUNT_PATTERNS, Finding, PatternResolver

_DISCOVERY = PatternResolver(AMOUNT_PATTERNS, strict=True)
_FIELDS = {
    "dob": ("born birth dob bday birthday age child newborn dependent minor"),
    "identity": (
        "case number identifier no id identity member client claimant patient driver license "
        "passport ssn reference tax identification policy account pin payment card employee "
        "customer vendor order file matter contract resident permit subscriber surname"
    ),
    "time": (
        "today yesterday tomorrow appointment received sent meeting due at schedule time new "
        "update since on during until expires expiration recent purchase placed delivered "
        "delivery date shipped created year in from opened completed started updated changed"
    ),
    "price": (
        "dollars price cost fee item purchase total quantity budget balance paid amount "
        "funds salary wage check pays payment bank financial bill rate rental refund deposit "
        "invoice charge rent income"
    ),
    "sensitive": (
        "paycheck salary wages wage salaries income settlement settlements damages bonus "
        "compensation earnings paid savings alimony reimbursement gross net debt debts "
        "pension arrears award awarded garnishment monthly garnished owed"
    ),
    "merchandise": (
        "products market list discount cart order freight shipping offer advertised quoted "
        "price prices subtotal retail unit cost item pack purchase quantity rate tariff "
        "charge invoice estimate checkout"
    ),
    "record": (
        "contact mobile work fax phone email home cell location address tel apartment unit "
        "routing national sort code name state country mail city zip extension office"
    ),
    "metadata": (
        "version error build part code order batch product log index ref line model item "
        "tracking transaction release request table test row expected output report string "
        "value"
    ),
}
_CONCEPTS = {w: k for k, v in _FIELDS.items() for w in v.split()}
_WORDS = re.compile(r"[^\W\d_]+")


def fields(text: str) -> Iterator[tuple[Finding, list[str]]]:
    # Limit local context, keeping the regular expression rules and original
    # offsets independent of how the record was displayed.
    for hit in _DISCOVERY.find(text):
        raw = text[hit.start : hit.end]
        left = text[max(0, hit.start - 56) : hit.start].lower()
        right = text[hit.end : hit.end + 38].lower()
        left = re.split(r"[\n\r;!?]", left)[-1]
        right = re.split(r"[\n\r;!?]", right)[0]
        near = _WORDS.findall(left)[-4:]
        after = _WORDS.findall(right)[:2]
        lead = _CONCEPTS.get(near[-1], "?") if near else "^"
        next_ = _CONCEPTS.get(after[0], "?") if after else "$"
        digits = sum(c.isdigit() for c in raw)
        runs = re.findall(r"\d+", raw)
        n = str(min(digits, 12))
        region = "short" if digits <= 4 else "medium" if digits <= 7 else "long"
        form = "letters" if any(c.isalpha() for c in raw) else "digits" if raw.isdigit() else "sep"
        key = hit.kind
        feats = [
            "const",
            "type=" + key,
            "rule=" + hit.rule,
            "form=" + form,
            "size=" + n,
            "size-type=" + key + n,
            "size-form=" + n + form,
            "range=" + region,
            "runs=" + str(min(len(runs), 5)),
            "shape=" + ".".join(str(min(12, len(w))) for w in runs[:4]),
            "last=" + lead,
            "next=" + next_,
            "left=" + lead + key,
            "right=" + next_ + key,
            "together=" + lead + form + region,
            "form-type=" + key + form,
        ]
        if len(raw) == 4 and raw.isascii() and raw.isdigit() and 1850 <= int(raw) <= 2150:
            feats.append("year")
        groups = sorted({_CONCEPTS[w] for w in near if w in _CONCEPTS})
        for g in groups:
            feats.extend(["topic=" + g, "topic-kind=" + g + key])
        for mark in "-./ :,":
            if mark in raw:
                feats.append("mark=" + mark)
        # Time and provenance matter. An older calendar year within a
        # date can indicate a date of birth, even without a nearby label.
        year = re.search(r"\b(19[0-9]{2}|20[0-9]{2})\b", raw)
        if year and len(runs) > 1:
            epoch = "early" if int(year[0]) < 2010 else "recent"
            feats.extend(("calendar", "epoch=" + epoch, "epoch-type=" + epoch + key))
        if re.fullmatch(r"\d{1,7}\.\d{2}", raw):
            feats.append("fraction")
        if re.fullmatch(r"\d{1,3}[.]\d{1,3}(?:[.]\d{1,3}){1,3}", raw):
            feats.append("dotted")
        if not left.strip():
            feats.append("heading")
        if not right.strip():
            feats.append("trailing")
        if re.search(r"[:=#]\s*$", left):
            feats.append("field-label")
        if re.search(r"[$€£¥]\s*$", left) or any(w in raw for w in "$£€¥"):
            feats.append("currency")
        if re.search(r"^[.:/-]\d", right) or re.search(r"\d[.:/-]$", left):
            feats.append("adjacent")
        if re.search(r"^[,.:]\d{1,2}\b", right) or re.search(r"\b\d{1,2}[,.:]$", left):
            feats.append("decimal")
        if re.search(r"\d", left[-12:]) or re.search(r"\d", right[:12]):
            feats.append("near-number")
        if hit.start > 0 and text[hit.start - 1].isalnum():
            feats.append("embedded")
        yield hit, feats


def _adjust(text: str, hit: Finding, features: list[str], weight: float) -> float:
    """Combine local model evidence with conservative floors for labelled fields."""
    if hit.kind == "AMOUNT" and "topic=sensitive" in features:
        return 1.0
    if hit.kind in {"DATE", "NUMBER"} and "calendar" in features:
        if "topic=dob" in features or "epoch=early" in features:
            return 1.0
        if "topic=identity" not in features:
            weight -= 1.5
    if hit.kind == "DATE" and "topic=dob" in features:
        return 1.0
    if hit.kind == "NUMBER":
        if hit.rule == "any-code" and "form=letters" in features and "range=long" in features:
            weight = max(weight, -1.0)
        if "topic=identity" in features and (
            "field-label" in features or "last=identity" in features
        ):
            weight = max(weight, -1.0)
        raw = text[hit.start : hit.end]
        if (
            re.fullmatch(r"(?:\d{1,2}[./-]){2}\d{2,4}|\d{4}(?:[./-]\d{1,2}){2}", raw)
            and "topic=dob" not in features
        ):
            weight -= 1.0
        if "year" in features and "topic=dob" not in features:
            weight -= 1.5
    return weight


# Scores are log odds before the safety overrides above.
_CUTOFFS = {"AMOUNT": -0.85, "DATE": -1.1, "NUMBER": -2.0}


def selected(text: str, params: Mapping[str, float]) -> Iterator[Finding]:
    for hit, feats in fields(text):
        weight = sum((params.get(k, 0.0) for k in feats), 0.0)
        if _adjust(text, hit, feats, weight) >= _CUTOFFS.get(hit.kind, -1.8):
            yield hit
