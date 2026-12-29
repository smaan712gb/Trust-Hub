"""Optional classifier for a record span.

Use ContextResolver *alongside* the vault's unmodified PatternResolver. Both
model roots must be prepared first. No weights are fetched by this package.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from importlib.resources import files
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

from trusthub.vault.resolvers import Finding, PatternResolver

from .. import SpanLatticeResolver
from ._features import (
    LABEL,
    LEGAL,
    NAMES,
    PRE,
    ROLE,
    TYPES,
    VERB,
    extended,
    features,
    proposals,
    proposed,
    speaker,
    usable,
)
from ._fields import FIELD, anchored, contact, guarded, measurements, metadata, private, window
from ._models import Encoder, Tagger, Vector, Views
from ._payments import amounts


class _Vote(NamedTuple):
    finding: Finding
    evidence: float
    probability: float


def _coefficient(data: object, size: int) -> Vector:
    if not isinstance(data, list) or len(data) != size:
        raise ValueError("Invalid local head size")
    w = np.asarray(data, dtype=np.float32)
    if w.shape != (size,) or not np.isfinite(w).all():
        raise ValueError("Invalid local coefficients")
    return w


def _probability(vector: Vector, head: Vector) -> float:
    logit = float(vector @ head[:-1] + head[-1])
    if not math.isfinite(logit):
        raise ValueError("Invalid local inference result")
    return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, logit))))


def _scores(
    text: str,
    original: list[Finding],
    views: Views,
    encoder: Encoder,
    joint: Vector,
    direct: Vector,
) -> tuple[list[_Vote], list[_Vote]]:
    """Obtain independent evidence for names, keeping whole-record distributions transient."""
    candidates = set(proposals(text, original, views))
    merged = candidates.union(proposed(text))
    if len(merged) > 512:
        raise ValueError("Too many names in this record")
    exact: dict[tuple[int, int], tuple[float, str]] = {}
    for items in views:
        for entry in items:
            kind = TYPES[entry.label]
            if kind not in NAMES:
                continue
            key = entry.start, entry.end
            old = exact.get(key)
            if old is None or old[0] < entry.score:
                exact[key] = (entry.score, kind)
    broad: list[_Vote] = []
    specific: list[_Vote] = []
    for a, b in sorted(merged):
        confidence, kind = exact.get((a, b), (0.0, "PERSON"))
        if (a, b) in candidates and confidence >= 0.155:
            q = _probability(features(text, a, b, original, views), direct)
            if q >= 0.80:
                broad.append(_Vote(Finding(a, b, kind, "name-boundary"), confidence, q))
        if not usable(text, a, b):
            continue
        x = extended(text, a, b, original, views, encoder)
        specific.append(
            _Vote(Finding(a, b, kind, "sentence-role"), confidence, _probability(x, joint))
        )

    def order(row: _Vote) -> tuple[float, int, int]:
        return -row.probability, row.finding.start, -row.finding.end

    return sorted(specific, key=order), sorted(broad, key=order)


WEEKDAY = re.compile(
    r"(?i)^(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|january|february|march|april|"
    r"may|june|july|august|september|october|november|december)$"
)
DATE_CONTEXT = re.compile(
    r"(?i)\b(?:every|on|this|next|until|after|before|by|last|since|per|from|due|starting|"
    r"ending|arrive|arriving|leaving|early|late|the following)\s+$"
)
DESCRIBE = re.compile(
    r"(?i)\b(?:article|manual|heading|column|term|glossary|edition|title|text|book|tab|"
    r"button|chapter|file|chapter|summary|section|keyword|checklist|appendix|theme|"
    r"screen|exercise|page|paragraph|menu|control|module|lesson|label|user interface)\b"
)
ADDR = re.compile(r"(?:\d[ ,.#-]*$|(?:^|[\s|])(?:PO|P\.O\.)\s*Box\s*$)", re.I)


def _ordinary(text: str, h: Finding, hard: list[Finding], votes: list[_Vote]) -> bool:
    """Decline only an uncertain, unlabelled, optional name from the lattice."""
    if h.rule != "span-lattice" or h.kind not in NAMES or any(contact(h, c) for c in hard):
        return False
    a, b = h.start, h.end
    value = text[a:b]
    if not usable(text, a, b) or not value.isascii() or LEGAL.search(value) or speaker(text, a, b):
        return False
    left, right = window(text, a, b)
    if (
        FIELD.search(left)
        or private(left)
        or re.search(r"[:=]\s*$", left)
        or ROLE.search(left)
        or ADDR.search(left)
        or LABEL.search(left)
    ):
        return False
    overlaps = [row for row in votes if contact(row.finding, h)]
    exact = next(
        (row.probability for row in overlaps if (row.finding.start, row.finding.end) == (a, b)), 1.0
    )
    if exact >= 0.03 and not (
        exact < 0.085
        and DESCRIBE.search(left + " " + right)
        and not (VERB.search(left) or PRE.search(left))
    ):
        return False
    return all(row.probability < 0.15 and row.evidence < 0.52 for row in overlaps)


def _apply(
    text: str,
    selected: list[Finding],
    hard: list[Finding],
    votes: list[_Vote],
    add: float,
    extend: float,
) -> None:
    """An extension must contain its predecessor in full and avoid fixed fields."""
    for row in votes:
        p = row.probability
        if p < min(add, extend):
            break
        h = row.finding
        if row.evidence < 0.155 or any(contact(h, c) for c in hard):
            continue
        a, b = h.start, h.end
        cur = text[a:b]
        left, _ = window(text, a, b)
        if (
            WEEKDAY.fullmatch(cur)
            and (DATE_CONTEXT.search(left) or not left.strip() and cur.islower())
            and not (ROLE.search(left) or LABEL.search(left))
        ):
            continue
        same = [x for x in selected if contact(h, x)]
        if not same:
            if p >= add:
                selected.append(h)
        elif len(same) == 1 and p >= extend:
            x = same[0]
            if (
                x.kind in NAMES
                and x.rule in ("span-lattice", "sentence-role", "name-boundary")
                and a <= x.start
                and x.end <= b
                and b - a > x.end - x.start
            ):
                selected.remove(x)
                selected.append(h)


class ContextResolver:
    """Local, opt-in span suggestions. Pass both prepared model directories.

    Use this in place of SpanLatticeResolver, retaining PatternResolver.
    A detection error is not a clean bill of health. A caller must stop on
    exceptions and should still review the resulting text.
    """

    name = "lattice-context"

    def __init__(self, encoder_root: Path, tagger_root: Path) -> None:
        data = json.loads(files(__package__).joinpath("heads.json").read_bytes())
        self._joint = _coefficient(data["joint"], 2457)
        self._direct = _coefficient(data["span"], 119)
        self._money: NDArray[np.float64] = np.array(data["amount"], dtype=np.float64)
        if self._money.shape != (1537,) or not np.isfinite(self._money).all():
            raise ValueError("Invalid payment coefficients")
        self._encoder = Encoder(encoder_root)
        self._tagger = Tagger(tagger_root)
        self._lattice = SpanLatticeResolver()
        self._patterns = PatternResolver()

    def find(self, text: str) -> Iterator[Finding]:
        views = self._tagger.views(text)
        original = list(self._lattice.find(text))
        specific, broad = _scores(text, original, views, self._encoder, self._joint, self._direct)
        fields = list(anchored(text))
        hard = [*self._patterns.find(text), *fields]
        current = amounts(text, original, hard, self._encoder, self._money)
        selected = [
            h
            for h in current
            if not (
                metadata(text, h, hard)
                or measurements(text, h, hard)
                or _ordinary(text, h, hard, specific)
            )
        ]
        seen = {(x.start, x.end) for x in selected}
        selected.extend(h for h in fields if (h.start, h.end) not in seen)
        _apply(text, selected, hard, specific, 0.55, 0.84)
        _apply(text, selected, hard, broad, 0.93, 0.80)
        yield from guarded(text, selected)

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
