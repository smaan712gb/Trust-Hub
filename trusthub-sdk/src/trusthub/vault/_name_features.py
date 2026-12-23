"""Shape and local context for a word. No customer, company or first-name lists."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

WORD = re.compile(r"[^\W\d_]+(?:[-'’‐‑][^\W\d_]+)*")
LINK = re.compile(r"""[ \t,"'‘’“”^&.·-]{0,5}""")
PARTS = frozenset(
    [
        "da",
        "de",
        "del",
        "di",
        "du",
        "el",
        "van",
        "von",
        "der",
        "den",
        "la",
        "le",
        "dos",
        "das",
        "des",
        "jr",
        "sr",
        "llc",
        "inc",
        "co",
        "ltd",
        "gmbh",
        "ii",
        "iii",
    ]
)
_LEAD = re.compile(
    r"\b(?:with|for|from|by|attn|to|it['’]?s|this is|mr|ms|dr|mrs|hi|dear|signed|customer|"
    r"client|name|supplier|vendor|contact|caller|employee|patient|claimant|employer|attorney|"
    r"officer|agent|worker|parent|applicant|appellant|counsel|manager|owner)\b[ \t,=.:/-]{1,5}$",
    re.I,
)
_ACTION = re.compile(
    r"^\s+(?:here|called|says|said|wrote|replied|born|from|reports|works|contacted|wants|"
    r"emailed|requested|asks|signed|age|dob|needs|will)\b",
    re.I,
)


def _context(
    text: str,
    words: list[re.Match[str]],
    company: np.ndarray,
    evidence: np.ndarray,
    lookup: Callable[[str], int | None],
) -> np.ndarray:
    capital = [word[0][0].isupper() for word in words]
    rows = []
    for j, word in enumerate(words):
        start, end = word.span()
        s = word[0]
        before, after = text[max(0, start - 36) : start], text[end : end + 24]
        line = not before.strip() or before.rstrip(" \t").endswith("\n")
        column = before.endswith(("  ", ",", "\t", "|")) or after.startswith(("  ", ",", "\t", "|"))
        upper, one = s.isupper(), len(s) == 1
        rare = lookup(s.lower()) is None  # absent from the general WordPiece vocabulary
        context = bool(_LEAD.search(before) or _ACTION.match(after))
        field = after.lstrip(" \t").startswith(":")
        embedded = bool(re.search(r"[\w@/]$", before) or re.match(r"[\w@/]", after))
        left = right = 0.0
        near = False
        if j and LINK.fullmatch(text[words[j - 1].end() : start]):
            left, near = evidence[j - 1], capital[j - 1]
        if j + 1 < len(words) and LINK.fullmatch(text[end : words[j + 1].start()]):
            right, near = evidence[j + 1], near or capital[j + 1]
        neighbour = max(left, right)
        rows.append(
            [
                1,
                capital[j],
                upper,
                one,
                len(s) >= 4,
                rare,
                rare and capital[j],
                upper and len(s) <= 4,
                s.lower() in PARTS,
                any(c in s for c in "-'’"),
                context,
                field,
                embedded,
                company[j],
                line,
                column,
                near and capital[j],
                column and near and capital[j],
                left,
                right,
                min(left, right),
                neighbour * one,
                neighbour * capital[j],
                neighbour * evidence[j],
            ]
        )
    return np.asarray(rows, float)


def _odds(p: np.ndarray) -> np.ndarray:
    return np.asarray(np.log((p + 0.001) / (1.001 - p)) * 0.35)


def features(
    text: str, words: list[re.Match[str]], scores: np.ndarray, lookup: Callable[[str], int | None]
) -> tuple[np.ndarray, np.ndarray]:
    """Use both peak and mean evidence so a split word is not cut at a subword boundary."""
    blocks = [scores[w.start() : w.end()] for w in words]
    maxima = np.asarray([block.max(axis=0) for block in blocks]).clip(0, 1)
    means = np.asarray([block.mean(axis=0) for block in blocks]).clip(0, 1)
    person, organization = maxima.max(axis=1).T
    company = organization > person
    top, avg = maxima.max(axis=2), means.max(axis=2)
    context = _context(text, words, company, top.max(axis=1), lookup)
    return np.column_stack([context, top, avg, _odds(top), _odds(avg)]), company
