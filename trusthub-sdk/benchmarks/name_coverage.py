"""Audit complete spans on an invented, labeled corpus using the SDK's own token map."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from trusthub.vault.tokens import TOKEN, TokenVault

KINDS = ("PERSON", "ORG")


def marked(text: str, tokenized: str, vault: TokenVault) -> bytearray:
    """Invert token replacements and map every replaced source character to 1."""
    pos = 0
    mask = bytearray()
    rebuilt: list[str] = []
    for match in TOKEN.finditer(tokenized):
        gap = tokenized[pos : match.start()]
        raw = vault.value_of(match.group())
        rebuilt.append(gap)
        rebuilt.append(raw or match.group())
        mask.extend(bytes(len(gap)))
        if raw is None:
            mask.extend(bytes(len(match.group())))
        else:
            mask.extend(b"\1" * len(raw))
        pos = match.end()
    rebuilt.append(tokenized[pos:])
    mask.extend(bytes(len(tokenized) - pos))
    if "".join(rebuilt) != text or len(mask) != len(text):
        raise ValueError("The SDK token round trip changed the source text")
    return mask


def coverage(text: str, labels: Iterable[dict[str, str]], mask: bytearray) -> Counter[str]:
    """All alphanumeric characters in every exact occurrence must be covered."""
    counts: Counter[str] = Counter()
    expected = bytearray(len(text))
    if len(mask) != len(text):
        raise ValueError("Mismatched coverage map")
    for item in labels:
        value, kind = item["value"], item["kind"]
        if not value:
            raise ValueError("Empty label")
        # Include overlapping occurrences too, e.g. both "ala" spans in "alala".
        occurrences = list(re.finditer("(?=(" + re.escape(value) + "))", text))
        if not occurrences:
            raise ValueError("Label missing from source")
        full = exact = True
        for match in occurrences:
            a, b = match.span(1)
            expected[a:b] = b"\1" * (b - a)
            if kind in KINDS:
                complete = all(mask[j] for j in range(a, b) if text[j].isalnum())
                full &= complete
                exact &= all(mask[a:b])
                counts["occurrences"] += 1
                counts["covered_occurrences"] += int(complete)
        if kind in KINDS:
            counts["labels"] += 1
            counts["complete"] += int(full)
            counts["including_punctuation_and_spaces"] += int(exact)
            counts[kind + "_complete"] += int(full)
            counts[kind + "_total"] += 1
    counts["outside_labels_nonspace"] += sum(
        m and not e and not ch.isspace() for m, e, ch in zip(mask, expected, text, strict=True)
    )
    return counts
