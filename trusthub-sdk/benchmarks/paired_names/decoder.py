"""Independent of the SDK and of the runtime. All offsets are Unicode indices."""

from __future__ import annotations

import math
import re

import numpy as np

_WORD = re.compile(r"[^\W_]+(?:[’'‐‑-][^\W_]+)*")
_GAP = re.compile(r"""(?:[ ]{1,2}|[ ]?&[ ]?|[.] |, |["“”] | ["“”]|\^|<{1,2}|[·‑‐-])""")
_ROLE = re.compile(
    r"\b(?:pt|member|claimant|client|customer|primary|counsel|attn|name|student|patient|"
    r"employee|resident|parent|mom|dad|agent|witness|contact|spouse|payee|vendor|company|"
    r"firm|partner|debtor|plaintiff|respondent|guardian|mr|mrs|ms|miss|dr|prof)\b[. _:=/]*$",
    re.I,
)
_CHAT = re.compile(
    r"\b(?:hi|hey|dear|hello|thanks|ask|talked to|spoke to|spoke with|call|tell|from|regards|"
    r"this is|i am|i'm|im|its|it's|sincerely|for|to|by|signed|cc|with)\b[ .,=:/-]*$",
    re.I,
)
_SAID = re.compile(
    r"\s+(?:said|says|called|emailed|told|texted|wants|sent|can you|will|wrote|asked|"
    r"here)\b",
    re.I,
)
_SUFFIX = re.compile(
    r"(?:sarl|limited|group|ltd|llp|pllc|llc|gmbh|co|inc|corp|lp|corporation|company|"
    r"partners|associates|services|holdings|enterprises|industries|systems|solutions|studio|"
    r"bros|agency)",
    re.I,
)
_FILLER = frozenset(
    [
        "i",
        "he",
        "she",
        "it",
        "we",
        "they",
        "his",
        "her",
        "him",
        "their",
        "my",
        "our",
        "your",
        "you",
        "me",
        "them",
        "us",
        "a",
        "an",
        "the",
        "how",
        "be",
        "is",
        "was",
        "were",
        "am",
        "been",
        "do",
        "can",
        "if",
        "for",
        "of",
        "on",
        "in",
        "at",
        "by",
        "with",
        "as",
        "from",
        "to",
        "w",
        "re",
        "will",
        "and",
        "but",
        "or",
        "hi",
        "hello",
        "there",
        "dear",
        "yes",
        "no",
        "ok",
        "this",
        "that",
        "please",
        "new",
        "out",
    ]
)


_SPEAKER = re.compile(
    r"""(?:\A|\n)[ \t>-]*([^\W\d_][\w.’'-]*(?: [^\W\d_][\w.’'-]*){0,2})"""
    r"""(?:\s*:[ \t]|[ \t]+\d\d?:\d\d\b)"""
)
_STAMP = re.compile(r"\b\d\d?:\d\d(?::\d\d)?\]?\s+$")
_CLOSING = re.compile(r"(?:\A|\n)[ \t]*(?:[-–—]\s*|(?:sincerely|thanks|best|regards),?\s*)$", re.I)


def words(text):
    spans = []
    for m in _WORD.finditer(text):
        i, j = m.span()
        if j - i >= 4 and text[j - 2 : j] in {"'s", "’s"}:
            j -= 2
        spans.append((i, j))
    return spans


def align(spans, scores):
    """Sweep subwords and words together. One token can overlap several words."""
    lo = 0
    out = []
    for i, j in spans:
        while lo < len(scores) and scores[lo][1] <= i:
            lo += 1
        k = lo
        weight = total = p = org = loc = other = peak = cont = 0.0
        count = first = 0
        # The first wordpiece index is a rough rarity feature for uncased BERT.
        # Only the left encoder contributes that index to the classifier.
        while k < len(scores) and scores[k][0] < j:
            a, b, u, v, w, x, y, z, g, h, piece = scores[k]
            n = max(0, min(b, j) - max(a, i))
            if n:
                mass = u + v + w + x
                if not weight:
                    cont = v + x
                    first = piece
                count += 1
                weight += n
                total += n * mass
                p += n * (u + v)
                org += n * (w + x)
                loc += n * (y + z)
                other += n * (g + h)
                peak = max(peak, mass)
            k += 1
        d = weight or 1
        out.append((total / d, p / d, org / d, loc / d, other / d, peak, cont, count, first))
    return out


def _evidence(row):
    mass, person, org, loc, alt, peak, cont = row[:7]
    odds = math.log((mass + 0.001) / (max(0.0, 1.0 - mass) + 0.001))
    return [mass, person - org, loc, alt, peak - mass, cont, odds / 4.0, math.sqrt(mass)]


def features(text, left, right):
    """No document IDs, look-up tables of names or known customer lists."""
    spans = words(text)
    a = align(spans, left)
    b = align(spans, right)
    hints = [max(u[0], v[0]) for u, v in zip(a, b, strict=True)]
    starts = [text[i].isupper() for i, j in spans]
    speakers = [m.span(1) for m in _SPEAKER.finditer(text)]
    chat = len(speakers) >= 2
    speaker_index = 0
    rows = []
    for n, (i, j) in enumerate(spans):
        w = text[i:j]
        prev = text[max(0, i - 36) : i]
        tail = text[j : j + 24]
        u, v = a[n], b[n]
        cap = starts[n]
        while speaker_index < len(speakers) and speakers[speaker_index][1] <= i:
            speaker_index += 1
        speaker = speaker_index < len(speakers) and speakers[speaker_index][0] <= i
        linked = []
        for adj in (n - 1, n + 1):
            mid = ""
            close = False
            if 0 <= adj < len(spans):
                mid = text[spans[adj][1] : i] if adj < n else text[j : spans[adj][0]]
                close = bool(_GAP.fullmatch(mid))
            strength = hints[adj] if close else 0
            linked.extend(
                [
                    strength,
                    strength * cap,
                    close and starts[adj],
                    close and starts[adj] and cap,
                    close and "&" in mid,
                ]
            )
        rarity = (u[7] > 1) or (u[8] > 16000)
        rows.append(
            [
                1.0,
                *_evidence(u),
                *_evidence(v),
                min(u[0], v[0]),
                hints[n],
                cap,
                w.istitle(),
                w.isupper(),
                len(w) == 1,
                len(w) == 2,
                min(len(w), 12) / 8.0,
                not w.isalpha(),
                any(c.isdigit() for c in w),
                w.casefold() in _FILLER,
                not w.isascii(),
                not prev.strip() or prev.rstrip(" \t").endswith("\n"),
                not tail.strip() or tail.lstrip(" \t").startswith("\n"),
                bool(_ROLE.search(prev)),
                bool(_CHAT.search(prev)),
                bool(_SAID.match(tail)),
                bool(_SUFFIX.fullmatch(w)),
                tail.startswith(":"),
                prev.endswith("@") or tail.startswith("@"),
                min(u[7] - 1, 3) / 2.0,
                min(v[7] - 1, 4) / 3.0,
                u[7] > 1,
                min(1, u[8] / 22000.0),
                rarity and cap,
                rarity and w.islower(),
                speaker and chat,
                speaker and chat and w.islower(),
                bool(_STAMP.search(prev)),
                bool(_CLOSING.search(prev)),
                prev.endswith("^") or tail.startswith("^"),
                prev.endswith(",") or tail.startswith(","),
                *linked,
            ]
        )
    # The kind is a prediction, kept separate from the decision to redact.
    votes = [u[1] + v[1] - u[2] - v[2] for u, v in zip(a, b, strict=True)]
    return spans, np.asarray(rows, dtype="float64"), votes


def decode(text, spans, logits, votes, threshold):
    """Bridge only consecutive selected words with a short name separator."""
    keep = [score >= threshold for score in logits]
    # Extend from an accepted anchor by at most one word per side. In particular,
    # avoid leaving hanging initials, legal forms, or the tail of a business name.
    for n, (i, j) in enumerate(spans):
        if keep[n] or logits[n] < threshold - 2.4:
            continue
        w = text[i:j]
        for adj in (n - 1, n + 1):
            if not (0 <= adj < len(spans)) or logits[adj] < threshold:
                continue
            mid = text[spans[adj][1] : i] if adj < n else text[j : spans[adj][0]]
            left = spans[adj][0]
            if not _GAP.fullmatch(mid):
                continue
            short = len(w) == 1 and (w.isupper() or text[j : j + 1] in (":", "."))
            joint = w.istitle() and text[left].isupper() and logits[n] >= threshold - 1.6
            suffix = adj < n and _SUFFIX.fullmatch(w)
            if short or suffix or joint or "&" in mid:
                keep[n] = True
                break
    blocks = []
    prev = -2
    for n, ((i, j), vote) in enumerate(zip(spans, votes, strict=True)):
        if not keep[n]:
            continue
        if (
            n == prev + 1
            and _GAP.fullmatch(text[blocks[-1][1] : i])
            and blocks[-1][2] * vote > -0.55
        ):
            blocks[-1][1] = j
            blocks[-1][2] += vote
        else:
            blocks.append([i, j, vote])
        prev = n
    result = []
    for i, j, vote in blocks:
        if text[j : j + 1] == "." and (
            j - i == 1
            or text[max(i, j - 2)] == " "
            or re.search(r"\b(?:llc|corp|ltd|co|inc)$", text[i:j], re.I)
        ):
            j += 1
        result.append((i, j, "PERSON" if vote >= 0 else "ORG"))
    return result
