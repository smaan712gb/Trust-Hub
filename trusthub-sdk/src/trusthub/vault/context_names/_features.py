"""Feature extraction shared by the offline trainer and the CPU resolver."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from itertools import pairwise


def _cues(source: str) -> frozenset[str]:
    return frozenset(source.split())


# These are cues about how a word is used. No customer names or vocabulary IDs.
_TITLES = _cues(
    "dr prof mr mrs ms mx miss doctor sir officer judge rev capt sgt monsieur mme "
    "frau herr señor señora madame professor"
)
_ROLES = _cues(
    "owner vendor seller attorney parent mother father patient worker driver "
    "tenant customer caller contact recipient staff member claimant plaintiff "
    "defendant child son daughter mom dad husband wife brother sister employee "
    "agent beneficiary applicant witness name surname author manager supplier "
    "business client landlord resident supervisor lawyer officer counsel user "
    "company"
)
_SPEECH = _cues(
    "hey hi dear hello thanks cheers regards best sincerely morning afternoon "
    "evening called calling asked ask speak talk signed from by for to at"
)
_FIRMS = _cues(
    "inc incorporated ltd llc llp group corp corporation limited companies gmbh "
    "sa ag bv nv plc lp pvt holdings associates co company partners trust "
    "consulting industries services supply trading insurance logistics systems "
    "bank finance union foods clinic health auto credit law construction medical "
    "hospital agency"
)
_PARTS = _cues(
    "de del della den der di da dos das du la le von van el al bin binti of en y "
    "and do jr sr ii iii iv junior senior"
)
_FUNCTION = _cues(
    "a an the am your their our its her his is are has have had with by for or my "
    "us me you we he she that which who where it i to at in on was were will not "
    "as this these they be just from if so now there do don't did no here"
)
_FIELDS = _cues(
    "fax tel phone dob ssn id address date email code case account number street "
    "st road rd avenue ave lane ln drive boulevard blvd city county state court "
    "district park way office department centre center police"
)
_VERBS = _cues(
    "is was says said sent called told works wants asked needs signed reported "
    "left gave wrote has had calling spoke will emailed"
)
_GROUPS = (_TITLES, _ROLES, _SPEECH, _FIRMS, _PARTS, _FUNCTION, _FIELDS, _VERBS)
_WORD = re.compile(r"[^\W_](?:[^\W_]|[\u0300-\u036f]|[-’'](?=[^\W_]))*|[^\s]")
_JOIN = re.compile(r"""[ ^+&.,<"’“”'-]{0,5}""")


@dataclass(frozen=True)
class Word:
    start: int
    end: int
    text: str
    features: list[float]


def _shape(s: str) -> list[float]:
    return [
        len(s) == 1 and s.isalpha(),
        len(s) == 2 and s.isalpha(),
        len(s) > 2 and s.isupper(),
        s.istitle() and len(s) > 1,
        s.islower() and s.isalpha(),
        s.isdigit(),
        s in (":", "="),
        s in (",", ";"),
        s in (".", "@"),
        s in ("&", "-", "/", "|"),
        s in ('"', "'"),
        s == "",
    ]


def words(text: str) -> list[Word]:
    # Keep source offsets, including those of words that lose accents in the encoder.
    matches = list(_WORD.finditer(text))
    tokens = ["", "", *(m[0] for m in matches), "", ""]
    gaps = [
        "\n",
        "\n",
        "\n",
        *(text[x.end() : y.start()] for x, y in pairwise(matches)),
        "\n",
        "\n",
        "\n",
    ]
    freq = Counter(s.casefold() for s in tokens)
    lower, upper = text.islower(), text.isupper()
    result = []
    for i, match in enumerate(matches, 2):
        prev2, prev, s, nxt, next2 = tokens[i - 2 : i + 3]
        if not any(c.isalpha() for c in s):
            continue
        if len(s) > 2 and s[-2:].casefold() in ("'s", "’s"):
            s = s[:-2]
        l2, left, w, right, r2 = (t.casefold() for t in (prev2, prev, s, nxt, next2))
        bol, eol = "\n" in gaps[i], "\n" in gaps[i + 1]
        cap = [t[:1].isupper() for t in (prev2, prev, s, nxt, next2)]
        before = prev == "." and len(prev2) == 1 and prev2.isalpha()
        after = nxt == "." and len(s) == 1
        features: list[float] = [
            *(key in group for key in (l2, left, w, right, r2) for group in _GROUPS),
            *_shape(prev),
            *_shape(s),
            *_shape(nxt),
            lower,
            upper,
            i == 2,
            i == len(tokens) - 3,
            bol,
            eol,
            bol and eol,
            "\n" in gaps[i - 1],
            "\n" in gaps[i + 2],
            not gaps[i],
            not gaps[i + 1],
            not s.isascii(),
            "-" in s,
            "'" in s or "’" in s,
            freq[w] > 1,
            freq[w] > 1 and nxt == ":",
            bol and nxt == ":",
            l2 in _TITLES and prev == ".",
            left in _ROLES or l2 in _ROLES,
            (l2, left) in (("this", "is"), ("my", "name"), ("ask", "for"), ("name", "is")),
            right in _FIRMS or r2 in _FIRMS,
            right in _FIELDS or r2 in _FIELDS,
            before,
            after,
            prev == "," and cap[0] and cap[2],
            nxt == "," and cap[2] and cap[4],
            cap[2],
            cap[1] and cap[2],
            cap[2] and cap[3],
            cap[1] and cap[3],
            sum(cap) / 5,
            min(len(s), 30) / 10,
            sum(c.isdigit() for c in s) / len(s),
            sum(c.isupper() for c in s) / len(s),
            sum(v.isdigit() for v in (prev2, prev, nxt, next2)),
            "@" in (prev2, prev, nxt, next2),
            not s.isalpha(),
            len(s) == 1 and s.isupper(),
        ]
        result.append(Word(match.start(), match.start() + len(s), s, features))
    return result


def relations(text: str, items: list[Word]) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for i, (a, b) in enumerate(pairwise(items)):
        gap = text[a.end : b.start]
        if not _JOIN.fullmatch(gap):
            continue
        x, y = a.text, b.text
        left, right = x.casefold(), y.casefold()
        out[i] = [
            gap == " ",
            gap == "",
            "," in gap,
            "." in gap,
            "&" in gap,
            "  " in gap,
            len(x) == 1,
            len(y) == 1,
            x.isupper() and y.isupper(),
            x.istitle() and y.istitle(),
            x[0].isupper() and y[0].isupper(),
            x.islower() and y.islower(),
            left in _PARTS,
            right in _PARTS,
            left in _TITLES,
            right in _FIRMS,
            left in _ROLES,
            right in _VERBS,
            left in _FUNCTION,
            right in _FUNCTION,
        ]
    return out


_STOP = (
    _TITLES
    | _SPEECH
    | _FUNCTION
    | _ROLES
    | _FIELDS
    | {"and", "vs", "versus", "before", "after", "new", "child", "call", "working", "office"}
)
_SUFFIXES = {"inc", "corp", "co", "ltd", "jr", "sr", "bros", "pvt"}


def spans(
    text: str,
    words: list[Word],
    prob: Sequence[float],
    org: Sequence[float],
    ties: Sequence[float],
) -> Iterator[tuple[int, int, str]]:
    # Repeated single-word labels can mark speakers in a transcript.
    speakers = Counter(
        w.text
        for w in words
        if text[w.end : w.end + 1] == ":" and (w.start == 0 or text[w.start - 1] == "\n")
    )

    def together(i: int, start: int) -> bool:
        if i + 1 >= len(words) or ties[i] <= 0:
            return False
        x, y = words[i], words[i + 1]
        gap = text[x.end : y.start]
        left, right = x.text.casefold(), y.text.casefold()
        # Sentence end, tabular spacing, or a list of different people
        if "  " in gap or ("." in gap and len(left) > 1 and left not in _SUFFIXES):
            return False
        if (
            left in _TITLES
            or left in {"dear", "hello", "hey", "hi", "v", "vs", "versus"}
            or right in {"v", "vs", "versus"}
        ):
            return False
        if "and" in (left, right) and org[i] + org[i + 1] < 0.85:
            return False
        if gap == "." and len(left) == len(right) == 1:
            return True
        if len(left) == 1 and gap == ". " and y.text[0].isupper():
            return ties[i] > 0.01
        if "," in gap and (i > start and right not in _SUFFIXES and len(right) > 1):
            return False
        # A neighboring high score, initials and corporate suffixes support a link.
        if min(prob[i], prob[i + 1]) >= 0.30:
            return ties[i] > 0.025
        if left in _PARTS or right in _PARTS or right in _SUFFIXES:
            return ties[i] >= 0.06
        if left in _STOP or right in _STOP or x.text[:1].isupper() != y.text[:1].isupper():
            return ties[i] > 0.55
        if x.text[0].isupper() and y.text[0].isupper():
            return ties[i] > 0.04
        if left in _FIRMS and right in _FIRMS:
            return ties[i] > 0.01
        if min(prob[i], prob[i + 1]) < 0.015:
            return ties[i] > 0.30
        return ties[i] >= 0.10

    start = 0
    for i in range(len(words)):
        if together(i, start):
            continue
        a, b = start, i
        start = i + 1
        while a < b and words[a].text.casefold() == "and":
            a += 1
        while b > a and words[b].text.casefold() == "and":
            b -= 1
        total = 0.0
        peak = 0.0
        for j in range(a, b + 1):
            total += prob[j] * (org[j] - 0.5)
            peak = max(peak, prob[j])
        kind = "ORG" if total > 0 else "PERSON"
        # Two linked words are stronger evidence than a single isolated one.
        limit = 0.12 if a < b else 0.25 if kind == "ORG" else 0.14
        if a == b and speakers[words[a].text] >= 2 and words[a].text.casefold() not in _STOP:
            limit = min(limit, 0.025)
        if peak < limit:
            continue
        end = words[b].end
        last = words[b].text.casefold()
        if text[end : end + 1] == "." and (len(last) == 1 or last in _SUFFIXES):
            end += 1
        yield words[a].start, end, kind
