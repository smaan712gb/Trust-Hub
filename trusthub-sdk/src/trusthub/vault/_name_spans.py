"""Turn word-level evidence and explicit document structure into offset-only findings."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator

import numpy as np

from trusthub.vault._name_features import LINK, PARTS, WORD
from trusthub.vault.resolvers import Finding

_SPEAKER = re.compile(r"(?m)^[ \t]*(?P<who>[^\W\d_]{2,23}(?:[ \t]+[^\W\d_]{1,20})?) *: +")
_ROLE = re.compile(
    r"(?i)\b(?:user|customer|speaker|client|agent|manager|bot|team|caller|admin|staff|"
    r"operator|worker|support|system|assistant|unknown|notes?|question|answer|from|to|cc|"
    r"subject|re|me|order|status|phone|email|address|date|time|info|you|response|ticket|"
    r"message|room|reply)\b"
)
_SIGNOFF = re.compile(
    r"(?i)(?:thanks|regards|cheers|best|sincerely|bye|done|sent|end|team|finance|support|sales|"
    r"accounting|admin|help|info|secret|office|private|pending|paid|total|note|client|mobile)"
)
_FIELD = re.compile(
    r"(?i)(?:(?:full|first|last|given|family|company|contact)[ _-]?name|[fl]?name\d?|"
    r"surname|given|forenames?|"
    r"contact|client|staff|company|employer|organi[sz]ation|person|patient)"
)
_CUE = re.compile(
    r"(?i)\b(?:it['’]?s|i['’]?m|this is|named|thanks|dear|hey|hello|hi|signed|surname|"
    r"name is|called|works at|is at|based at|it['’]?s me|i am|ask|tell|copy|speak to|"
    r"talk to|ask for|speaking with)\s+$"
)
_ID = re.compile(r"(?i)^\s*[,;|.]?\s*(?:ein|ssn|tin|tax|d\.?o\.?b|employee|birth|birthdate)\b")
_TITLE = {"dr", "ms", "mrs", "mr", "prof", "miss"}
_AFFILIATION = re.compile(r"(?i)\b(?:from|works at|employer|work|supplier|vendor)[ \t:=–-]+$")
_EMPLOYER = re.compile(
    r"(?im)^[ \t]*(?:employer|work|company|vendor|supplier)[ \t]*[:=–-][ \t]*"
    r"(?P<value>[^,;|\n\r:\d]{2,72})(?=[,;|\n\r]|$)"
)
_SEPARATORS = (re.compile(r"\t"), re.compile(r"\|"), re.compile(","), re.compile(" {2,}"))


def _cells(line: str, delimiter: re.Pattern[str]) -> list[tuple[int, int]]:
    cells = []
    start = 0
    for sep in delimiter.finditer(line):
        cells.append((start, sep.start()))
        start = sep.end()
    return [*cells, (start, len(line))]


def _table_words(text: str) -> Iterator[int]:
    """Honor simple header rows in plain text. Stop at a blank or incompatible row."""
    offset = 0
    columns: list[int] = []
    width = 0
    delimiter = _SEPARATORS[0]
    fixed: list[tuple[int, int]] = []
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        base = offset
        offset += len(raw)
        sep = next((s for s in _SEPARATORS if s.search(line)), None)
        if sep is None:
            columns = []
            fixed = []
            continue
        cells = _cells(line, sep)
        headers = [i for i, (a, b) in enumerate(cells) if _FIELD.fullmatch(line[a:b].strip(" \"'"))]
        if headers:
            fixed, columns = [], []
            if sep == _SEPARATORS[-1]:
                # Fixed-width reports can use only one space between full columns.
                if len(cells) >= 3:
                    fixed = [
                        (cells[i][0], cells[i + 1][0] if i + 1 < len(cells) else cells[i][0] + 72)
                        for i in headers
                    ]
            else:
                delimiter, columns, width = sep, headers, len(cells)
            continue
        if sep != _SEPARATORS[-1]:
            fixed = []
        if sep != delimiter or len(cells) != width:
            columns = []
        for start, end in fixed or [cells[i] for i in columns]:
            end = min(end, len(line))
            if 2 <= end - start <= 72 and not re.search(r"[\d:|]", line[start:end]):
                for word in WORD.finditer(line, start, end):
                    yield base + word.start()


def _structure(text: str, last_margin: float) -> set[int]:
    keep = set(_table_words(text))
    speakers: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for m in _SPEAKER.finditer(text):
        label = m["who"].casefold()
        if not _ROLE.search(label):
            speakers[label].append(m.span("who"))
    # Require two recurring speakers. A single repeated field is weak evidence.
    repeated = [positions for positions in speakers.values() if len(positions) > 1]
    if len(repeated) >= 2:
        for positions in repeated:
            for a, b in positions:
                keep.update(word.start() for word in WORD.finditer(text, a, b))

    # A final line with a single word may be a short signature.
    end = text.rstrip()
    start = end.rfind("\n") + 1
    if start:
        last = end[start:].lstrip()
        name = last.lstrip("-–—").lstrip()
        if (
            2 <= len(name) <= 25
            and WORD.fullmatch(name)
            and not _SIGNOFF.fullmatch(name)
            and (
                last != name
                or (last_margin > -2.5 and (name.istitle() or end[:start].endswith("\n\n")))
            )
        ):
            keep.add(len(end) - len(name))
    return keep


def _cue(text: str, word: re.Match[str], margin: float) -> bool:
    before = text[max(0, word.start() - 36) : word.start()]
    after = text[word.end() : word.end() + 30]
    value = word[0]
    if margin > -1.1 and not before.strip() and after.startswith(", ") and value.istitle():
        return True
    if len(value) == 1 and value.isupper() and (before.endswith("^") or after.startswith("^")):
        return True
    if margin > -1.9 and not value.isupper():
        if _ID.match(after) or _CUE.search(before):
            return True
        if margin > -0.9 and _AFFILIATION.search(before):
            return True
        if value.istitle() and re.search(r"\d:\d\d[ \t]+$", before):
            return True
    return bool(
        margin > -1.4
        and value.istitle()
        and before.endswith("(")
        and re.match(r"^,\s*\d{1,2}\b", after)
    )


def _groups(
    text: str,
    words: list[re.Match[str]],
    company: np.ndarray,
    margins: np.ndarray,
    selected: list[bool],
) -> None:
    """Consider short phrases as units when individual words have weak evidence."""
    for j, word in enumerate(words):
        # Two business partners in a spoken introduction.
        if (
            word[0].lower() == "and"
            and 0 < j < len(words) - 1
            and text[words[j - 1].end() : words[j + 1].start()].lower() == " and "
            and (company[j - 1] or company[j + 1])
            and (selected[j - 1] or selected[j + 1])
            and min(margins[j - 1], margins[j + 1]) > -2.8
        ):
            selected[j - 1 : j + 2] = [True] * 3
        # A party after an account number in a report, or an affiliation
        # in a lowercase transcript. Bound the group by layout and context.
        before = text[max(0, word.start() - 28) : word.start()]
        report = bool(re.search(r"\b[A-Za-z]?\d{5,}[ \t]+$", before))
        if not report and not re.search(r"(?i)\b(?:from|at|with) +$", before):
            continue
        end = j
        while end < min(len(words), j + 6) and company[end]:
            if end > j and text[words[end - 1].end() : words[end].start()] != " ":
                break
            item = words[end][0]
            if report and not item[0].isupper():
                break
            if not report and (
                margins[end] < -4.1
                or not item.islower()
                or item
                in {
                    "a",
                    "an",
                    "the",
                    "this",
                    "and",
                    "or",
                    "to",
                    "in",
                    "of",
                    "at",
                    "from",
                    "is",
                    "was",
                    "are",
                    "has",
                    "have",
                    "had",
                    "can",
                    "could",
                    "still",
                    "will",
                    "i",
                    "it",
                    "that",
                    "they",
                    "he",
                    "she",
                }
            ):
                break
            end += 1
        if end - j >= 2 and margins[j:end].max() > -2:
            selected[j:end] = [True] * (end - j)


def _extend(
    text: str,
    words: list[re.Match[str]],
    company: np.ndarray,
    margins: np.ndarray,
    selected: list[bool],
    j: int,
) -> bool:
    word = words[j]
    value = word[0]
    if value.lower() in _TITLE:
        return False
    neighbours = []
    for k in (j - 1, j + 1):
        if 0 <= k < len(words) and selected[k]:
            gap = text[words[min(j, k)].end() : words[max(j, k)].start()]
            if LINK.fullmatch(gap):
                neighbours.append((k, gap))
    if not neighbours:
        return False
    initial = len(value) == 1 and value.isupper()
    if len(neighbours) == 2 and (
        initial
        or value.istitle()
        or value.lower() in PARTS | {"do", "al", "bin", "ibn", "della", "dos", "das", "las"}
        or (value.lower() == "and" and (company[j - 1] or company[j + 1]))
    ):
        return True
    if initial and (
        text[word.end() : word.end() + 1] in (".", "&")
        or text[word.start() - 1 : word.start()] == "&"
    ):
        return True
    for k, gap in neighbours:
        if gap in (" ", " & ", "&", "^", "-"):
            capital = words[k][0][0].isupper()
            if capital and value[0].isupper() and margins[j] > -1.6:
                return True
            if (company[j] or not capital) and margins[j] > -1.0:
                return True
    return False


def _join(text: str, words: list[re.Match[str]], company: np.ndarray, first: int, j: int) -> bool:
    gap = text[words[j].end() : words[j + 1].start()]
    if gap == "+":  # URL-encoded space
        return True
    if not LINK.fullmatch(gap) or "\t" in gap or "  " in gap:
        return False
    if (
        "," in gap
        and (j != first or company[j] or company[j + 1])
        and not (words[j][0].isupper() and words[j + 1][0].isupper())
    ):
        return False
    previous = words[j][0]
    return "." not in gap or len(previous) == 1 or previous.lower() in PARTS


def spans(
    text: str, words: list[re.Match[str]], company: np.ndarray, margins: np.ndarray
) -> Iterator[Finding]:
    """Recover initials, particles and other weakly supported adjacent parts in either direction."""
    n = len(words)
    if not n:
        return
    keep = _structure(text, margins[-1])
    # Complete short employer fields only if the first word has plausible ORG evidence.
    index = {word.start(): i for i, word in enumerate(words)}
    for match in _EMPLOYER.finditer(text):
        starts = [m.start() for m in WORD.finditer(text, *match.span("value"))]
        first = index.get(starts[0]) if starts else None
        if first is not None and company[first] and margins[first] > -1.5:
            keep.update(starts)
    selected = [
        bool(margin >= 0 or word.start() in keep or _cue(text, word, margin))
        for word, margin in zip(words, margins, strict=True)
    ]
    # Do not promote weak evidence for common column headings between separators.
    for j, word in enumerate(words):
        if (
            margins[j] < 1
            and word.start() not in keep
            and word[0].lower() in {"qty", "total", "status", "date", "price", "amount", "name"}
            and re.search(r"[,|\t] *$", text[max(0, word.start() - 5) : word.start()])
            and re.match(r"^ *[,|\t]", text[word.end() : word.end() + 5])
        ):
            selected[j] = False
    _groups(text, words, company, margins, selected)
    for order in (range(n), range(n - 1, -1, -1)):
        for j in order:
            if not selected[j]:
                selected[j] = _extend(text, words, company, margins, selected, j)
    for j in range(n - 1):
        if words[j][0].lower() in _TITLE and selected[j + 1]:
            selected[j] = False

    i = 0
    while i < n:
        if not selected[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and selected[j + 1] and j - i < 8 and _join(text, words, company, i, j):
            j += 1
        start, end = words[i].start(), words[j].end()
        tail = words[j][0]
        if text[end : end + 1] == "." and (
            tail.lower() in {"co", "ltd", "inc", "jr", "sr"} or len(tail) == 1
        ):
            end += 1
        kind = "ORG" if company[i : j + 1].mean() >= 0.5 else "PERSON"
        yield Finding(start, end, kind, "offline-name")
        i = j + 1
