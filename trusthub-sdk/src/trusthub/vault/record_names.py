"""Offline detection of English names in short notes, transcripts and exports.

Use the case-sensitive English word probabilities from spaCy Lookups Data.
They carry no entity labels. Spelling and local context supply the evidence
when capitalization is missing, as it often is in speech transcripts.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

from trusthub.vault.resolvers import Finding


def _terms(words: str) -> frozenset[str]:
    return frozenset(words.split())


# These are context words, not customer names. Keep text offsets in the original string.
_WORD = re.compile(r"[^\W\d_]+(?:[’'‐‑-][^\W\d_]+)*")
_ROLE = _terms("""
agent appellant applicant attending attn attorney atty aunt author beneficiary borrower
brother caller capt ceo cfo child claimant clerk client contact counsel customer dad
daughter daughter-in-law dear decedent defendant dependent det detective doctor dr
driver employee father fname forename forenames frau friend gp grandma grandpa guardian
guest hello herr hey hi husband interpreter judge lawyer lead lname lt madame manager
md member miss mom monsieur mother mr mrs ms mx name named neighbor np nurse officer
operator owner parent partner patient petitioner plaintiff prof professor provider pt
recipient rep reporter resident respondent rn sender sgt signed sister son son-in-law
spouse student subscriber supervisor surgeon surname suspect traveler traveller uncle
victim visitor wife witness worker
""")
_COMPANY = _terms("""
business buyer company consignee contractor dba employer firm legal-entity organisation
organization prospect sold-to supplier vendor
""")
_BUSINESS = _terms("""
ag agency associates bank bros builders bv capital clinic co communications company
construction consultants consulting contractors cooperative corp distributors electric
engineering enterprises exchange financial foods foundation gmbh group holdings
hospital inc industrial industries insurance international investments laboratories
labs limited llc llp logistics lp ltd management manufacturing networks nv oy partners
plc products properties pty pvt sa sales sarl service services shipping software
solutions spa storage studios supplies supply systems technologies trading union
university ventures works
""")
_PARTICLE = _terms("al bin da das de del della den der di dos du el en et ibn la las le van von y")
_SUFFIX = _terms("ii iii iv jr junior senior sr")

# Do not absorb a neighbouring heading, function word or date into a name.
_STOP = (
    _ROLE
    | _COMPANY
    | _terms("""
a account address after all also am amount an and any apr april are arent as asked at
aug august avenue be been being best boulevard but by called can cant card case cc cheers city code
could couldnt date dec december didnt dob does doesnt doing dont drive during each
earlier email end fax feb february file first for form fri friday from full fw fwd got
had has have he her here hes him his how i i'm id if im in invoice is isnt it its jan
january jul july jun june just lane last left look madam mail mar march may me middle
mister mon monday my need needs next no notes not nov november number oct october of off oh
ok on only or our out part party passport per phone place please re ready regards
report right road said sat saturday says security see sent sep sept september shall she shes
should shouldnt sir so social ssn staff start state street summary sun sunday taking
team tell thank thanks that thats the theirs then there these they this those though
thu thur thursday time tin to today tomorrow tue tues tuesday unit update us user v vs
want was wasnt way we wed wednesday were what where which who whose with wont working
would wouldnt yeah yep yes yesterday you your zip
""")
)
_BEFORE = re.compile(
    r"\b(?:name|(?:sur|fore|last |first |family |given )names?|contact|dependents?|"
    r"attendees?|this is|(?:hi|hey|hello)(?: dear)? this|my name is|"
    r"call me|he'?s|she'?s|it'?s|i'?m|i am|ask for|"
    r"(?:spoke|speaking) (?:to|with|w/)|on behalf of|signed by|spouse|mother|father|mom|"
    r"dad|sister|brother|partner|patient|client|the caller)"
    r"(?: is| was| named)?[ '“”\"\\\[\]:=<>./,\t-]*$",
    re.I,
)
_AFTER = re.compile(
    r"^[ \t]+(?:said|says|is calling|reports?|called|sent|wrote|emailed|"
    r"needs|wants|age|asked|signed|phoned|replied|can you)\b",
    re.I,
)
_BOUNDARY = re.compile(
    r"^(?:[ \t]*(?:$|[,;|.!?\n])|[ \t]+(?:speaking|from|at|with|here|calling)\b)", re.I
)
_TAG = re.compile(r"</?$")
_ATTRIBUTE = re.compile(r"^\s*[\w:-]+\s*=")
_TURN = re.compile(r"^[ \t]*(?::(?!//)|\d{1,2}:\d{2}\b)")
_LINE_START = re.compile(r"\s*(?:\[[^]]+\])?[\s>•–*\-]*")
_LINK = re.compile(r"(?:[ \t]{1,3}|[ \t]*[&^][ \t]*|[ \"“”]{1,3})")
_ADDRESS = re.compile(r"^\s+(?:county|street|st|road|rd|ave|avenue|way|lane|blvd|drive)\b", re.I)


@dataclass(frozen=True)
class _Word:
    value: str
    start: int
    end: int
    rare: bool  # Unusual spelling or preference for title case
    proper: bool  # Strong title-case preference, even in a lowercase transcript
    ambiguous: bool  # Comparable title and lowercase probabilities
    uncommon: bool  # Weaker evidence for extending an existing span

    @property
    def low(self) -> str:
        return self.value.lower().rstrip(".")

    @property
    def title(self) -> bool:
        return self.value[0].isupper() and (not self.value.isupper() or self.initial)

    @property
    def initial(self) -> bool:
        return len(self.low) == 1 and (self.value[0].isupper() or self.value.endswith("."))

    @property
    def likely(self) -> bool:
        return self.rare or self.proper


# Empirical cutoffs for en_lexeme_prob. Missing spellings fall below even the rare
# word threshold. A difference of 1.0 in log space strongly favors one spelling.
_UNSEEN = -21.0


def _words(text: str, logp: Mapping[str, float]) -> Iterator[_Word]:
    for m in _WORD.finditer(text):
        s, e = m.span()
        if e - s > 2 and text[e - 2 : e].lower() in ("'s", "’s"):
            e -= 2
        raw = text[s:e]
        lower = logp.get(raw.lower(), _UNSEEN)
        title = logp.get(raw.title(), _UNSEEN)
        caps = logp.get(raw.upper(), _UNSEEN)
        # Discount acronyms. A spelling absent in every case is rare, but
        # provides no evidence of preference for capital letters.
        rare = (lower < -17 or title - lower > 0.5) and caps < max(title - 0.2, -17)
        proper = title - lower > 1 and lower < -14 and title < -11.5 and title > caps
        if e - s == 1 and text[e : e + 1] == "." and raw != "v":
            e += 1
        # A word used about equally in both cases needs two contextual signals.
        ambiguous = title >= lower - 0.5 and title > -15.5 and lower < -9
        yield _Word(text[s:e], s, e, rare, proper, ambiguous, lower < -14.5 and caps < -13)


# Keep the scan bounded. Each starting position inspects at most six words.
_LIMIT = 6
_TITLES = {"mr", "mrs", "ms", "mx", "dr", "prof", "sgt", "lt", "det", "capt", "atty"}
_SHORT_FORM = {"bros", "st", "co", "inc", "ltd"}
_AFFILIATION = {"from", "with", "at"}
_MONTH_NAMES = {"april", "may", "june", "august"}
_LOCATIVE = {"in", "near", "via", "port", "room"}
_CONTEXT = {"except", "cc", "ask", "tell", "by", "for"}


def _business_phrase(text: str, window: list[_Word]) -> int:
    """A lower-case affiliation with an explicit right boundary, e.g. a comma."""
    has_uncommon = False
    for i, word in enumerate(window[:5]):
        if i and not _LINK.fullmatch(text[window[i - 1].end : word.start]):
            break
        if not word.value.islower() or (word.low in _STOP and word.low not in ("and", "city")):
            break
        has_uncommon |= word.uncommon
        if (
            i
            and (has_uncommon or word.low in _BUSINESS)
            and word.low not in ("and", "city")
            and text[word.end : word.end + 1] in {"", ",", ".", ";", "\n", "|"}
        ):
            return i + 1
    return 0


def _continues(text: str, window: list[_Word], i: int, cued: bool) -> bool:
    first, prev, word = window[0], window[i - 1], window[i]
    if word.start - prev.end > 4 or len(word.value) > 48:
        return False
    gap = text[prev.end : word.start]
    if gap == ", " and word.low in _BUSINESS and (word.title or word.value.isupper()):
        return True
    if gap == ", ":
        # Surname, Given. Do not combine adjacent arbitrary CSV columns.
        return (
            i == 1
            and (first.likely or cued)
            and (word.likely or (cued and (word.title or word.value.isupper())))
            and not first.value.islower()
            and not word.value.islower()
        )
    if gap == ". " and prev.low in _SHORT_FORM and word.title:
        return True
    if not _LINK.fullmatch(gap) and not (not gap and prev.initial and word.initial):
        return False
    if word.low in _SUFFIX:
        return True
    if word.initial:
        # Explicit separators disambiguate initials such as I and V from prose.
        if "&" in gap or "^" in gap:
            return True
        if word.low in ("i", "v") and not word.value.endswith("."):
            return False
        if prev.initial and not (prev.value.endswith(".") and word.value.endswith(".")):
            return False
        return (
            word.value.endswith(".")
            or first.value.isupper()
            or (first.likely and not (i + 1 < len(window) and window[i + 1].initial))
        )
    if word.low in _PARTICLE:
        return i + 1 < len(window)
    if word.low in _BUSINESS and (word.title or word.value.isupper() or cued or first.likely):
        return True
    # A common word may be a surname in "my name is … … speaking". Require
    # both an introduction and an explicit right boundary to extend the match.
    surname = word.low not in _STOP or word.low in {"lane", "street", "may"}
    if cued and i == 1 and surname and word.value.islower() and first.value.islower():
        right = text[word.end : word.end + 32]
        if _AFTER.match(right) or (_BOUNDARY.match(right) and (first.likely or first.ambiguous)):
            return True
    if word.low in _STOP and not (surname and cued and word.title):
        return False
    if word.title or (any(p in word.low for p in "-'’") and any(c.isupper() for c in word.value)):
        return True
    if word.value.isupper():
        return (word.uncommon and first.value.isupper()) or (word.likely and cued)
    if not first.value.islower() or i >= 4:
        return False
    next_low = window[i + 1].low if i + 1 < len(window) else ""
    return (
        word.likely
        or (len(word.low) == 1 and first.likely)
        or (
            word.uncommon
            and (
                cued or first.likely or "&" in text[first.start : word.start] or next_low in _SUFFIX
            )
        )
        or next_low in _BUSINESS
    )


def _span(text: str, window: list[_Word], cued: bool) -> list[_Word]:
    end = 1
    while end < len(window) and _continues(text, window, end, cued):
        end += 1
        if window[end - 1].low in _SUFFIX:
            break
    while end > 1 and window[end - 1].low in _PARTICLE:
        end -= 1
    return window[:end]


def _group(span: list[_Word], surface: str, before: str, cued: bool) -> bool:
    """Demand stronger evidence for all-caps headings than for title case."""
    if all(t.initial for t in span):
        return False
    strong = sum(t.likely and not t.initial and t.low not in _PARTICLE for t in span)
    if span[0].value.isupper() and not span[0].initial:
        table = before.endswith("|") or "^" in surface
        return (
            (table and span[-1].uncommon or cued and ", " in surface)
            and all(t.value.isupper() for t in span)
        ) or (strong > 0 and (cued or table or strong >= 2 or any(t.proper for t in span)))
    if not cued and span[-1].low == "county":
        return False
    return (
        strong > 0
        or cued
        or (len(span) >= 3 and all(t.title for t in span))
        or all(t.uncommon and t.title for t in span)
        or span[-1].low in _BUSINESS
        or "&" in surface
    )


def _single(w: _Word, before: str, after: str, cued: bool, prev: str) -> bool:
    """Stand-alone names lack the evidence of a neighboring name part."""
    if len(w.low) < 2 or w.low in _STOP:
        return False
    if not cued and (
        re.match(r"[ \t]*=", after) or before.endswith("://") or re.match(r"[ \t]+\d+\.\d+", after)
    ):
        return False
    if w.value.isupper():
        return (before.endswith("|") and len(w.low) >= 4) or (cued and w.likely)
    if not cued and (
        _ADDRESS.match(after) or prev in _LOCATIVE or (not w.value.istitle() and w.title)
    ):
        return False
    if (
        w.title
        and w.value.istitle()
        and prev in _CONTEXT
        and (w.uncommon or not after.strip(" .!?\t\n\r"))
    ):
        return True
    if cued and (w.likely or w.title or (w.ambiguous and _BOUNDARY.match(after))):
        return True
    if w.title and (w.proper or (w.rare and w.value.istitle() and len(w.low) >= 3)):
        return True
    if (
        w.value.islower()
        and w.proper
        and len(w.low) >= 4
        and "-" not in w.low
        and not re.match(r"\.\w", after)
    ):
        return True
    start = _LINE_START.fullmatch(before.rsplit("\n", 1)[-1])
    return w.likely and (
        bool(start and _TURN.match(after)) or bool(_AFTER.match(after)) or not after.strip()
    )


def _previous(text: str, previous: _Word | None, w: _Word) -> str:
    if previous is None or w.start - previous.end > 12:
        return ""
    gap = text[previous.end : w.start]
    if "." in gap and previous.low not in _TITLES:
        return ""
    if gap.strip(" \t:-.\"'=,"):
        return ""
    return previous.low


def _match(text: str, window: list[_Word], prev: str) -> tuple[int, str] | None:
    first = window[0]
    before = text[max(0, first.start - 64) : first.start]
    after = text[first.end : first.end + 40]
    if (
        len(first.low) > 48
        or (before and before[-1] in "_#@0123456789")
        or after.startswith(("_", "@"))
        or after[:1].isdigit()
    ):
        return None
    if _TAG.search(before) and (after.startswith(">") or _ATTRIBUTE.match(after)):
        return None
    if prev in _AFFILIATION or prev in _COMPANY:
        count = _business_phrase(text, window)
        if count:
            return count, "ORG"
    cued = bool(_BEFORE.search(before) or prev in _ROLE or prev in _COMPANY)
    as_initial = first.initial and (first.value.endswith(".") or first.low != "i")
    as_month_name = (
        first.low in _MONTH_NAMES
        and len(window) > 1
        and window[1].title
        and (cued or window[1].likely)
    )
    if first.low in _STOP and not (as_initial or as_month_name):
        return None
    if first.value.islower() and not (
        cued
        or (first.likely and len(first.low) >= 3)
        or (after.lstrip().startswith("&") and first.uncommon)
    ):
        return None
    span = _span(text, window, cued)
    surface = text[first.start : span[-1].end]
    if len(span) > 1:
        if not _group(span, surface, before, cued):
            return None
    elif not _single(first, before, after, cued, prev):
        return None
    tail = span[-1]
    business = (
        prev in _COMPANY
        or tail.low in _BUSINESS
        or "&" in surface
        or (
            not cued
            and len(span) > 1
            and not tail.likely
            and len(tail.low) > 1
            and tail.low not in _SUFFIX
            and (
                tail.low.endswith(("ing", "ics", "ies"))
                or (not tail.uncommon and not tail.ambiguous)
            )
        )
    )
    return len(span), "ORG" if business else "PERSON"


class RecordNameResolver:
    """Opt-in detector using a caller-supplied word table.

    Pass the case-sensitive English log probabilities from spaCy Lookups Data
    (en_lexeme_prob.json). See benchmarks/record_names.py for the pinned version.
    No file or network access, cross-document learning or field labels. PERSON
    and ORG are approximate. Use alongside the existing pattern resolver.
    """

    name = "record-names"

    def __init__(self, log_frequencies: Mapping[str, float]) -> None:
        if not log_frequencies:
            raise ValueError("Expected a case-sensitive English frequency table")
        self._logp = log_frequencies

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> Iterator[Finding]:
        words = list(_words(text, self._logp))
        i = 0
        while i < len(words):
            prev = _previous(text, words[i - 1] if i else None, words[i])
            match = _match(text, words[i : i + _LIMIT], prev)
            if match is None:
                i += 1
                continue
            size, kind = match
            yield Finding(words[i].start, words[i + size - 1].end, kind, "record-name")
            i += size
