"""Opt-in recognition of names in English correspondence and records."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from trusthub.vault._name_fields import record_ranges
from trusthub.vault.resolvers import Finding

# Slice the original text throughout. Case folding the entire document would
# move offsets after some Unicode letters. Keep hyphens and apostrophes inside words.
_LETTERS = r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*"
_WORD = re.compile(
    rf"(?<!\w)(?:(?:[^\W\d_]\.){{1,4}}[^\W\d_]|{_LETTERS}(?:[-'’‐‑]{_LETTERS})*)(?!\w)"
)
_POSSESSIVE = re.compile("['’]s$", re.IGNORECASE)
_SPACE = re.compile(r"[ \t]+|[ \t]*[&^+][ \t]*")


def _terms(words: str) -> frozenset[str]:
    return frozenset(words.split())


_PARTICLES = _terms("al ben bin da de del della den der di do dos du e el en la le van von")
_ENDINGS = _terms(
    """ab ag bv co corp corporation fz-llc gmbh inc incorporated kg lda limited llc llp lp ltd
    kk nv oy plc pllc pty pvt sa sarl sas spa srl sro"""
)
_BUSINESS = _ENDINGS | _terms(
    """agency associates bank brewing brothers bros capital care clinic company consulting
    construction cooperative credit dental design engineering enterprises exchange finance
    financial foundation foods group holdings hospital hotels industries insurance international
    academy institute labs law limited logistics medical parts partners pharmacy school
    service services solutions
    systems technologies technology trading transport trust university works"""
)
# These are frequent boundaries of proper names in notes, dates and form fields.
_BOUNDARY = _terms(
    """a about account acct action address admin after afternoon age agent agreement all am
    amount an and any applicant application approved apr april are area as assistant
    associated at attorney aug august authorization available bank before beneficiary benefit
    best bic birth booking born bot bug build business but by callback caller can card case
    category change check child children city claim claimant class clerk client cliente code
    comment companion company complainant confidential confirmation consent contact contract
    copy cost could counsel county court credit cust customer date dear debtor dec december
    decision defendant delivery department deputy description details district do dob docket
    doctor document dr driver due ein email employee employer error escort estimated evening
    exhibit external false family father fax feb february fee field file find first for form
    forward fri friday from full general given good guest he he's hello her here hey hi him
    his hold holder host household how husband i i'm i've iban id if im in incoming inform
    information insurance intake interpreter invoice is issue it its i’m i’ve jan january job
    judge jul july jun june kin label last later legal letter line loan location log login
    mail manager mar march may me medical meet meeting member message minor mobile mon monday
    morning mother mr mrn mrs ms mx my name new next no none not note notes notify nov
    november null number nurse oct october of office officer old on or order other our out
    outgoing owner parent part passengers passport patient payment payroll period permanent
    person personal phone plaintiff plan please pm policy position price prof program property
    provider public pupil quote rates re reach reason received recipient ref reference regards
    release report request requester required respondent return rider sales sat saturday
    security self senior sep sept september service she she's shift signature signed signer
    sincerely sister so social source sponsor ssn staff standard start state status steps
    subject summary sun sunday supervisor supplier support surname team terms text thank
    thanks that the their there they they're they’re this thu thursday ticket time tin to
    today tomorrow total tracking transfer travelers trial true tue tuesday type unit up
    update us user v value vendor versus victim visitor volume vs was we we'll we're wed
    wednesday we’ll we’re what when where which who why wife will wire with witness worker
    workers would yes yesterday you you'll your you’ll zip"""
)
# In uncapitalized speech a verb or number often tells us where to stop.
_SPEECH = _terms(
    """above adult again almost also amend anonymous anymore approval asked asking asks attached
    back be become been being below between call called calling came center changed charges
    checking collect complete currently day days did does doing done dont earlier eight else
    ends established even every exactly extension five following found four gave get going got
    guy had half has have having held help hes into item just late left limit listed long
    looking lost made master mismatch missing more move moved moving national need needs never
    nine nobody now num occurred off oh ok once one online only over paid paperwork past per
    previous prompted put ready really receipt recent reception removed reported reports
    review right room said same saved saw say says see seen send sent seven shall showing
    since six somebody somehow someone something soon sorry spelled statement states stay
    stepdad still stop such sure tell ten thats them then thread three till told travel trying
    two unable under unknown until urgent valid verification verified very visited wait
    waiting want wanted wants week weekend well went were window withheld within without work
    working worksheet writing wrote year yep yet zero"""
)
_STOP = _BOUNDARY | _SPEECH | _terms(
    """pending declined redacted withheld unspecified unavailable processing rejected
    formerly previously recently info warn warning important notice subtotal overtime
    remaining hourly always look call-back lets here’s here's sign approve reply receive
    respond agree accept take takes took query whenever anytime asap whether twice logged
    should offline everybody unassigned immediately"""
)
_STREET = _terms(
    """avenue ave blvd boulevard circle court ct drive dr lane ln pkwy place pl rd road
    st street way"""
)

_ROLE = re.compile(
    r"\b(?:adjuster|agent|applicant|assistant|aunt|attorney|beneficiary|boss|brother|caller|"
    r"caregiver|child|children|claimant|client|colleague|companion|contact(?: person)?|"
    r"advisor|adviser|buyer|creditor|cousin|consultant|insured|pharmacist|physician|representative|"
    r"counsel|customer|dad|daughter|deputy|emergency|escort|interpreter|next of kin|nickname|"
    r"benefactor|coordinator|delegate|travell?er|author|host|purchaser|sponsor|managing partner|"
    r"user|team[- ]?mate|co[- ]?worker|"
    r"defendant|dependent|director|doctor|driver|employee|father|friend|guardian|guest|holder|"
    r"husband|guy|kid|lawyer|lead|manager|member|mom|mother|neighbou?r|nephew|niece|nurse|owner|"
    r"parent|partner|passenger|patient|plaintiff|pt|recipient|rep|resident|respondent|sister|"
    r"pupil|rider|son|spouse|staff|supervisor|tenant|uncle|visitor|wife|witness(?:es)?|worker)s?"
    r"(?:[- ]in[- ]law)?"
    r"(?: #?\d{1,2})?(?: is| are| was)?(?:[ \t,/:=|–—\-]+|\r?\n[ \t]*)$", re.I,
)
_INTRO = re.compile(
    r"\b(?:(?:(?:first|last|given|family|full|sur|fore|[fl])?[ _]?names?|given|family|signed|"
    r"cardholder|attn|pt|pax|payee|holder|mr|mrs|ms|mx|miss|dr|prof|ofc|sgt)"
    r"(?: on (?:the )?(?:card|file|it))?(?: is| as| was)?[ \t.:=|>'\"\[\-]+|"
    r"(?:i['’]?m|i am|this is|its|it['’]s|me llamo|je m'appelle|named|goes by|ask for|"
    r"call me|(?:re)?assigned to|"
    r"hi|hey|hello|hi this|hey this|dear this|soy|signé|responsable|called|"
    r"good morning|good afternoon|good evening|ask|talk to|tell|spoke to|spoke with|"
    r"he['’]?s|she['’]?s|my name['’]s|"
    r"(?:message|text|msg) from|(?:your )?name\?\s*>?|name['’]s|(?:know|known) (?:me )?as|"
    r"(?:card|form) says|de parte de|on behalf of|signed by|handled by|c/o)[ ,]+|"
    r"(?:from|to|cc|bcc|sender|reply-to|recipient|author|attention)[ \t]*[:=][ \t]+|"
    r"(?:regards|thanks|sincerely|cheers|signed)[,\s]+)$", re.I,
)
_ORGANIZATION = re.compile(
    r"\b(?:company|corporation|supplier|vendor|employer|firm|org|organisation|organization|"
    r"business|contractor|merchant|insurer|dba|trading as|work(?:ed|s)? (?:at|for)|"
    r"employed by|work(?= *[:=-])|workplace|bank,|(?:team|now|formerly) at|"
    r"(?:sold|bill|ship|remit|pay|payable) to(?: the order of)?|"
    r"(?:lawyer|attorney|agent|rep) (?:is )?at)"
    r"(?: name)?(?: is| was)?[ \t:=|–—\-]+$", re.I,
)
_SPEAKING = re.compile(
    r"\b(?:ask|tell|call|book|email|talk to|spoke (?:to|with)|met with|addressed to|care of|"
    r"left with|looking for|cc|contact for|in touch with|"
    r"asked for|that would be|lives with|handled by|attention|am|between|visit|answer from|"
    r"(?:my |our )?(?:rep|sister|brother|father|mother|manager)|"
    r"represented by|forward to|handed to|cared for|w/)[ ,]+$", re.I,
)
_LINK = re.compile(r"\b(?:and|or|for|from|by|on|to|with|at|of|is|about|was|via) +$", re.I)
_VERB = re.compile(
    r"\s+(?:agreed|asked|call|called|came|can|could|couldn't|did|gave|had|has|is|left|lives|"
    r"handled|moved|needs|paid|reports|replied|replies|responded|said|says|sent|signed|told|"
    r"wants|was|will|would|wrote|works|worked|speaking)\b", re.I,
)
# "May was cold" and "June works for me" usually refer to months.
# Require stronger evidence for these words outside an explicit introduction.
_PERSON_ACTION = re.compile(
    r"\s+(?:asked|called|paid|replied|responded|said|says|sent|signed|told|wrote|"
    r"work(?:s|ed) (?:at|for) (?!me\b|you\b|us\b|them\b))\b", re.I,
)
_REFERENCE = re.compile(
    r"\b(?:call|called|contact|dear|except|for|from|hello|hey|hi|met|saw|spoke to|tell|told|"
    r"says|said|to|with|w/|and|cc|can|could|copy|welcome|regards|thanks|thank you|best|"
    r"sincerely|cheers|gracias|groet|are you)[ ,\n]+$", re.I,
)
_INVERTED = re.compile(r"""(?:["“]|[|;:=\t] *|\b(?:name|last|patient|client) +)$""", re.I)
_CHAT = re.compile(r"(?:\n|^)(?:[-*>] |\[\d[^\]\n]{0,20}\] )?$")
_NUMERIC_ROW = re.compile(r"(?:\d|[=:\t;|/]) *$")
_LOWER_ROLE = re.compile(
    r"(?:\b(?:is|as|are|pt|wife|husband|mom|dad|at|for|employed by|dba) |[:=/|\-][ \t]*)$", re.I,
)
_SIGNATURE = re.compile(r"(?:^|\n)[-—] $")
_PROPERTY = re.compile(
    r"\b(?:file|item|product|location|order|street|column|table|label) name[ :=]+$", re.I,
)
_OPPONENT = re.compile(r"\b(?:v|vs|versus)\.? +$", re.I)
_VERSUS = re.compile(r" +(?:v|vs|versus)\.? +\w", re.I)
_DEPARTMENT = re.compile(
    r" in (?:accounts?|accounting|finance|marketing|payroll|sales|shipping|receiving|hr|it)\b",
    re.I,
)
_FIELD_KEY = re.compile(r"""["']?\s*[:=]""")
_PRONOUN = re.compile(r"\b(?:it['’]?s|he['’]?s|she['’]?s|i am|i['’]?m) $", re.I)
_PARTY = re.compile(r"\b(?:called|named|dba) $", re.I)
_TIMESTAMP = re.compile(r"(?:^|\n)[ \t]*\[?\d{1,2}:\d\d(?::\d\d)?\]?[ \t]+(?:[-–—] )?$")
_QUESTION = re.compile(r"\b(?:does|did|can|will|could|would) $", re.I)
_ACTION = re.compile(r" (?:call|send|sign|approve|reply|come|receive|respond|agree|accept)\b", re.I)
_LIST = re.compile(r"\s+(?:and|or)\s+[\w’'-]+\s+(?:can|could|will|would|has|is)\b", re.I)


@dataclass(frozen=True)
class _Word:
    text: str
    start: int
    end: int

    @property
    def key(self) -> str:
        return self.text.casefold().replace(".", "")

    @property
    def capital(self) -> bool:
        return any(c.isupper() for c in self.text)


def _words(text: str) -> list[_Word]:
    words = []
    for match in _WORD.finditer(text):
        value = _POSSESSIVE.sub("", match.group())
        words.append(_Word(value, match.start(), match.start() + len(value)))
    return words


def _joined(previous: _Word, word: _Word, gap: str, *, inverted: bool) -> bool:
    if gap == "/" and len(previous.text) > 2 and len(word.text) > 2:
        return previous.text.isupper() and word.text.isupper()
    if len(gap) > 3:
        return False
    if gap.startswith(".") and (
        len(previous.text) == 1 or "." in previous.text or previous.key in _BUSINESS
    ):
        gap = gap[1:] or " "
    if gap.startswith(",") and (word.key in _ENDINGS or word.key in {"jr", "sr"} or inverted):
        gap = gap[1:] or " "
    if gap.strip() in {'"', "“", "”"} and word.capital and len(previous.text) > 1:
        return True
    return bool(_SPACE.fullmatch(gap))


def _span(text: str, words: list[_Word], index: int, company: bool) -> int:
    """Return the index after a possible name, excluding trailing lowercase particles."""
    first = words[index]
    end = index + 1
    for j in range(end, min(index + 7, len(words))):
        previous, word = words[j - 1], words[j]
        invert = j == index + 1 and word.capital and bool(
            _INVERTED.search(text[max(0, first.start - 32):first.start])
        )
        if text.startswith("=", word.end) and text[previous.end:word.start] == "&":
            break
        if not _joined(previous, word, text[previous.end:word.start], inverted=invert):
            break
        if word.key in _PARTICLES:
            # A capitalized particle can also stand alone as a family name.
            if first.capital and word.capital and len(word.text) > 1:
                end = j + 1
            continue
        if word.key in {"of", "and", "the"} and (
            company or first.key in _BUSINESS
            or any(t.key in _BUSINESS for t in words[j + 1:j + 3])
        ):
            continue
        if not word.capital and first.capital and word.key not in _ENDINGS:
            break
        if (
            word.key in _STOP
            and word.key not in _BUSINESS
            and not (len(word.text) == 1 and word.capital and word.key != "i")
            and not (word.key in {"may", "june", "august"} and not first.capital)
        ):
            break
        if (
            len(word.text) > 1 and word.text.isupper() and not first.text.isupper()
            and word.key not in _ENDINGS and word.key not in {"ii", "iii", "iv"}
            and not (j == index + 1 and len(word.text) >= 4
                     and re.match(r"[ \t]*(?:[/\n,;|]|$)", text[word.end:word.end + 12]))
        ):
            break  # field code after a name
        end = j + 1
        if word.key in _ENDINGS:
            break
    return end


def _single(word: _Word, before: str, after: str) -> bool:
    """Look for a column, addressee, speaker or signature around a single word."""
    if re.match(r"[ \t]*\|", after) and re.search(r"(^|[\n|]) *$", before):
        return len(word.text) > (3 if word.text.isupper() else 2)
    if before.endswith(("|", "| ")) and (not after or after[0] in " |\n"):
        return True
    if word.text.isupper():
        if len(word.text) <= 3:
            return False
        return bool(
            (before.endswith((";", ",")) and after.startswith((";", ",")))
            or (before.isupper() and (_REFERENCE.search(before) or _VERB.match(after)))
        )
    return bool(
        _REFERENCE.search(before)
        or re.match(r" (?:and|or)\s+[A-Z]", after, re.I)
        or before.endswith(("— ", "– "))
        or _VERB.match(after)
        or re.match(r"\s*\(\d|['’]s\b| +\d\d?:\d\d\b", after)
        or re.search(r"\d\d:\d\d[ \]]+$", before)
        or (not after.strip() and before.endswith(("\n", ". ", " - ")))
        or (after.startswith((",", " - ")) and (_CHAT.search(before) or before.endswith(". ")))
        or (before.endswith(("(", "> ", "| ")) and after.startswith((",", "|", " ", ")")))
        or (before.endswith(('"', "“")) and after.startswith(('"', "”")))
    )


def _likely(
    first: _Word, last: _Word, before: str, after: str, speakers: set[str], company: bool
) -> bool:
    if last.key in _STREET or (first is last and (first.key == "home" or len(first.text) < 2)):
        return False
    if (
        _PRONOUN.search(before) and not first.capital
        and len(first.text) > 4 and first.text.endswith(("ing", "ed", "ly"))
    ):
        return False
    if _FIELD_KEY.match(after) and (before.endswith(('"', "'")) or (
        first is last and before.endswith("\n") and first.key not in speakers
        and len(first.text) > 1
    )):
        return False
    if first is last and (
        (_QUESTION.search(before) and _ACTION.match(after))
        or (_TIMESTAMP.search(before) and re.match(r"[ \t]*(?:>|:|\t|\r?\n|$)", after))
        or (before.endswith("<") and after.startswith("> ") and _CHAT.search(before[:-1]))
        or (before.endswith(", ") and re.match(r", (?:her|his|their) ", after, re.I))
        or (_LIST.match(after) and before.endswith(" "))
        or (before.endswith((" and ", " or ")) and _VERB.match(after))
    ):
        return True
    if _DEPARTMENT.match(after) or (_VERB.match(after) and _REFERENCE.search(before)):
        return True
    # A descriptive property is not an introduction (e.g. "file name: ...").
    if _PROPERTY.search(before):
        return False
    if company or _INTRO.search(before) or _OPPONENT.search(before) or _VERSUS.match(after):
        return True
    adjacent = before.rsplit("\n", 1)[-1][-32:] + after.split("\n", 1)[0][:18]
    if _ROLE.search(before) and (
        first.capital or _LOWER_ROLE.search(before) or adjacent.islower() and first is not last
        or (first is last and re.match(r"[.?!](?:[ \t]*$|\n)", after))
    ):
        return True
    if _CHAT.search(before) and after.startswith(": ") and (
        before.endswith(("] ", "- ")) or first.key in speakers or len(last.text) == 1
    ):
        return True
    if first is not last and (
        before.casefold().endswith(" " + last.text.casefold() + " / ")
        or (after.startswith(" / ") and last.key in after.split("\n")[0].casefold().split()[1:3])
    ):
        return True
    if not first.capital:
        # A preposition alone is a weak clue. Reserve it for uncased speech.
        if before.endswith(("|", "| ")) and after.startswith(("|", "\n")):
            return len(first.text) > 2
        if adjacent.islower() and (
            _SPEAKING.search(before)
            or (first is not last and _VERB.match(after) and before.endswith((". ", "\n")))
            or before.endswith(("— ", "– ", " + "))
            or (
                first is not last and _LINK.search(before)
                and len(last.text) >= 2 and len(first.text) != 2
                and not first.key.endswith(("ed", "ing", "ly"))
            )
        ):
            return True
        if not after.strip() and (_SIGNATURE.search(before) or len(last.text) == 1):
            return True
        return (
            first is not last and last.key in _BUSINESS
            and len(first.text) > 5 and before.endswith((", ", "\n"))
        )
    if first is last:
        return _single(first, before, after) or bool(
            first.text.isupper() and _SPEAKING.search(before)
        )
    if len(first.text) == 1 and _LINK.search(before):
        return True
    # A row of capitals alone can be a heading. Look for an actual record.
    if first.text.isupper() and last.text.isupper() and last.key not in _ENDINGS:
        if re.match(r" (?:MS|MRS?|DR)\b", after):
            return True
        if not _NUMERIC_ROW.search(before) and len(first.text) < 4 and len(last.text) < 6:
            return False
        if len(first.text) < 3 and len(last.text) < 4:
            return False
        if after.startswith(("\n", ":")) and not _NUMERIC_ROW.search(before):
            if before.endswith(" ") and len(last.text) >= 5:
                return True
            return bool(re.match(r"\n\d", after))
    return True


class LocalNameResolver:
    """Look for people and organizations without a directory, model or network call.

    Intended for English notes, messages and forms. Combine with PatternResolver for
    identifiers. It cannot reliably distinguish places and headings from proper names.
    """

    name = "local-names"

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> Iterable[Finding]:
        # A header or an explicit key can disambiguate short, uncased names.
        ranges = list(record_ranges(text))
        if not ranges:
            yield from self._prose(text)
            return
        covered = bytearray(len(text))
        fields = []
        for start, end, kind in ranges:
            covered[start:end] = b"\1" * (end - start)
            if kind:
                fields.append(Finding(start, end, kind, self.name))
        fields.extend(f for f in self._prose(text) if 0 in covered[f.start:f.end])
        yield from sorted(fields, key=lambda f: f.start)

    def _prose(self, text: str) -> Iterable[Finding]:
        words = _words(text)
        # Repeated keys at line starts can be speakers in an uncased chat.
        counts = Counter(m[1].casefold() for m in re.finditer(r"(?m)^([^\W\d_]+): ", text))
        speakers = {k for k, n in counts.items() if n > 1}
        # In a short transcript each participant may get just one turn.
        tags = {m[1].casefold() for m in re.finditer(r"(?m)^([A-Z]{2,20}): (?=[^\W\d_])", text)}
        if len(tags - _STOP) > 1:
            speakers.update(tags)
        last_name_end = -1
        i = 0
        while i < len(words):
            first = words[i]
            i += 1
            before = text[max(0, first.start - 72):first.start]
            if first.key in _STOP:
                initial = len(first.text) == 1 and text.startswith(".", first.end)
                field = before.endswith((",", "|", ";")) and first.text.istitle()
                named = (
                    first.key in {"may", "will", "jan", "jun", "june", "august", "new"}
                    and i < len(words) and len(words[i].text) > 1 and words[i].capital
                    and text[first.end:words[i].start] == " "
                )
                institution = first.key in _BUSINESS and text.startswith(" of ", first.end)
                # A month or modal can also be the name supplied in an introduction.
                introduced = (
                    first.key in {"may", "will", "jun", "june", "august", "jan"}
                    and (first.capital or first.key != "will")
                    and (
                        _INTRO.search(before) or _ROLE.search(before)
                        or (first.capital and _PERSON_ACTION.match(text[first.end:first.end + 24]))
                        or before.casefold().endswith("call ")
                    )
                )
                if not introduced and not (first.capital and (
                    initial or field or named or institution
                )):
                    continue
            # A speaker will often introduce their affiliation immediately afterwards.
            company = bool(
                _ORGANIZATION.search(before)
                and (first.capital or _LOWER_ROLE.search(before))
            ) or (
                last_name_end >= 0 and first.start - last_name_end < 10
                and text[last_name_end:first.start].removeprefix(",").strip().lower()
                in {"at", "from", "with"}
            )
            partner = i < len(words) and words[i].key == "and" and bool(_PARTY.search(before))
            j = _span(text, words, i - 1, company or partner)
            last = words[j - 1]
            after = text[last.end:last.end + 55]
            if first is not last and re.match(r", +attn\b", after, re.I):
                company = True
            if not _likely(first, last, before, after, speakers, company):
                continue
            business = (
                company or partner or first.key in _BUSINESS or last.key in _BUSINESS
                or "&" in text[first.start:last.end]
            )
            yield Finding(first.start, last.end, "ORG" if business else "PERSON", self.name)
            last_name_end = last.end
            i = j
