"""An opt-in, list-free name resolver for short English business messages.

Uses case and local context, without looking up customer records. It favours
recall over perfect boundaries. Ambiguous words and headings can be masked,
and lower-case names in running prose can be missed. Keep the pattern resolver
for numbers and addresses. Review output before sharing it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence

from trusthub.vault.resolvers import Finding

# Keep internal apostrophes and hyphens in names. The lookarounds exclude runs
# embedded in reference numbers. Horizontal spaces only between name parts.
_WORD = re.compile(r"(?<!\w)[^\W\d_]+(?:[-'’][^\W\d_]+)*(?!\w)|&")
_GAP = re.compile(r'(?:\+|[ \t]["“]?|["”.,][ \t])')
_JOIN = set("de del della du di la le el da dos das den do des van der von y en and of &".split())
_ROLES = set("""
    adjuster agent applicant attn attorney aunt beneficiary best brother buyer called caller
    child claimant client contact counsel customer dad daughter daughter-in-law daughters dear
    debtor defendant dependents director donor dr employee father frau guardian guest hello
    hey hi holder husband insured judge landlord lawyer madam manager member miss mom mother
    mr mrs ms mx name named neighbor nephew niece nurse officer owner passenger patient pax
    payee payer payor plaintiff prof pt recipient regards rn seller sender sgt signed signer
    sincerely sir sister son son-in-law sons speaking spouse supervisor supplier tenant thanks
    uncle user vendor visitor wife witness
""".split())
_ORG = set("""
    accounting ag agency associates association bank bros bv capital center centre clinic club
    co company construction consultancy contractors cooperative corp corporation council
    credit design electric engineering enterprise enterprises equipment exchange family
    financial foods foundation fund glass gmbh group health holdings hospital inc industries
    institute insurance international investments laboratories laboratory labs law lda limited
    llc llp logistics ltd management manufacturing media networks oy partners payment payments
    plc press project realty rentals sa sarl school service services software solutions spa
    srl storage studio supply systems technologies technology trading transit transport trust
    union university works
""".split())
# Sentence starters, form labels and administrative terms are common false positives.
_SKIP = set("""
    a about above account accounts acct action actual add additional address after again age
    agent agreement all already also am amex amount an and annual any appellant application
    approval approved apr april are around as asked assigned assistant at attached attachment
    attachments attending aug august authorization automated available avenue back balance
    bank be been before benefit benefits between bill billing birth board booking born bot box
    branch business but by call called caller calling can card cards care case category cc
    cell change changes chapter chat check city civil claim claimant class clerk client
    clients close code coming comment company complaint complaints completed compliance
    conditions conference confidential confirmation confirmed consultant contact contract copy
    could counsel county court coverage credit current currently cust custody customer
    customers data date day dec december decision decisions delay delivered delivery demo
    department dept detail details diagnosis did didn't dismissed disposition division do dob
    docket docs doctor document does don't due during each edit eight ein eligibility email
    employee employer enclosed enough entry error event everyone exchange exhibit existing exp
    expected expiration expire ext family fax feb february federal fee file final findings
    first five fixed follow following for form forms forwarded four fraud fri friday from full
    further fw fwd general getting given going great group had handoff has hasn't have haven't
    having he header health hearing help her here high his history home host house household
    how i i'm i've iam iban id identification if ignore image immediate in incident include
    including info information inquiry instruction instructions insurance intake interested
    internal interview invoice ip is issue it item its it’s jan january jul july jun june just
    keep kind lab lane last late legal let let's letter limit line list loan log login looking
    low lower madam mail manager manual mar march mastercard may mean medical meeting member
    members memorandum message mobile mon monday month more mrn much my name national need
    needs network new next nine no nobody normal not note notes nothing notice nov november
    now number oct october of off office oh ok old on one only operations or order others our
    outstanding over overdue owner page paid part pass passport passports password patient pay
    payment payments payroll pending permanent petition petitioner phone plan plate please po
    policies policy port portal posted previous previously prior private problem process
    product project prompt property proposed provider question questions raise rate rates re
    ready really reason receipt receive received recent record ref reference refund regarding
    register related relations renewal reply report reporter request requested requester
    residents responding result return review risk road role room routing said sales sat
    saturday say says scan schedule sec second secretary section security see send sending
    sent sep sept september service seven she shipment should show signature signed sir six
    small so social some somebody sorry source ssn staff start state statement status steps
    still stored street subject subtotal summary sun sunday support sure system task tax team
    technician tel temp ten terms test text thank thanks that the their them then there these
    they this those three thu thursday ticket tickets time timesheet tin to today tomorrow
    total tracking transaction transcript transfer travel trial trying tue tuesday twelve two
    type uh unit up update upper us user username valid validity value vat vendor vendors
    verification verified version very via victim visa visible void wait waiting want
    warehouse was we wed wednesday well were what when where which who why will wire with
    within without won't work worker working would writing yeah yep yes yesterday you your
    yours zero
""".split())
_CUE = re.compile(
    r"(?:\b(?:i am|i['’]?m|this is|ask for|goes by|speaking with|spoke to|"
    r"name(?: (?:is|as)| on (?:it|(?:the )?card)(?: is)?)?|he['’]?s|she['’]?s|"
    r"(?:mom|dad|wife|kid|child|customer|patient|client|driver|guy|company) is|"
    r"calling from|work for|signed by|on behalf of|its|it['’]s)\b|"
    r"\b(?:hi|dear|hey|hello)[ ,]+(?:it['’]?s|this)\b|"
    r"\b(?:work|employer|company) +-|"
    r"\b(?:regarding|versus|v|vs|in favou?r of|lawyer is at|(?:msg|text|message) from)\b|"
    r"\b(?:first|surname|last|family|given|nm|full_name|first_name|last_name)['\x22]?[:=])"
    r"[ \t,:?.='\x22\[\]-]*$",
    re.I,
)
# Upper-case name fields in delimited forms and records. Keep the separators
# between distinct columns, including any empty columns.
_FIELD = re.compile(r"(?:(?<=\|)|(?<=\t))[A-Z][A-Z'’-]{2,}(?=[|\t])")
_COMPOUND = re.compile(r"\b[A-Z][A-Z'’-]+(?:\^[A-Z][A-Z'’-]*){1,4}\b")
_PASSPORT = re.compile(r"\bP<[A-Z]{3}([A-Z]+(?:<[A-Z]+)*<<[A-Z]+(?:<[A-Z]+)*)")
_SPEAKER = re.compile(r"(?:[-*>]|\[[\d:/, -]+\])?\s*[^\W\d_]{3,}(?: [a-z]\.?)?:[ \t]+\w", re.I)
_SAID = set("""
    agrees asked asks called came can cannot claims contacted couldn't emailed filed gave had
    has is left lives moved needs phoned provided replied reported reports requested said says
    sent should sign signed spoke states told wants was went will won't would wrote
""".split())
_EMPLOYMENT = set("from at with for".split())
_LINK = set("tell told says except and with kids are for you by witnesses lead call did w".split())
_NEVER_START = _SKIP | _ROLES
_TIME = re.compile(r"\d{1,2}:\d{2}\s*$")
_TURN = re.compile(r"\s*(?:[-*>]|\[[\d:/, -]+])")
_AFFILIATION = re.compile(r"\b(?:at|from|for|with)\s+$", re.I)
_FIELDS = set("visitor guest caller patient holder pax sender payer payee user recipient".split())
_STRONG = set("mr mrs dr ms mx prof name wife husband pt attn hi hey dear hello".split())
_AMBIGUOUS = set("may june august april will de van".split())
# A dotted legal suffix is part of the organization, including its periods.
_DOTTED = re.compile(r"(?:\.[a-zA-Z]){1,4}\.?(?!\w)")

_ADDRESS = set("road street drive lane avenue boulevard plaza square suite".split())


def _key(value: str) -> str:
    return value.casefold().removesuffix("'s").removesuffix("’s")


class _Line:
    """A word index local to one line. Spans use the original string's offsets."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.words = list(_WORD.finditer(text))
        self.keys = [_key(w.group()) for w in self.words]
        self.cap = [any(c.isupper() for c in w.group()) for w in self.words]
        self.n = len(self.words)

    def _speaker(self) -> bool:
        line = self.text.lstrip()
        return bool(_SPEAKER.match(line)) and (
            bool(_TURN.match(line))
            or (line[:1].islower() and len(line.partition(":")[2].split()) >= 2)
        )

    def _lowercase(self, i: int, prev: str, following: str, prefix: str, after: str) -> bool:
        # In informal messages use the surrounding turn, list or clause as evidence.
        if prefix.strip() in {"-", "*", ">"} and (self.n <= 2 or after.startswith(".")):
            return True
        if prev in _LINK and following in _SAID:
            return True
        if prefix.endswith(", ") and after.startswith(", ") and following in {"his", "her"}:
            return True
        if i + 1 >= self.n or not after.startswith(" "):
            return False
        stop = self.words[i + 1].end()
        tail = self.text[stop:stop + 2]
        if (i == 0 and tail == " /") or prefix.endswith(" / "):
            return True
        if prev == "is" and tail.startswith(","):
            return True
        if len(following) == 1 and i + 2 == self.n and prefix.endswith(". "):
            return True
        return prefix.endswith((", ", ") ")) and (
            any(k in _ORG for k in self.keys[i + 1:i + 3]) or following in {"en", "and", "&"}
        )

    def _extend(self, i: int, cue: bool, prefix: str) -> int:
        # Commit a particle or conjunction only if another name part follows it.
        end = i + 1
        for j in range(end, min(self.n, i + 7)):
            left, right = self.keys[j - 1], self.keys[j]
            gap = self.text[self.words[j - 1].end():self.words[j].start()]
            if not gap and "&" in (left, right):
                if right != "&" and self.cap[j]:
                    end = j + 1
                continue
            if not _GAP.fullmatch(gap):
                break
            dotted = len(right) == 1 and _DOTTED.match(self.text, self.words[j].end())
            if dotted:
                return j + 1
            if gap.startswith(",") and right not in _ORG:
                inverted = cue or self.words[i].group().isupper() or prefix.endswith(('"', "|"))
                if j != i + 1 or not self.cap[j] or not inverted:
                    break
            if gap.startswith(".") and len(left) > 1 and left != "bros":
                break
            if right == "and" and self.cap[i] and not any(
                k in _ORG for k in self.keys[i:j + 4]
            ):
                break
            if right in _JOIN:
                continue
            if right in _ADDRESS or right in _ROLES or right in {"v", "vs", "versus"}:
                break
            if right in _SKIP and len(right) > 1 and right not in _ORG:
                break
            if not self.cap[j] and (self.cap[i] or j >= i + 4 or right in _SAID):
                break
            end = j + 1
        return end

    def _singleton(self, i: int, prev: str, following: str, cue: bool, org: bool) -> bool:
        word = self.words[i]
        value = word.group()
        title = value[0].isupper() and not value.isupper()
        if i == 0 and self._speaker():
            return True
        short_code = value.isupper() and len(value) <= 4 and prev not in _STRONG
        if cue and not short_code and (not org or title):
            return True
        if not title:
            return False
        prefix = self.text[max(0, word.start() - 50):word.start()]
        after = self.text[word.end():word.end() + 8]
        before = prefix.rstrip()
        # Reports, short signatures, salutations, isolated fields and timestamps.
        return (
            following in _SAID or following == "and" or prev in _LINK
            or value.endswith(("'s", "’s"))
            or (self.n == 1 and len(value) >= 3 and after.strip() in ("", ","))
            or (i == self.n - 1 and not after.strip() and (
                before.endswith((".", ",")) or len(prefix) - len(before) >= 3
            ))
            or after.lstrip().startswith(("|", '"'))
            or (after.startswith(",") and (i == 0 or before.endswith((".", "?", "!"))))
            or (i == 0 and after.lstrip().startswith("-"))
            or (before.endswith((",", "(", '"', "|", ">")) and after.startswith((",", '"', " ")))
            or bool(re.match(r"\s+(?:\d\d?:\d\d|\()", after) or _TIME.search(prefix))
        )

    def _candidate(self, i: int, last_end: int) -> tuple[int, int, str] | None:
        word = self.words[i]
        start = word.start()
        prefix = self.text[max(0, start - 50):start]
        after = self.text[word.end():word.end() + 8]
        key = self.keys[i]
        next_title = i + 1 < self.n and self.cap[i + 1]
        initial = len(word.group()) == 1 and (
            (word.group().isupper() and (
                after.startswith((".", "&")) or (next_title and key not in {"a", "i", "v"})
            )) or (after.startswith(". ") and (
                i == 0 or prefix.endswith(": ") or _key(prefix.strip()) in _ROLES
            ))
        )
        if after.startswith("@") or prefix.endswith("@") or key == "&":
            return None
        if len(word.group()) == 1 and not initial:
            return None
        if key in _NEVER_START and not (next_title and (initial or key in _AMBIGUOUS)):
            return None

        prev = self.keys[i - 1] if i and start - self.words[i - 1].end() <= 16 else ""
        following = self.keys[i + 1] if i + 1 < self.n else ""
        affiliation = prev in ("company", "employer", "vendor", "supplier") or (
            prev in _EMPLOYMENT and i == last_end + 1 and last_end > 0
            and bool(_AFFILIATION.search(prefix))
        )
        labelled = prev in _ROLES and (
            self.cap[i] or prev in _STRONG or prev in ("signed", "called", "named")
            or (":" in prefix[-4:] and prev in _FIELDS)
        )
        cue = labelled or affiliation or bool(_CUE.search(prefix))
        if not self.cap[i] and not cue:
            cue = initial or self._lowercase(i, prev, following, prefix, after)
            if not cue and not (i == 0 and self._speaker()):
                return None

        end = self._extend(i, cue, prefix)
        org = affiliation or any(k in _ORG or k == "&" for k in self.keys[i:end])
        stop = self.words[end - 1].end()
        if end == i + 1:
            if initial or not self._singleton(i, prev, following, cue, org):
                return None
        elif self.text[start:stop].isupper():
            # All caps headings are weak evidence without a field or label.
            field = prefix.rstrip().endswith(("|", ";", "-", "/O")) or (
                self.text[stop:stop + 4] in (" A/C", " a/c")
            ) or (
                end == self.n and len(key) > 3 and len(self.keys[end - 1]) > 3
            )
            role = end < self.n and self.keys[end] in _ROLES
            if not (cue or org or initial or field or role or "," in self.text[start:stop]):
                return None

        if len(self.keys[end - 1]) == 1 and (suffix := _DOTTED.match(self.text, stop)):
            stop = suffix.end()
            while end < self.n and self.words[end].end() <= stop:
                end += 1
            org = True
        return end, stop, "ORG" if org else "PERSON"

    def find(self, offset: int) -> Iterable[Finding]:
        for regex, group in ((_FIELD, 0), (_COMPOUND, 0), (_PASSPORT, 1)):
            for match in regex.finditer(self.text):
                if _key(match.group(group)) not in _NEVER_START:
                    start, end = match.span(group)
                    yield Finding(offset + start, offset + end, "PERSON", "fast-names")

        i = last_end = 0
        while i < self.n:
            candidate = self._candidate(i, last_end)
            if candidate is None:
                i += 1
                continue
            start = self.words[i].start()
            i, stop, kind = candidate
            yield Finding(offset + start, offset + stop, kind, "fast-names")
            last_end = i


class FastNameResolver:
    """Detect likely personal and organization names using only the current text."""

    name = "fast-names"

    def find(self, text: str) -> Iterable[Finding]:
        offset = 0
        for line in text.splitlines(keepends=True):
            yield from _Line(line).find(offset)
            offset += len(line)

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
