"""Optional local recognition of people and organizations in English business prose.

The input is ordinary Unicode text. No lookup service or customer list is involved.
Train once using benchmarks/evaluate_names.py, then load its JSON weights locally.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

from trusthub.vault.resolvers import Finding

# A letter with combining marks, joined by an internal apostrophe or dash. Keep the
# original offsets: casefolding the whole document would move spans such as "Straße".
_WORD = r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*"
_TOKEN = re.compile(rf"{_WORD}(?:['’‐‑-]{_WORD})*|\d+|[^\s]")
_LABELS = ("O", "PERSON", "ORG")
_TRAILING = frozenset((",", ".", "'", '"', "’", "“", "”", "-", "&", "/"))
_ROLE = {
    word: role
    for role, words in {
        "person": (
            "dr ms miss mr mrs mx prof sir judge attorney captain officer applicant claimant "
            "witness spouse mother father child daughter son sibling parent brother sister "
            "guardian dependent worker employee patient caller customer counsel plaintiff "
            "defendant member insured subscriber manager agent author director "
            "recipient contact beneficiary resident holder debtor principal buyer tenant "
            "signature signed named name behalf forename surname given dear hello hi regards "
            "wife husband aunt uncle niece nephew kids mom dad next kin visitor coach doctor "
            "advocate lawyer friend supervisor driver assessor student instructor expert "
            "informant decedent attn attention"
        ),
        "business": (
            "inc incorporated ltd limited llc llp plc pty ag sa gmbh co corp corporation bv "
            "partners company holdings group associates industries services trading "
            "brokerage agency clinic foundation trust systems bank school university "
            "office center hospital firm insurance care construction legal law "
            "finance industrial enterprise management cooperative lda sarl pllc kg partnership"
        ),
        "entity": "employer vendor provider supplier counterparty payee merchant organization",
        "speech": (
            "called asked says said sent wrote saw attended spoke reported confirmed requested "
            "phoned emailed met paid told arrived contacted wants approved needs "
            "advised texted gave denies reports states confirms"
        ),
        "link": "of de la los der den da del di van von y e et and & al bin el en do dos du",
        "date": (
            "jan feb mar apr may jun jul aug sep sept oct nov dec january february march april "
            "june july august september october november december monday tuesday wednesday "
            "thursday friday saturday sunday mon tue wed thu fri sat sun"
        ),
        "place": "street avenue drive road lane court st ave rd highway way boulevard blvd",
    }.items()
    for word in words.split()
}

# Ordinary function words and file headings make weak standalone names. They can
# still be predicted in a phrase (e.g. a surname with a lowercase particle).
_FUNCTION = frozenset(
    "a an the this that those these to from of in on with and or for is it its be at by as "
    "we he she they you my our his her their your i me us them who what when where how "
    "there here same does did no yes not new per both each none if due have has had can "
    "please will need all via after before under first last other said more see now out just "
    "one two three four five six seven eight nine zero date time number contact ref case id "
    "total amount phone email address report form copy without city state zip country "
    "account reference details type notes page receipt payroll status client file payment "
    "bank card holder letter code policy plan order invoice request serial tax license"
    .split()
)
_INTRO = frozenset(
    "named called attn by with from ask name is am its this i'm i’m he's she's dear hey hi "
    "mr mrs ms dr versus vs v regards signature sincerely".split()
)
_KIN = frozenset(
    "mother father son daughter sister brother wife husband spouse aunt uncle cousin parent "
    "parents guardian kid kids children dependents dependent sibling niece nephew friend "
    "son-in-law daughter-in-law neighbor neighbour employee colleague patient client witness "
    "witnesses customer applicant manager supervisor visitor attorney lawyer contact named "
    "called claimant resident tenant owner agent child passenger guest recipient".split()
)
_JOINERS = frozenset("de der den van von das dos la du di da del al bin el en et y &".split())
_GRAMMAR = frozenset(
    "i'm i've i'll i'd it's he's she's we're you're we're they'll they're won't can't cannot "
    "myself yourself ourselves themselves himself herself itself everyone someone everything "
    "something must would should could may been having want need after before when while "
    "only unless else previous next payment order paid complete separately thanks thank "
    "please send find through can make other such will related new later change address"
    .split()
)
_HEADERS = re.compile(
    r"(?:first|last|middle|given|family|full|legal|sur|f|l|customer|patient|employee|"
    r"employeelegal|contact|display)?name|(?:vendor|supplier|employer|company|"
    r"organization|organisation|business|firm)(?:name)?"
)
_COMPANY = re.compile(r"(?:vendor|supplier|employer|company|organi[sz]ation|business|firm)")
_ORG_CUES = frozenset(
    "employer supplier buyer bidder creditor firm company manufacturer contractor publisher "
    "lender counterparty vendor corporation business agency enterprise client "
    "organization trading payee merchant dealer shipper distributor bank".split()
)
_RELATIONS = frozenset(
    "from by for at employer named called with company vendor v vs versus defendant".split()
)
_INDUSTRY = frozenset(
    "bank shops motors insurance capital credit group finance systems holdings limited "
    "inc llc ltd sa corp services consultants cooperative management logistics partners "
    "international association laboratories manufacturing company works trading industrial "
    "office leasing publishing union industries clinic medical contracting transport "
    "engineering solutions brothers foods agency enterprises supply construction legal "
    "technologies rentals sales repairs property shipping law attorneys hardware equipment"
    .split()
)


def _proper_phrases(
    text: str, parts: list[re.Match[str]], lower: list[str], rows: list[list[str]],
    tags: list[int],
) -> Iterable[Finding]:
    """Company labels, adjacent titles and conjunctions in unpunctuated prose."""
    for i, first in enumerate(parts):
        atom = first.group()
        if (not atom[0].isalpha() or len(atom) < 2 or lower[i] in _FUNCTION
                or lower[i] in _GRAMMAR or _ROLE.get(lower[i]) in {"date", "person", "speech"}):
            continue
        nearby = lower[max(0, i - 4):i]
        cue = bool(_ORG_CUES.intersection(nearby))
        intro = i > 0 and lower[i - 1] in _RELATIONS
        structured = (i > 0 and parts[i - 1].group().isdecimal()
                      and len(parts[i - 1].group()) >= 3)
        if not (cue or intro or structured or atom[0].isupper()):
            continue
        strong = "dict=unknown" in rows[i]
        titles, linked = atom[0].isupper(), False
        for j in range(i + 1, min(i + 6, len(parts))):
            if text[parts[j - 1].end():parts[j].start()] != " ":
                break
            nxt = lower[j]
            if nxt in _JOINERS or nxt == "and":
                linked = True
                continue
            if (not nxt[0].isalpha() or nxt in _FUNCTION or nxt in _GRAMMAR
                    or _ROLE.get(nxt) in {"date", "speech", "person"}):
                break
            titles = titles and parts[j].group()[0].isupper()
            strong |= "dict=unknown" in rows[j]
            industry = nxt in _INDUSTRY
            proper = titles and (cue or (industry and intro)
                                 or (strong and (intro or structured or industry)))
            plain = (intro or cue) and ((strong and industry) or (linked and strong))
            if proper or plain:
                kind = "ORG" if cue or industry or 2 in tags[i:j + 1] else "PERSON"
                end = parts[j].end() - (2 if nxt.endswith(("'s", "’s")) else 0)
                yield Finding(first.start(), end, kind, "proper-phrase")


def _named_columns(text: str) -> Iterable[Finding]:
    """Recognition from explicit headings in simple unquoted tabular exports."""
    active: dict[int, str] = {}
    delimiter = ""
    width = offset = 0
    for line in text.splitlines(keepends=True):
        row_start = offset
        offset += len(line)
        row = line.rstrip("\r\n")
        if not row or '"' in row:
            active = {}
            continue
        if not active or row.count(delimiter) + 1 != width:
            active = {}
            delimiter = max(("|", "\t", ";", ","), key=row.count)
            if delimiter not in row:
                continue
            columns = row.split(delimiter)
            width = len(columns)
            for i, column in enumerate(columns):
                field = re.sub(r"[\s_-]+", "", column.casefold())
                if _HEADERS.fullmatch(field):
                    active[i] = "ORG" if _COMPANY.match(field) else "PERSON"
            continue
        for i, field in enumerate(row.split(delimiter)):
            value = field.strip()
            if i in active and value and len(value) <= 100 and value[0].isalpha():
                start = row_start + len(field) - len(field.lstrip())
                yield Finding(start, start + len(value), active[i], "name-column")
            row_start += len(field) + 1


@dataclass(frozen=True)
class EnglishLexicon:
    """Public dictionary cues only. No collection of known people or organizations."""

    words: frozenset[str] = frozenset()
    places: frozenset[str] = frozenset()

    @classmethod
    def load(cls, path: Path) -> EnglishLexicon:
        """Read the untouched WordNet 3.0 archive from NLTK's published package index."""
        digest = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Expected the WordNet 3.0 archive from nltk_data")
        ordinary: set[str] = set()
        places: set[str] = set()
        with ZipFile(path) as archive:
            for pos in ("noun", "verb", "adv", "adj"):
                with archive.open(f"wordnet/data.{pos}") as data:
                    for line in data:
                        if not line[:1].isdigit():
                            continue
                        fields = line.split(b"|", 1)[0].split()
                        count = int(fields[3], 16)
                        for word in fields[4:4 + 2 * count:2]:
                            lemma = word.decode("ascii").split("(")[0]
                            if lemma.islower():
                                ordinary.add(lemma)
                            elif fields[1] in (b"15", b"01") and lemma.istitle():
                                # noun.location and geographic adjectives, never person records
                                places.add(lemma.casefold())
                with archive.open(f"wordnet/{pos}.exc") as data:
                    for line in data:
                        forms = line.decode("ascii").split()
                        if len(forms) > 1 and any(w in ordinary for w in forms[1:]):
                            ordinary.add(forms[0])
        return cls(frozenset(ordinary), frozenset(places))

    def lookup(self, word: str) -> str:
        if not word[0].isalpha():
            return "-"
        if word in _FUNCTION or word in _GRAMMAR:
            return "function"
        if word in self.words:
            return "dictionary"
        if word in self.places:
            return "place"
        for tail, replacement in (
            ("s", ""), ("es", ""), ("ies", "y"), ("ing", ""), ("ing", "e"),
            ("ed", ""), ("ed", "e"), ("er", ""), ("ly", ""), ("'s", ""), ("’s", ""),
        ):
            if word.endswith(tail) and word[:-len(tail)] + replacement in self.words:
                return "dictionary"
        return "unknown"


def _parts(text: str) -> list[re.Match[str]]:
    return list(_TOKEN.finditer(text))


def _shape(word: str) -> str:
    if word.isdecimal():
        return "#" if len(word) < 3 else "##"
    if not word[0].isalpha():
        return word if word in ".,!?&:;@/()[]<>-_=+#|\"'’“”" else "symbol"
    if len(word) == 1:
        return "I" if word.isupper() else "i"
    if word.isupper():
        return "UP"
    if word.islower():
        return "low"
    return "Title" if word.istitle() else "Mixed"


def _features(
    text: str, parts: list[re.Match[str]], vocabulary: frozenset[str], lexicon: EnglishLexicon
) -> list[list[str]]:
    """Encode morphology, nearby common vocabulary, separators and role words."""
    raw = [p.group() for p in parts]
    folded = [w.casefold() for w in raw]
    shapes = [_shape(w) for w in raw]
    roles = [_ROLE.get(w, "") for w in folded]
    categories = [lexicon.lookup(w) for w in folded]
    lexical = ["^", "^"] + categories + ["$", "$"]
    words = [
        w if w in vocabulary else "?" if w[0].isalpha() else sh
        for w, sh in zip(folded, shapes, strict=True)
    ]
    gaps = ["^"]
    for i in range(1, len(parts)):
        space = text[parts[i - 1].end():parts[i].start()]
        gaps.append("N" if "\n" in space or "\r" in space else "S" if space else "J")
    gaps.append("$")
    # Pad once so the feature window is the same at both ends of a document.
    shp = ["^", "^"] + shapes + ["$", "$"]
    wrd = ["^", "^"] + words + ["$", "$"]
    rol = ["", ""] + roles + ["", ""]
    def candidate(k: int) -> bool:
        return (
            0 <= k < len(parts)
            and words[k] == "?"
            and raw[k][0].isalpha()
            and folded[k] not in _FUNCTION
            and roles[k] not in {"person", "speech", "date", "link", "place"}
            and shapes[k] not in {"i", "I"}
        )

    result = []
    for i, word in enumerate(raw):
        j = i + 2
        left, here, right = shp[j - 1:j + 2]
        common = "unknown" if wrd[j] == "?" else "familiar"
        row = [
            "dict=" + lexical[j],
            "state=" + lexical[j] + "/" + here,
            "prev-dict=" + lexical[j - 1] + "/" + lexical[j],
            "next-dict=" + lexical[j] + "/" + lexical[j + 1],
            "around=" + lexical[j - 1] + "/" + lexical[j] + "/" + lexical[j + 1],
            "bias", "s=" + here, "w=" + wrd[j], "r=" + rol[j], common,
            "lex=" + here + common,
            "len=" + str(min(len(word), 10)), "pre=" + gaps[i], "post=" + gaps[i + 1],
            "left=" + left + "/" + here, "right=" + here + "/" + right,
            "tri=" + left + "/" + here + "/" + right,
            "sep=" + gaps[i] + here + gaps[i + 1],
            "lc=" + wrd[j - 1] + "/" + here, "rc=" + here + "/" + wrd[j + 1],
            "wc=" + wrd[j - 1] + "/" + common + "/" + wrd[j + 1],
        ]
        for d in (-2, -1, 1, 2):
            key = str(d) + ":"
            row.extend((key + "w=" + wrd[j + d], key + "s=" + shp[j + d]))
            if rol[j + d]:
                row.extend((key + "r=" + rol[j + d], key + "h=" + rol[j + d] + "/" + here))
        if any(c in word for c in "-’'‐‑"):
            row.append("join=" + here)
        if not word.isascii():
            row.append("unicode=" + here)
        if word[0].isalpha():
            row.append("tail=" + folded[i][-2:])
            if folded[i] in _FUNCTION:
                row.append("function")
            if i and folded[i - 1] in _INTRO:
                row.append("introduced")
            if (i and not word.isupper() and word.istitle() and gaps[i] == "S"
                    and left == "low"):
                row.append("mid-clause-capital")
            if candidate(i):
                # Role-free shapes such as "R. SURNAME", two capitalized names,
                # or a short string of unusual words after a speech cue.
                if j > 2 and shp[j - 2] in ("I", "i") and left == "." and gaps[i] != "N":
                    row.append("after-initial")
                if here in {"Title", "UP", "Mixed"} and any(
                    candidate(k) and shapes[k] in {"Title", "UP", "Mixed"}
                    and gaps[max(i, k)] == "S"
                    for k in (i - 1, i + 1)
                ):
                    row.append("title-pair")
                if here == "low" and len(word) >= 4 and any(
                    candidate(k) and shapes[k] == "low" and gaps[max(i, k)] == "S"
                    for k in (i - 1, i + 1)
                ):
                    row.append("rare-pair")
        result.append(row)
    return result


def _predict(
    rows: list[list[str]], weights: Mapping[str, Sequence[float]], bias: float
) -> list[int]:
    """Viterbi over the three labels. The previous label is an extra learned feature."""
    scores = [0.0, -1e20, -1e20]
    links: list[list[int]] = []
    zero = (0.0, 0.0, 0.0)
    transitions = [weights.get("prev:" + str(i), zero) for i in range(3)]
    for row in rows:
        # Emphasize recall for rare lexical tokens after a role or an introduction.
        # Punctuation, headings, short codes and determiners get no recall bonus.
        bonus = 0.0
        if "unknown" in row and "dict=function" not in row and "r=date" not in row:
            bonus = bias * (0.4 if "s=UP" in row or "s=low" in row else 0.7)
            if "introduced" in row or "-1:r=person" in row or "1:r=speech" in row:
                bonus += bias * 0.8
            if "mid-clause-capital" in row or "r=business" in row:
                bonus += bias * 0.4
            if "-2:r=person" in row or "-2:r=entity" in row:
                bonus += bias * 0.6
            if "after-initial" in row:
                bonus += bias * 2.0
            if "title-pair" in row:
                bonus += bias * 0.9
            if "rare-pair" in row:
                bonus += bias * 0.45
            if "dict=unknown" in row:
                bonus += bias * 0.65
            if "dict=place" in row or "dict=dictionary" in row:
                bonus *= 0.55
        local = [0.0, bonus, bonus]
        for key in row:
            a, b, c = weights.get(key, zero)
            local[0] += a
            local[1] += b
            local[2] += c
        path = []
        for y in range(3):
            options = [scores[p] + transitions[p][y] for p in range(3)]
            best = max(range(3), key=options.__getitem__)
            local[y] += options[best]
            path.append(best)
        scores = local
        links.append(path)
    tag = max(range(3), key=scores.__getitem__)
    tags = []
    for path in reversed(links):
        tags.append(tag)
        tag = path[tag]
    tags.reverse()
    return tags


class ContextNameResolver:
    """Adds opt-in name findings alongside PatternResolver. No change to default policy."""

    name = "context-names"

    def __init__(
        self, vocabulary: frozenset[str], weights: Mapping[str, Sequence[float]], bias: float = 65,
        lexicon: EnglishLexicon = EnglishLexicon(),
    ) -> None:
        self.vocabulary = vocabulary
        self.weights = weights
        self.bias = bias
        self.lexicon = lexicon

    @classmethod
    def from_file(cls, path: Path, wordnet: Path) -> ContextNameResolver:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError("Unsupported name model version")
        return cls(frozenset(data["vocabulary"]), data["weights"], data["bias"],
                   EnglishLexicon.load(wordnet))

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> Iterable[Finding]:
        # A phrase can agree with a column or a learned span. If two match the
        # same range, prefer the explicit heading. Do not emit nested duplicates.
        covered = 0
        for item in sorted(self._candidates(text), key=lambda f: (f.start, -f.end)):
            if item.end > covered:
                covered = item.end
                yield item

    def _candidates(self, text: str) -> Iterable[Finding]:
        yield from _named_columns(text)
        parts = _parts(text)
        features = _features(text, parts, self.vocabulary, self.lexicon)
        tags = _predict(features, self.weights, self.bias)
        values = [p.group() for p in parts]
        lower = [w.casefold() for w in values]
        yield from _proper_phrases(text, parts, lower, features, tags)
        context = [False] * len(parts)
        # A relationship or explicit salutation can introduce a single name, even
        # if it is also a normal English word or the name of a place.
        for j, atom in enumerate(values):
            if not atom[0].isalpha():
                continue
            previous = lower[j - 1] if j else ""
            preceding = lower[j - 2] if j >= 2 else ""
            cue = previous in _KIN or (preceding in _KIN and previous in {":", ",", "is"})
            context[j] = (cue or previous in _INTRO or _ROLE.get(previous) == "person"
                          or previous in {"-", ">", "]", "/", "so", "did", "am", "name",
                                          "names", "at", "for", "pt", "he's", "she's",
                                          "hes", "shes", "name's", "name’s", "this"}
                          or (previous == "as" and _ROLE.get(preceding) == "person")
                          or (previous in {".", ":", ","} and _ROLE.get(preceding) == "person")
                          or (j + 1 < len(parts) and _ROLE.get(lower[j + 1]) == "speech"))
            if cue and _shape(atom) in ("Title", "Mixed") and lower[j] not in _FUNCTION:
                tags[j] = tags[j] or 1
            if (j and previous == ":" and preceding in _KIN
                    and "dict=unknown" in features[j] and len(atom) >= 3):
                tags[j] = tags[j] or 1
            if (previous in {"did", "am", "hey", "hello", "hi"}
                    and "dict=unknown" in features[j] and atom.islower() and len(atom) > 3):
                tags[j] = tags[j] or 1
        # Distinct repeated speech turns, restricted to uncommon words. Simple
        # bureaucratic field labels such as "Address:" are not speakers.
        speakers: dict[str, list[tuple[int, int]]] = {}
        for j, atom in enumerate(values):
            if (not atom[0].isalpha() or "dict=unknown" not in features[j]
                    or atom.isupper() or atom.casefold() in self.vocabulary):
                continue
            if j and "\n" not in text[parts[j - 1].end():parts[j].start()]:
                continue
            stop = j + 1
            if stop < len(parts) and len(values[stop]) == 1 and values[stop].isalpha():
                stop += 1
            if stop < len(parts) and values[stop] == ":":
                speakers.setdefault(lower[j], []).append((j, stop))
        if len(speakers) >= 2:
            for turns in speakers.values():
                if len(turns) > 1:
                    for begin, stop in turns:
                        for k in range(begin, stop):
                            tags[k], context[k] = 1, True
        # Extend only at a word boundary, never through a sentence or line break.
        # Linkers surrounded by predicted words are still part of the full name.
        original = tags.copy()
        for j in range(1, len(tags) - 2):
            if (original[j - 1] and original[j + 2] and lower[j] in _JOINERS
                    and lower[j + 1] in _JOINERS
                    and "\n" not in text[parts[j - 1].end():parts[j + 2].start()]):
                tags[j] = tags[j + 1] = original[j - 1]
        for j in range(1, len(tags) - 1):
            atom = parts[j].group()
            if (original[j - 1] and original[j + 1]
                    and (_ROLE.get(atom.casefold()) == "link" or _shape(atom) == "I")
                    and "\n" not in text[parts[j - 1].end():parts[j + 1].start()]):
                tags[j] = original[j - 1]
        for j, part in enumerate(parts):
            atom = part.group()
            word = atom.casefold()
            if tags[j] or word in _FUNCTION or _shape(atom) not in ("Title", "Mixed", "UP"):
                continue
            if word in self.vocabulary or _ROLE.get(word) not in (None, "business"):
                continue
            for k in (j - 1, j + 1):
                if 0 <= k < len(parts) and original[k]:
                    before, after = sorted((j, k))
                    if (text[parts[before].end():parts[after].start()] == " "
                            and parts[k].group()[0].isalpha()):
                        tags[j] = original[k]
                        break
        # Preserve the initial as part of the same span, including its period.
        for j in range(2, len(tags)):
            surname = parts[j].group()
            unlisted = (_shape(surname) in ("UP", "Title", "Mixed")
                        and "dict=unknown" in features[j] and len(surname) >= 3)
            if ((tags[j] or unlisted) and parts[j - 1].group() == "."
                    and len(parts[j - 2].group()) == 1
                    and parts[j - 2].group().isupper()
                    and parts[j - 2].end() == parts[j - 1].start()
                    and text[parts[j - 1].end():parts[j].start()] in ("", " ")):
                tags[j - 2] = tags[j - 1] = tags[j] = tags[j] or 1
        i = 0
        while i < len(tags):
            kind = tags[i]
            start = i
            i += 1
            if not kind or not parts[start].group()[0].isalpha():
                continue
            while i < len(tags) and tags[i] == kind:
                gap = text[parts[i - 1].end():parts[i].start()]
                if gap not in ("", " ") or parts[i].group().isdecimal():
                    break
                i += 1
            last = i - 1
            while last > start and parts[last].group() in _TRAILING:
                last -= 1
            # All-lowercase fragments in logs, code and foreign prose look unusual
            # to an English model. Require a dialogue, role, name or business cue.
            region = values[start:last + 1]
            if not any(context[start:last + 1]):
                if (all(not w[0].isupper() for w in region)
                        and not _INDUSTRY.intersection(lower[start:last + 1])
                        and not _ORG_CUES.intersection(lower[max(0, start - 3):start])
                        and not (last > start and "dict=unknown" in features[start] and
                                 (len(region[-1]) == 1 or "dict=unknown" in features[last]))):
                    continue
                if all(w.isupper() and len(w) <= 4 for w in region):
                    continue
            if last == start:
                token = values[start]
                if (len(token) == 1 or lower[start] in _GRAMMAR
                        or _ROLE.get(lower[start]) in {"date", "person"}
                        or _HEADERS.fullmatch(lower[start])
                        or "dict=function" in features[start]):
                    continue
                if not context[start] and ("dict=place" in features[start]
                        or (start + 1 < len(parts) and values[start + 1] == ":")):
                    continue
            end = parts[last].end()
            if text[end - 2:end].casefold() in ("'s", "’s"):
                end -= 2
            if end > parts[start].start():
                yield Finding(parts[start].start(), end, _LABELS[kind], self.name)
