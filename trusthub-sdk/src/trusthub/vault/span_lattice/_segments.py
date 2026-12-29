"""Score non-overlapping name spans within independent text records."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from typing import NamedTuple

KIND = ("PERSON", "ORG")
MAX_WORDS = 6
MAX_RECORD = 96
_WORD = re.compile(r"[^\W\d_]+(?:[’'][^\W\d_]+)*")
_BREAK = re.compile(r"[\r\n\v\f\u0085\u2028\u2029!?;]+")
_TITLES = "mr mrs ms mx miss dr prof rev atty judge sir madam sra sr lic dra"
_SHORT_FORMS = "st rd ave blvd co corp inc ltd llp ref tel ext dept est no vs v"
_HONORIFIC = frozenset(_TITLES.split())
_ABBR = _HONORIFIC | set(_SHORT_FORMS.split())
_GROUPS = {
    "article": ("a an the this these that those some any same each both such other our its"),
    "prep": (
        "of on by with at into out after as in before for over via to from and or until per "
        "about between under near through without around since during against"
    ),
    "aux": (
        "is be are being was were am been had have has must can cannot do does did could "
        "will would shall should might may need needs not only still already"
    ),
    "person": (
        "their his her hers theirs my me i she he we they them him it us myself you yours "
        "your who whom which whose what now here where there"
    ),
    "relation": (
        "spouse son daughter wife husband mother father child children kid kids dad mom "
        "sister parent guardian brother sibling newborn grandmother uncle aunt partner "
        "family"
    ),
    "role": (
        "clerk assistant secretary supplier buyer employer roommate instructor director "
        "counselor student principal delivery sender receiver manager recipient referee "
        "engineer supervisor parents estate borrower claimant worker person employee tenant "
        "patient witness agent client customer lawyer payee plaintiff defendant vendor "
        "provider nurse dealer donor resident taxpayer attorney appellant guardian caller "
        "signer guarantor owner beneficiary member attendee contact dependent custodian "
        "applicant driver"
    ),
    "introduce": (
        "name named names surname fname lname first last maiden middle given fullname alias "
        "aka signing signed clientname attn dear hello hi hey spoke speak called met call "
        "reached paid asked saw advised told notify welcome attended assigned scheduled "
        "thanks thank interviewed transferred"
    ),
    "firm": (
        "llc inc plc llp pc ltd corp co group associates foundation incorporated limited "
        "holdings partners consulting enterprises company corporation systems studios "
        "services industries labs ventures logistics management trust supply office builders "
        "construction capital foods clinic bank credit union school insurance traders studio "
        "bureau support network works solutions team"
    ),
    "acronym": (
        "id mrn ssn zip ein dob usd eur cad pin po api vat tax ach irs aba swift bic iban "
        "tin ip us usa ref acct gov dba dmv na asap fyi ok fax ext"
    ),
    "field": (
        "dt address addr phone mobile city state record form code receipt reference number "
        "file ticket card payment account payroll email mail check date issued total amount "
        "balance due dollar invoice project claim policy case time birth status order rate "
        "note review type subject department request reason service period plan application "
        "notes routing office memo report update tab row values"
    ),
    "date": (
        "monday tuesday wednesday thursday friday saturday sunday jan feb mar apr jun jul "
        "aug sep sept oct nov dec january february march april june july august september "
        "october november december today yesterday tomorrow week last morning evening next "
        "month months day days years year pm am"
    ),
    "road": (
        "ln road street lane drive avenue court place blvd rd dr st way apartment ave "
        "boulevard suite unit box floor building town park po county"
    ),
    "glue": ("la de di del du von da dos der le van bin el al y den das san saint jr sr ii iii iv"),
    "common": (
        "please no yes new current right left sent send reply follow requested request "
        "receive received add confirm confirmed match matches provide provided system back "
        "effective change changed manual true false now use using make pending possible just "
        "case missing information correct under open close final forwarded attached record "
        "details service prior original three four one two five eight six seven nine ten old "
        "about down keep leave don't need see example read line only go looks look first "
        "start get going many after another then yet later again once more while where when "
        "until if but else so also never any most than can full check verified verify valid "
        "found would"
    ),
}
_ROLES = {w: k for k, group in _GROUPS.items() for w in group.split()}
_ROLES.update({w: "title" for w in _HONORIFIC})
_AFFILIATION = set(_GROUPS["firm"].split())
_PARTICLE = set(_GROUPS["glue"].split())


class Word(NamedTuple):
    begin: int
    end: int
    form: str
    role: str
    lower: str
    gap: str


def _gap(sep: str) -> str:
    if not sep:
        return "~"
    if any(c.isnumeric() for c in sep):
        return "#"
    cut = sep.strip()
    if not cut:
        return " " if len(sep) == 1 else "_"
    if cut in {".", ",", "-", "/", ":", "&", "+", "|", "—", "–", "=", "'"}:
        return cut
    if cut[:1] in {'"', "“", "(", ")", "[", "]", "{", "}"}:
        return "quote"
    return "*"


def _form(raw: str) -> str:
    if len(raw) == 1:
        return "I" if raw.isupper() else "i"
    if raw.islower():
        return "l"
    if raw.isupper():
        return "U"
    return "T" if raw.istitle() else "M"


def records(text: str) -> Iterator[list[Word]]:
    line: list[Word] = []
    end = 0
    for m in _WORD.finditer(text):
        sep = text[end : m.start()]
        gap = _gap(sep)
        end_record = _BREAK.search(sep) is not None
        if line and (
            end_record
            or len(line) >= MAX_RECORD
            or ("." in sep and line[-1].lower not in _ABBR and line[-1].form != "I")
        ):
            yield line
            line = []
            gap = "~"
        if end_record:
            gap = "~"
        raw = m.group()
        stem = raw.lower().replace("’", "'")
        if stem.endswith("'s") and len(stem) > 2:
            stem = stem[:-2]
            raw = raw[:-2]
        line.append(
            Word(m.start(), m.start() + len(raw), _form(raw), _ROLES.get(stem, "?"), stem, gap)
        )
        end = m.end()
    if line:
        yield line


# Short vocabularies capture the difference between headings, verbs,
# kinship and service descriptions. Spellings of customers are absent.
_BACKGROUND_WORDS = """
    able above abroad absence absolute abstract academic accept access accidentally
    accommodation accompany accomplish accordance account accounts accurate acquired across
    act action activation active activity actual actually add added additional address adjust
    adjustment admin administrative admission adult advance advice advise advisory affidavit
    after afternoon age agenda agree agreed agreement ahead aid air alert all alleged allow
    allowance almost alone already also alt alternative although always amend among amount
    amounts analysis annual anonymous another answer anticipate anyone anything apart app
    apparently appeal appear applicant application apply appropriate approval approved
    archive area around array arrival arrive article ask asking assessment assigned
    assignment assistance assume attach attached attachment attempt attend attendance
    attribute audit authority authorization authorized auto available average awaiting aware
    away baby back background backup bad badly bag balance band bank banking barcode based
    basic basis batch bear because become before begin beginning behalf behind believe below
    benefit benefits beside best better beyond bid bill billing birth block blood body book
    booked border bought box branch break brief bring broke broken browser budget build built
    bundle business busy buy cache calendar call callback calls came cancel cannot caption
    card care carry cash catch category cause certain certainly certificate chair chance
    change changes charge chat check checked cheque child choose chosen citizen city civil
    claim clean clear clearance clearly clerk client clinic close closed cloud code cold
    collection color column com come command comment commit committee common community
    company compare compensation complaint complete completely compliance component compute
    computer concern conclusion condition conference configuration confirm confirmation
    connect connection consent consider console consumer contact contain container content
    context continue contract contribution control copied copy corporation correct cost
    counsel count country county course court courtroom cover coverage crash create credit
    creditor crime cultural currency current currently customer cut daily damage dashboard
    data database date day days deadline deal dear death debit debt debug decide decision
    declaration decline deduction deep default definition degree delay delete deliver
    delivery demand dental deny department dependent deploy deposit describe description
    design desk desktop detail details determination determined develop development device
    diagnosis dictionary did difference different difficult digital direct direction directly
    director directory disability disable discharge discount discuss display dispute
    distribution district division do doc docket document documentation dollar domain done
    double download draft drop drove due duplicate duty each early earnings easily east
    economic edit editor edu education effective either electronic eligibility email
    emergency employee employer employment empty enable end endpoint enough enrollment ensure
    enter entire entry env environment equipment error escrow especially estimate estimator
    even evening event every everyone everything evidence exactly examination example except
    exchange exhibit exist exit expansion expect expected expense expenses expiry explain
    export expression extension external extra facility fact fail failure fair fall family
    far fast feature federal fee feel few field fifth file filing fill filter final finally
    finance financial find fine finish firm firmware first fix fixed folder follow following
    food forgot form format former forms forward found fourth free fri friday friend front
    full fully function fund funding funds further gateway gave general generate get getting
    give given go going gone good goods got gov government grade grant great group grow
    growth guard guess had hand handle happen hard hardware has having head header health
    hear heard hearing held help here high himself history hold home hospital host hotel hour
    hours house household housing how however http https human hundred idea identification
    identifier identity illness image impact import important include income incoming
    increase independent index individual industry info inform information initial input
    inquiry install instance instead instruction instructions insurance insured interest
    interface internal international internet interview introduce introduction invalid
    investment invoice involved issue issued item items job join joint json judge jury just
    justice keep kept key kind knew know knowledge labor lack land language large last late
    later law lead least leave left legal legislation less let letter level library license
    life likely limit line link list little live load loan local location log login long look
    lose loss lost lot love low lower lowest machine made mail main maintain maintenance
    major make manage management manager manual many margin mark market match material matter
    may maybe mean meant measure medical medicine meet meeting member membership memo memory
    message metadata method midnight might migrate military million mind minute minutes miss
    mobile mode model module mon monday money month more morning most mostly motion move much
    multiple music must name national nature near nearly necessary need neither net network
    never new news next nice night node none noon normal north note notes notice notification
    number nursing object obligation obtain offer office officer official offset often old
    once online only open operate operation operator opposing option order org organization
    original other others outgoing output outside outstanding owner package page paid paper
    parameter parent parking part party pass password past paste path patient pattern pay
    payer payment payroll pending pension people percent perform period permission permit
    person personal petition phase phone photo physical pick pickup place plan platform play
    please point policy port portfolio position possible post power practice preferred prefix
    premium prepare prescription present press previous price primary principal print prior
    priority privacy private probably problem procedure process processing product production
    profile program project proof property protect protection protective provide provider
    public publish purchase purpose put quality quarterly query question queue quick quite
    race raise ran range rate rather reach read ready real really reason receipt receive
    received recent record reduce ref refer reference refund region register registration
    registry regular regulation reimbursement reject relation relationships release remain
    remember reminder remittance remote remove renew renewal repeat replace reply report
    reporter reports request require required research reset resident resource respond
    response responsibility restore result retry return revenue review revision right risk
    role room route row rule run said salary same sample sat saturday save savings saw say
    scan schedule school score screenshot search second secondary secret section secure
    security see seek seem seen select selected sell send senior sent separate series server
    service session set setting settlement setup several shall share shared shipping short
    should show side sign signature similar simple simply since single site situation size
    skill small social software sold somebody someone something sometimes somewhere soon
    source south space speak special specific spend spent staff stage stand standard start
    state statement status stay step still stop storage store string student study subject
    submit successful such suggest summary sun sunday supplier support sure system table tag
    take talk task tax team telephone tell temporary term terms test text thank then thing
    things think third though thought thousand through thu thursday ticket time title today
    together token told tomorrow too took tool total toward track training transaction
    transfer travel treatment trial tried try tue tuesday turn type under understand unit
    university unknown until update upload use used user username usual usually valid
    validation value variable verification verify version very view visit wage wait walk want
    wanted warning watch water web website wed wednesday week weekly well went west whatever
    when while whole why will window within without witness work worker working workspace
    world write written wrong wrote www year yesterday yet young zero zip
"""
_BACKGROUND = frozenset(_BACKGROUND_WORDS.split())
_NEGATIVE = (
    _BACKGROUND
    | {x + ending for x in _BACKGROUND if len(x) >= 3 for ending in ("s", "ed", "ing", "es")}
    | {x[:-1] + ending for x in _BACKGROUND if x.endswith("e") for ending in ("ed", "ing")}
    | {x[:-1] + "ies" for x in _BACKGROUND if x.endswith("y")}
)

_BLANK = Word(0, 0, "^", "^", "", "^")


def _boundary(w: Word, lexicon: frozenset[str]) -> str:
    if w.role != "?":
        return w.role
    return "common" if w.lower in lexicon else "rare"


def spans(line: list[Word], lexicon: frozenset[str]) -> Iterator[tuple[int, int, list[str]]]:
    """Describe candidate intervals, never consulting the text outside this record."""
    n = len(line)
    if not n:
        return
    all_capitals = all(w.form in {"U", "I"} for w in line)
    all_lower = all(w.form in {"l", "i"} for w in line)
    lower_ratio = sum(w.form == "l" for w in line) / n
    # Two sentinels serve as both the right edge and negative-index left padding.
    tags = [_boundary(w, lexicon) for w in line] + ["^", "^"]
    for lo in range(n):
        left = line[lo - 1] if lo else _BLANK
        sep = line[lo].gap if lo else "^"
        first = line[lo].form
        for hi in range(lo + 1, min(n, lo + MAX_WORDS) + 1):
            word = line[hi - 1]
            if hi > lo + 1 and (
                word.gap not in {" ", "_", ",", ".", "-", "&", "+", "–"}
                or word.begin - line[hi - 2].end > 4
            ):
                break
            if hi > lo + 1 and word.gap == "." and line[hi - 2].form != "I":
                break
            if hi > lo + 1 and word.gap == "," and hi > lo + 3:
                break
            if word.end - line[lo].begin > 78 or word.end - word.begin > 36:
                break
            right = line[hi] if hi < n else _BLANK
            chunk = line[lo:hi]
            length = hi - lo
            size = str(min(4, length))
            caps = sum(w.form in {"U", "I", "T", "M"} for w in chunk)
            shape = "cap" if caps == length else "low" if not caps else "mix"
            seen = tags[lo:hi]
            unk = sum(t == "rare" for t in seen)
            rate = "new" if unk == length else "known" if not unk else "some"
            loc = "initial" if lo == 0 else "internal"
            left_tag, right_tag = tags[lo - 1], tags[hi]
            near = left.form + first + word.form + right.form
            gaps = set(w.gap for w in chunk[1:])
            feats = [
                "bias",
                "len=" + size,
                "case=" + shape,
                "rate=" + rate,
                "pos=" + loc,
                "f=" + first,
                "l=" + word.form,
                "0=" + tags[lo],
                "1=" + tags[hi - 1],
                "lr=" + left_tag,
                "rr=" + right_tag,
                "ll=" + tags[lo - 2],
                "r2=" + tags[hi + 1],
                "lf=" + left.form,
                "rf=" + right.form,
                "ls=" + sep,
                "rs=" + right.gap,
                "shape=" + size + shape,
                "known=" + size + rate,
                "pair=" + shape + rate,
                "begin=" + loc + shape + size,
                "before=" + first + left.form + sep,
                "after=" + word.form + right.form + right.gap,
                "left=" + left_tag + shape,
                "right=" + right_tag + shape,
                "before-case=" + left.form + first,
                "after-case=" + word.form + right.form,
                "near=" + near,
                "short=" + str(min(len(w.lower) for w in chunk[:2]) <= 2),
                "mix=" + str(min(3, length - unk)) + size,
            ]
            feats.extend("tag=" + t for t in sorted(set(seen)))
            feats.extend("gap=" + g for g in sorted(gaps))
            if any(w.lower in _AFFILIATION for w in chunk):
                feats.append("business")
            if word.lower in _AFFILIATION:
                feats.append("postfix")
            if any(w.lower in _PARTICLE for w in chunk[:-1]):
                feats.append("particle")
            if any(w.form == "I" for w in chunk):
                feats.append("initial")
            if any(w.form == "U" for w in chunk):
                feats.append("allcaps")
            if any(w.form == "M" for w in chunk):
                feats.append("mixed")
            if left.form == first and sep == " ":
                feats.append("tied-left=" + first)
            if right.form == word.form and right.gap == " ":
                feats.append("tied-right=" + word.form)
            first_word, last_word = chunk[0], chunk[-1]
            seen_common = sum(w.lower in _NEGATIVE for w in chunk)
            code = "all" if seen_common == length else "none" if not seen_common else "some"
            feats.extend(
                (
                    "background=" + code + shape,
                    "bg=" + size + code,
                    "bc=" + code,
                    "c0=" + str(first_word.lower in _NEGATIVE),
                    "c1=" + str(last_word.lower in _NEGATIVE),
                    "position=" + loc + code,
                    "shape-gap=" + sep + shape + code,
                    "len-rare=" + str(min(4, unk)),
                    "full-record=" + str(length == n),
                    "caps-status=" + str(all_capitals) + shape,
                    "uncased-status=" + str(all_lower) + shape,
                    "mixed-status=" + rate + str(lower_ratio > 0.55),
                    "all-letters=" + str(sum(w.end - w.begin for w in chunk) <= 3),
                    "left-role2=" + tags[lo - 2] + left_tag,
                    "mid=" + size + first + word.form + rate,
                    "heading=" + str(right.gap in {":", "="}) + shape,
                    "previous=" + str(sep in {":", "="}) + code,
                    "rare-near=" + tags[lo - 1] + code,
                    "follows=" + tags[hi] + code,
                    "punct-" + str(gaps != {" "}) + size + shape,
                    "edge=" + str(lo == 0) + str(hi == n) + size,
                )
            )
            if left_tag in {"title", "introduce", "role", "relation"} or tags[lo - 2] in {
                "introduce",
                "relation",
            }:
                feats.append("typed-context")
                feats.append("typed-context=" + rate)
            if right_tag in {"field", "role", "relation", "date", "acronym"}:
                feats.append("typed-follow")
            if word.form == "U" and len(word.lower) <= 3:
                feats.append("acronym")
            if " " in gaps and (first_word.lower in _PARTICLE or word.lower in _PARTICLE):
                feats.append("trailing-glue")
            # Lowercase and all-caps records lose much of the casing signal.
            # Rarity relative to nearby words supplies a second source of evidence.
            near_tags = tags[max(0, lo - 3) : lo] + tags[hi : min(hi + 3, n)]
            amount_rare = sum(tag == "rare" for tag in near_tags)
            if any(w.form in {"l", "i"} for w in chunk):
                feats.append("neighboring=" + str(min(3, amount_rare)) + rate)
            if lo and tags[lo - 1] == "rare":
                feats.append("rare-before=" + shape + rate)
            if hi < n and tags[hi] == "rare":
                feats.append("rare-after=" + shape + rate)
            if unk == length and not amount_rare:
                feats.append("island=" + size)
            if right.gap in {"|", "/"} or sep in {"|", "/"}:
                feats.append("column=" + rate + shape)
            if left_tag in {"relation", "role", "title", "introduce"} and left.form == "l":
                feats.append("mention=" + shape + rate)
            yield lo, hi, feats


def _add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def marginals(
    n: int, intervals: list[tuple[int, int, float, float]]
) -> tuple[list[list[float]], list[float]]:
    """Accumulate the posterior mass of every word and interior boundary."""
    forward = [0.0] * (n + 1)
    backward = [0.0] * (n + 1)
    arcs: list[list[tuple[int, float, float]]] = [[] for _ in range(n)]
    for i, j, a, b in intervals:
        arcs[i].append((j, a, b))
    # reached[j] is the log mass entering j over name arcs alone. The
    # one-word background arc always contributes forward[j-1] as well.
    reached = [-math.inf] * (n + 1)
    for i, row in enumerate(arcs):
        if i:
            forward[i] = _add(forward[i - 1], reached[i])
        for j, a, b in row:
            s = forward[i] + _add(a, b)
            reached[j] = _add(reached[j], s)
    if n:
        forward[n] = _add(forward[n - 1], reached[n])
    for i in range(n - 1, -1, -1):
        backward[i] = backward[i + 1]
        for j, a, b in arcs[i]:
            backward[i] = _add(backward[i], backward[j] + _add(a, b))
    mass = [[0.0, 0.0] for _ in range(n)]
    joins = [0.0] * n
    for i, j, a, b in intervals:
        scale = forward[i] + backward[j] - forward[n]
        p, q = math.exp(a + scale), math.exp(b + scale)
        for h in range(i, j):
            mass[h][0] += p
            mass[h][1] += q
            if h > i:
                joins[h] += p + q
    return mass, joins


# A strong word can support an adjacent initial or connecting particle.
# Singletons require more evidence. These are cutoffs on posterior mass,
# chosen on the practice data, not guarantees of correctness.
_JOIN = 0.05
_NAME = 0.15
_SINGLE = 0.19


def decode(
    line: list[Word],
    lexicon: frozenset[str],
    weights: Mapping[str, tuple[float, float]],
) -> Iterator[tuple[int, int, str]]:
    """Return original offsets for likely names, including weakly attached neighbors."""
    arcs = []
    for i, j, features in spans(line, lexicon):
        a = b = 0.0
        for f in features:
            if f in weights:
                p, q = weights[f]
                a += p
                b += q
        arcs.append((i, j, a, b))
    mass, joins = marginals(len(line), arcs)
    i = 0
    while i < len(line):
        if sum(mass[i]) < _JOIN:
            i += 1
            continue
        j = i + 1
        while j < len(line) and j - i < MAX_WORDS and sum(mass[j]) >= _JOIN and joins[j] >= _JOIN:
            j += 1
        cutoff = _SINGLE if j == i + 1 else _NAME
        if max(map(sum, mass[i:j])) >= cutoff:
            person = sum(row[0] for row in mass[i:j])
            company = sum(row[1] for row in mass[i:j])
            yield line[i].begin, line[j - 1].end, KIND[int(company > person)]
        i = j
