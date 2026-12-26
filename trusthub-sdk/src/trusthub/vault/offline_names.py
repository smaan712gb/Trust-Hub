"""Optional, offline CPU resolver. Predict names from nearby words and typography."""
from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

from trusthub.vault.resolvers import Finding

_WORD = re.compile(r"[^\W_]+(?:[-’'][^\W_]+)*")
_ORG = frozenset("""
llc ltd limited group partners holdings associates corp co corporation company sa plc
gmbh bv foundation trust logistics technologies industries labs systems services
health solutions agency holdings clinic llp enterprises studio partners inc company
school hospital care insurance medical bank bankshares credit union ltd nonprofit
legal consulting capital consulting farms industrial works financial association
international center centre university college municipal transport construction
""".split())
_FIELD = frozenset("""
name names mr ms mrs dr miss by at for from with to and dear hello hi thanks
contact client patient author claimant worker owner employer employee applicant
dear applicant tenant customer supplier vendor company recipient sender manager
signed called is son daughter mother father brother sister spouse husband wife
landlord worker advisor agent coach partner client customer cfo ceo director
caller beneficiary dependent insured representative attorney officer please
""".split())
_TIME = frozenset("""
monday tuesday wednesday thursday friday saturday sunday mon tue wed thu fri sat sun
january february march april june july august september october november december
jan feb mar apr jun jul aug sep oct nov dec
""".split())


_PERSON_CUE = frozenset("""
dr mr ms mrs miss prof from to by called named signed dear hi hello thanks is
wife husband daughter mother father spouse son sister brother client worker caller
owner patient employee claimant tenant customer lawyer contact beneficiary
""".split())
_HEADER = frozenset("""
application report date telephone phone cell mobile email address number account
code form id passport document please kindly payment send received dear invoice
amount total issued visit bank claimant customer patient reference policy member
contact client case name beneficiary employer worker date client field employee
registered status request signed new manager director agent type notes cardholder
surname transaction invoice recipient sender received reason due details response
""".split())


_ROLES = frozenset("""
sender receiver merchant agent rep customer visitor patient guest speaker assistant user self
caller applicant agent lawyer attorney lawyer chat counsel solicitor provider tenant claimant
supervisor operator administrator moderator worker staff doctor manager director officer clerk
address country state passport licence nationality signature insured branch authorized legal
effective reference payroll country travel flight kindly documents records hello thanks hi
""".split())
_INTRO = re.compile(
    r"(?:\b(?:hey|hi|hello|dear|its|it's|i'm|called|signed|did|says|named|"
    r"this is|this|name as|are you|ask for|speak to|speaker|contact|spoke to|msg from)"
    r"|\b(?:visitor|guest|client|employee|name|applicant|patient|owner|worker|caller):) +$"
)
_SIGNATURE = re.compile(r"(?:^|\n) *[-–—] *$")
_SPEAKER = re.compile(r"(?:^|\n) *(?:[-–—] *)?$")
_VERB = re.compile(r" +(is|has|was|needs|said|asks|spoke|will|wants|signed|reports|called)\b")


def _features(
    text: str, spans: list[re.Match[str]], common: dict[str, int]
) -> Iterable[list[float]]:

    local: list[list[float]] = []
    for i, match in enumerate(spans):
        token = match.group()
        word = token.casefold()
        prev = spans[i - 1].end() if i else 0
        after = spans[i + 1].start() if i + 1 < len(spans) else len(text)
        gap = text[prev:match.start()]
        front, tail = gap[-6:], text[match.end():min(after, match.end()+6)]
        local.append([
            len(token), int(token.istitle()), int(token.isupper()), int(token.islower()),
            int(token[0].isupper()), int(token.isalpha()), int(token.isascii()),
            int(any(c.isdigit() for c in token)), int('-' in token),
            int("'" in token or '’' in token),
            int(word in _ORG), int(word in _FIELD), int(word in _TIME), common.get(word, 0),
            int(i == 0 or '\n' in gap), int(tail.startswith(':')), int(':' in front),
            int(',' in front), int('.' in front), int('(' in front), int('@' in gap),
            int('@' in tail), int('.' in tail), int(',' in tail), int('\n' in tail),
            int('/' in gap), int('/' in tail), int('"' in gap), int('"' in tail),
            int(gap == ' '), int(tail == ' '), int(tail.startswith('(')),
            int(i == len(spans)-1), int(front.rstrip().endswith('=')),
        ])
    if not local:
        return
    empty = [-1.0] * len(local[0])
    rows = [empty, empty, *local, empty, empty]
    for i in range(2, len(rows)-2):
        yield rows[i] + rows[i-1] + rows[i+1] + rows[i-2][:14] + rows[i+2][:14]


@lru_cache(maxsize=1)
def _model() -> dict[str, Any]:
    path = Path(__file__).with_name('name_trees.json')
    parameters: dict[str, Any] = json.loads(path.read_text(encoding='utf-8'))
    return parameters


def _margin(row: list[float], model: dict[str, Any]) -> float:
    score: float = model['prior']
    for tree in model['trees']:
        i = 0
        while True:
            node = tree[i]
            if len(node) == 1:
                score += node[0]
                break
            feature, cut, left, right = node
            i = left if row[feature] <= cut else right
    return score


class OfflineNamesResolver:
    """Detect person and organization spans without a runtime model server or directory."""

    name = 'offline_names'

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> Iterable[Finding]:
        spans = list(_WORD.finditer(text))
        if not spans:
            return
        model = _model()
        rows = _features(text, spans, model['common'])
        scores = [_margin(row, model) for row in rows]
        keep = [v >= -1.25 for v in scores]
        # Expand only within the same phrase. Never bridge newlines or take
        # an entire record because it contains one promising name.
        particles = {'da', 'de', 'del', 'la', 'le', 'di', 'al', 'du', 'van', 'von'}
        for i, match in enumerate(spans):
            word = match.group()
            key = word.casefold()
            if not word[0].isalpha():
                continue
            before = spans[i-1].group().casefold() if i else ''
            after = spans[i+1].group().casefold() if i+1 < len(spans) else ''
            gap = text[spans[i-1].end():match.start()] if i else ''
            tail = text[match.end():match.end()+2]
            if key in _HEADER or key in _TIME:
                if scores[i] < 0 or tail.startswith(':'):
                    keep[i] = False
                continue
            if (key not in model['common'] and word[0].isupper()
                    and (after in {'said','reported','replied','called','signed','asked','wrote'}
                         or word.endswith(("'s","’s")) or (not i and tail.startswith(',')))):
                keep[i] = True
            if ((before in _PERSON_CUE | {'at','versus','vs','v'} and gap == ' ')
                or (':' in gap and before in
                    {'pax','name','applicant','patient','owner','contact'})):
                if key not in model['common'] and scores[i] >= -5.0 and len(word) >= 3:
                    keep[i] = True
            if after in {'vs','v','versus'} and scores[i] > -3.5:
                keep[i] = True
            if word.istitle() and scores[i] >= -1.9 and not tail.startswith(':'):
                keep[i] = True
            if not word[0].isupper() and key in model['common'] and scores[i] < 0:
                keep[i] = False
        # Conversational names include uncased signatures and speakers.
        # Use the surrounding utterance, even when the token itself is rare.
        for i, match in enumerate(spans):
            word = match.group()
            key = word.casefold()
            if (not word[0].isalpha() or key in _HEADER or key in _TIME
                    or key in _ROLES or len(word) < 2):
                continue
            recent = text[max(0, match.start()-48):match.start()].casefold()
            following = text[match.end():match.end()+30].casefold()
            cue = _INTRO.search(recent)
            signed = _SIGNATURE.search(recent) and not following.strip()
            subject = _VERB.match(following) and word[0].isupper()
            speaker = (_SPEAKER.search(recent) and following.startswith(':')
                       and not word.isupper() and scores[i] > -3.5)
            if (cue or signed or subject or speaker) and scores[i] >= -5.0:
                if key not in model['common'] or word.istitle() and scores[i] >= -1.0:
                    keep[i] = True
            if i+1 < len(spans) and key not in model['common'] and scores[i] > -2.8:
                right = spans[i+1]
                next_word = right.group().casefold()
                if (word[0].isupper() or ':' in recent[-3:] or cue) and (
                        right.start() == match.end()+1 and text[match.end()] == ' '
                        and next_word not in model['common'] and next_word not in _ROLES
                        and next_word not in _HEADER and scores[i+1] > -2.8
                        and right.group()[0].isalpha()):
                    keep[i] = keep[i+1] = True
        for i, yes in enumerate(keep.copy()):
            if not yes:
                continue
            for step in (-1,1):
                for j in range(i+step,i+4*step,step):
                    if not 0 <= j < len(spans):
                        break
                    a,b = sorted((j-step,j))
                    gap = text[spans[a].end():spans[b].start()]
                    if gap not in (' ','. ',' & '):
                        break
                    word = spans[j].group()
                    key = word.casefold()
                    if key in particles or key in _ORG or (key == 'and' and 0 < j < len(spans)-1):
                        continue
                    if (key in _HEADER or key in _TIME or not word[0].isalpha()
                            or key in model['common'] or scores[j] < -5.5):
                        break
                    if (word[0].isupper() or key.isalpha() and (
                        abs(j-i)>1 or len(word) == 1 and gap == '. ' or scores[j] > -2.5
                    ) or '-' in word):
                        for m in range(min(j,i),max(j,i)+1):
                            keep[m] = True
                    break
        for i, match in enumerate(spans):
            key = match.group().casefold()
            prev = i > 0 and keep[i-1]
            nxt = i+1 < len(keep) and keep[i+1]
            if (prev and nxt and key in particles | {'and','of'}
                    and text[spans[i-1].end():match.start()] == ' '
                    and text[match.end():spans[i+1].start()] == ' '):
                keep[i] = True
            if prev and key in _ORG and text[spans[i-1].end():match.start()] == ' ':
                keep[i] = True
            if not prev and not nxt and scores[i] < -0.5 and (
                key in _ORG or len(key)==1 or key in model['common']
            ):
                keep[i] = False

            if not prev and not nxt and key in _HEADER | _TIME:
                keep[i] = False
            if not prev and not nxt:
                if key in _ROLES and scores[i] < 0:
                    keep[i] = False
                if (match.group().islower() and scores[i] < 0
                        and key in model['common']):
                    keep[i] = False
                if (match.end() < len(text) and text[match.end()] == ':'
                        and match.group().isupper() and scores[i] < 0):
                    keep[i] = False

        # Ordinary single-word headings, acronyms and incidental prose are
        # expensive false alarms. Require evidence of use as a name.
        for i, match in enumerate(spans):
            if not keep[i]:
                continue
            word = match.group()
            key = word.casefold()
            recent = text[max(0, match.start()-48):match.start()].casefold()
            following = text[match.end():match.end()+30].casefold()
            joined = any(
                0 <= j < len(spans) and keep[j] and
                text[spans[min(i,j)].end():spans[max(i,j)].start()] in
                (' ', '. ', ', ', ' & ', '  ') for j in (i-1,i+1)
            )
            if joined:
                continue
            ends_field = following.startswith(':')
            speaker = ends_field and _SPEAKER.search(recent) and not word.isupper()
            context = (_INTRO.search(recent) or speaker or _VERB.match(following)
                       or (_SIGNATURE.search(recent) and not following.strip()))
            if key in _ROLES or key in _HEADER or key in _TIME:
                keep[i] = False
            elif ends_field and not speaker:
                keep[i] = False
            elif not context:
                if word.isupper() or len(word) < 3:
                    keep[i] = scores[i] >= 0.8
                elif key.endswith(('ing','tion','ment','ly')) and scores[i] < 0.5:
                    keep[i] = False
                elif word.islower():
                    keep[i] = scores[i] >= 0 or (following.startswith(',') and scores[i] > -2.2)
                elif scores[i] < -0.85 and not (
                    word.endswith(("'s","’s")) or following.startswith(',') or '-' in word
                ):
                    keep[i] = False
        # Restore structure that token-local probabilities miss in support logs.
        for i, match in enumerate(spans):
            word = match.group()
            key = word.casefold()
            if (not word[0].isalpha() or key in _HEADER or key in _TIME or key in _ROLES
                    or key in model['common'] or len(word) < 2):
                continue
            before = text[max(0, match.start()-50):match.start()].casefold()
            after = text[match.end():match.end()+30].casefold()
            at_start = not before or before.endswith(('\n', '\n- ', '\n> '))
            chat = (after.startswith(':') and (before.endswith(('] ', 'agent ', 'rep '))
                    or at_start and not word.isupper() and scores[i] > -3.5))
            timed = (at_start and re.match(r' +\d\d?:\d\d\b', after)
                     or word.istitle() and re.search(r'\d\d?:\d\d +$', before))
            tabular = before.endswith(('|','\t')) and after.startswith(('|','\t'))
            closing = ((at_start or before.endswith(('. ', 'sincerely, ', 'regards, ')))
                       and not after.strip() and word.istitle())
            relative = re.search(
                r"\b(?:told|wife|husband|aunt|uncle|sister|brother|daughter|mom is|"
                r"son|attn|pt|w/|name on it is|hes|she's|he's) +$", before)
            if chat or timed or closing or relative or (tabular and scores[i] >= -3.5):
                keep[i] = True
            if word.istitle() and after.startswith((' (', ' - ')) and scores[i] > -3.0:
                keep[i] = True
            if i+1 < len(spans) and (at_start or relative or before.endswith(('/ ', ': '))):
                right = spans[i+1]
                if (text[match.end():right.start()] == ' ' and scores[i] >= -4.0
                        and scores[i+1] >= -3.0 and right.group()[0].isalpha()
                        and right.group().casefold() not in model['common']):
                    keep[i] = keep[i+1] = True
        start = None
        for i, yes in enumerate(keep):
            if not yes:
                continue
            if start is None:
                start = i
            if (i + 1 < len(spans) and i - start < 9 and keep[i+1]
                    and text[spans[i].end():spans[i+1].start()] in (' ', '. ', ', ', ' & ', '  ')):
                continue
            company = any(t.group().casefold() in _ORG for t in spans[start:i+1])
            yield Finding(spans[start].start(), spans[i].end(), 'ORG' if company else 'PERSON',
                          self.name)
            start = None
