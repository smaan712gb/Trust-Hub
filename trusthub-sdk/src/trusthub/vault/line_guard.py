"""Local, non-generative classification of name tokens and structured values.

Only neighbours within the same physical line contribute features. No learned
state is updated at inference time. Fit once on labelled synthetic examples,
then use next to the normal PatternResolver.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from random import Random

from trusthub.vault.resolvers import AMOUNT_PATTERNS, Finding, PatternResolver

_WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*|[^\s\w]|_")
_CUES = re.compile(
    r"\b(?:dr|mr|mrs|ms|dear|hi|hello|signature|signed|name|called|alias|mom|mum|dad|son|"
    r"daughter|wife|husband|sister|brother|parent|child|daughter-in-law|son-in-law|"
    r"teacher|visitor|patient|nurse|driver|spouse|agent|adjuster|attorney|officer|"
    r"contact|lawyer|manager|employee|worker|owner|beneficiary|recipient|staff|"
    r"client|claimant|customer|caller|tenant|applicant|payee|guardian|borrower|"
    r"kids|children|aunt|uncle|debtor|guest|hey|spoke with|ask for|"
    r"speaking to|this is|goes by|my name is|named|im|i'm|hes|shes)"
    r"(?: (?:is|are|was))?[.: ,\t-]{1,6}$", re.I,
)
_ACTION = re.compile(
    r"\s+(?:said|says|spoke|reported|signed|sent|asked|works|"
    r"wrote|saw|will|wants|came|left|told|called|is|was|has|needs|went|and|reports|replied)\b",
    re.I,
)
_CALENDAR = re.compile(
    r"(?:mon|tue|wed|thu|fri|sat|sun|monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|january|february|march|april|may|june|"
    r"july|august|september|october|november|december)(?:['’]?s)?", re.I,
)
_EXTRA = PatternResolver(AMOUNT_PATTERNS, strict=True)


def _shape(word: str) -> str:
    if not word:
        return "_"
    if not word.isalnum() and len(word) == 1:
        return word
    if any(c.isdecimal() for c in word):
        return "digit" if word.isdecimal() else "code"
    if word.isupper():
        return "cap" if len(word) == 1 else "upper"
    if word[0].isupper():
        return "title"
    return "lc" if word.islower() else "mix"


def _words(line: str, vocabulary: set[str]) -> Iterable[tuple[int, int, list[str]]]:
    words = list(_WORD.finditer(line))
    # Two neighbours in each direction. Unfamiliar words contribute shape only.
    raw = ["", ""] + [m[0] for m in words] + ["", ""]
    shapes = [_shape(w) for w in raw]
    known = [w.casefold() if w.casefold() in vocabulary else "" for w in raw]
    for i, word in enumerate(words, 2):
        v = raw[i]
        if not v[0].isalpha() or any(c.isdecimal() for c in v):
            continue
        a, b, c, d, e = shapes[i - 2:i + 3]
        length = str(min(len(v), 6))
        shape = c + str(bool(known[i]))
        features = [
            "bias", "form=" + c, "known=" + shape, "len=" + length, shape + length,
            "p=" + b, "n=" + d, "pair=" + b + d, "left=" + b + shape,
            "right=" + shape + d, "l2=" + a + b + c, "r2=" + c + d + e,
            "triple=" + b + c + d, "zone=" + b + shape + d,
        ]
        for j in range(i - 2, i + 3):
            if known[j]:
                key = str(j - i) + ":" + known[j]
                features.extend([key, key + ":" + c])
        if not v.isascii():
            features.append("unicode")
        if not v.isalpha():
            features.append("compound")
        if v.endswith(("'s", "’s")):
            features.append("possessive")
        left = line[max(0, word.start() - 45):word.start()]
        right = line[word.end():word.end() + 26]
        if not known[i]:
            if c == "title" and (
                b == "title" or d == "title" or _ACTION.match(right)
                or (d in {",", ":", "|", "("} and b in {"_", "lc", "(", ",", "]"})
                or (b == "lc" and d in {"lc", ".", "_"}) or (b == "digit" and d == "lc")
            ):
                features.append("likely")
            if c == "upper" and (
                (b == "|" and d == "|") or (a == "cap" and b == ".")
                or (b == "upper" and d == ",")
            ):
                features.append("likely")
            if c == "lc" and b == "_" and d == ":" and len(v) >= 3:
                features.append("speaker")
        if _CUES.search(left):
            features.extend(["cue", "cue" + shape])
        if _ACTION.match(right):
            features.append("action" + shape)
        if v.istitle() and 1 < len(v) and not known[i]:
            features.append("proper")
            if b in {"lc", "title", "(", "]", ",", "|", ">", '"', "/"} or d in {
                "|", ",", '"', "(", ":", ">", "/", "-", "_",
            }:
                features.append("mention")
        if not known[i] and c in ("lc", "upper") and (
            (b == c and not known[i - 1]) or (d == c and not known[i + 1])
        ):
            features.append("unknown_pair" + c)
        if _CALENDAR.fullmatch(v):
            features.append("calendar")
        if b == "_" and d == ":" and v.istitle():
            features.append("label")
        yield word.start(), word.end(), features


def _structured(text: str) -> Iterable[tuple[Finding, list[str]]]:
    # Suppress common time/date and price false positives in the extra pass.
    # Base pattern findings always survive independently.
    for f in _EXTRA.find(text):
        value = text[f.start:f.end]
        nums = re.findall(r"\d+", value)
        digits = sum(map(len, nums))
        letters = sum(ch.isalpha() for ch in value)
        if digits < 3 and f.kind == "NUMBER" and letters < 10:
            continue
        if f.kind == "NUMBER" and re.fullmatch(r"\d\d?:\d\d(?::\d\d)?", value):
            continue
        flags = [
            f.kind, f.rule, "digits" + str(min(digits, 9)),
            "parts" + str(min(len(nums), 5)), "letters" + str(min(letters, 4)),
        ]
        if nums:
            flags.append("max" + str(min(8, max(map(len, nums)))))
        if digits >= 6:
            flags.append("long")
        if digits >= 4 and letters and value.isupper():
            flags.append("id")
        if digits >= 5 and letters and value[0].isalpha():
            flags.append("prefix")
        if any(1900 <= int(s) < 2010 for s in nums if len(s) == 4):
            flags.append("historical")
        if any(2020 <= int(s) < 2100 for s in nums if len(s) == 4):
            flags.append("modern")
        if letters:
            flags.append(_shape(value.split()[0]))
        for sep in ". /,:-":
            if sep in value:
                flags.append("sep=" + sep)
        left = text[max(0, f.start - 40):f.start].casefold()
        if re.search(r"\b(?:id|no|num|number|dob|birth|born|customer|client|account|"
                     r"case|reference|vendor|supplier|card|insurance|passport|member|"
                     r"settlement|confidential|reserve|salary|payout|claim|tax)\b", left):
            flags.append("context")
        if f.kind == "AMOUNT" and ("context" in flags or "|" in left):
            flags.append("private_amount")
        if f.kind in ("NUMBER", "DATE") and "context" not in flags:
            if "modern" in flags and (f.kind == "DATE" or "/" in value):
                continue
            if re.fullmatch(r"20[2-9]\d[01]\d[0-3]\d", value):
                continue
            if value.isdigit() and len(value) == 4 and value[:2] <= "23":
                continue
        yield f, ["bias", *flags, *(f.rule + ":" + x for x in flags)]


Sample = tuple[list[str], bool]


def _learn(examples: list[Sample]) -> dict[str, float]:
    """Averaged perceptron with double cost for a missed positive.

    Each update at step t contributes to all following states, including t.
    Accumulating its start time avoids copying the weight table after each word.
    """
    rng = Random(0)
    weights: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    steps = 0
    for _ in range(7):
        rng.shuffle(examples)
        for features, positive in examples:
            score = sum(weights[x] for x in features)
            if (score > 0) != positive:
                change = 2 if positive else -1
                for key in features:
                    weights[key] += change
                    totals[key] += steps * change
            steps += 1
    return {k: w - totals[k] / steps for k, w in weights.items()}


def _name_cutoff(features: list[str]) -> float:
    # Asymmetric margins. Prefer recall after a role or a name-like word pair,
    # and precision for dates, form headings and uncued ordinary words.
    if "cue" in features and "known=lcTrue" not in features:
        return -24
    if "label" in features or "calendar" in features:
        return 8
    if "likely" in features:
        return -18
    if "proper" in features or "cue" in features:
        return -3
    return 3


def _positive(weights: dict[str, float], features: list[str], cutoff: float) -> bool:
    return sum(weights.get(k, 0.0) for k in features) > cutoff


class LineGuard:
    """Supplement patterns with decisions independent of other lines.

    Each example pairs text with (literal value, kind) tuples. Supply trusted,
    invented training data only. Frequent unlabelled words become vocabulary.
    No documents are needed after fitting. NAME covers both people and companies.

    This is a recall heuristic. A single line can still be ambiguous. The
    tokenizer can also propagate repeat matches across lines independently.
    """

    name = "line-guard"

    def __init__(self, examples: Sequence[tuple[str, Sequence[tuple[str, str]]]]) -> None:
        if not examples:
            raise ValueError("Provide labelled synthetic examples to fit LineGuard")
        counts: Counter[str] = Counter()
        prepared = []
        for text, labels in examples:
            names: set[int] = set()
            sensitive: set[int] = set()
            for value, kind in labels:
                if not value:
                    raise ValueError("An empty string is not a training label")
                for match in re.finditer(re.escape(value), text):
                    span = range(*match.span())
                    sensitive.update(span)
                    if kind in ("PERSON", "ORG"):
                        names.update(span)
            offset = 0
            for line in text.splitlines(keepends=True):
                for w in _WORD.finditer(line):
                    if w[0].isalpha() and offset + w.start() not in sensitive:
                        counts[w[0].casefold()] += 1
                prepared.append((line, offset, names, sensitive))
                offset += len(line)
        self._vocab = {w for w in counts if counts[w] >= 2 and len(w) <= 24}
        tokens: list[Sample] = []
        values: list[Sample] = []
        for line, offset, names, sensitive in prepared:
            for start, _, features in _words(line, self._vocab):
                tokens.append((features, offset + start in names))
            for f, features in _structured(line):
                values.append((features, offset + f.start in sensitive))
        if not any(label for _, label in tokens):
            raise ValueError("The training data must contain labelled names")
        self._names = _learn(tokens)
        self._values = _learn(values) if any(label for _, label in values) else {}

    def _line(self, line: str, offset: int) -> Iterable[Finding]:
        for f, features in _structured(line):
            threshold = 0.0 if "context" in features or "long" in features else 3.0
            if "private_amount" in features:
                threshold = -10
            if self._values and _positive(self._values, features, threshold):
                yield Finding(offset + f.start, offset + f.end, f.kind, self.name)
        begin = end = -1
        for start, stop, features in _words(line, self._vocab):
            if not _positive(self._names, features, _name_cutoff(features)):
                continue
            gap = line[end:start] if begin >= 0 else ""
            if begin < 0 or not re.fullmatch(r"[ \t.,&-]{1,4}", gap):
                if begin >= 0:
                    yield Finding(offset + begin, offset + end, "NAME", self.name)
                begin = start
            end = stop
        if begin >= 0:
            yield Finding(offset + begin, offset + end, "NAME", self.name)

    def find(self, text: str) -> Iterable[Finding]:
        offset = 0
        for line in text.splitlines(keepends=True):
            yield from self._line(line, offset)
            offset += len(line)

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
