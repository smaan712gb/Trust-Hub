"""On-device detection of previously unknown people and organizations in free text.

Only the selected CPU model and its tokenizer are required. Loading is explicit.
No names, user documents, prompts or network access are needed at setup time.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

# gravitee-io/bert-small-pii-detection. Download separately, see the benchmark notes.
MODEL_REVISION = "f8c27a85c51c0168f07b9dcf00265bf0a4097939"
ARTIFACTS = {
    "config.json": "6757df1ae2ec9ca16cef63009af337a66573d06c721d03c7820590f69eefa6c8",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "model.quant.onnx": "b227845ff4989c9f7383874b841895dfbdb9a4d7a20ceb39c3f187271894bf2a",
}
# B/I indices from the pinned config.json, with 51 BIO tags including O.
_ORG = (27, 28)
_PERSON = (31, 32)
_WINDOW = 384
_STRIDE = 96


def _verify(folder: Path) -> None:
    for name, expected in ARTIFACTS.items():
        path = folder / name
        digest = hashlib.sha256()
        with path.open("rb") as file:
            while block := file.read(1 << 20):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected {name}. Check the pinned model revision.")


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    person: float
    org: float


class _Encoder:
    def __init__(self, folder: Path, threads: int) -> None:
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("Choose a positive CPU thread count")
        _verify(folder)
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=_WINDOW, stride=_STRIDE)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(folder / "model.quant.onnx"),
            sess_options=opt,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {item.name for item in self.session.get_inputs()}
        if self.inputs != {"input_ids", "attention_mask"}:
            raise ValueError("Unexpected model input schema")

    def pieces(self, text: str) -> list[_Piece]:
        np = self.np
        encoding = self.tokenizer.encode(text)
        best: dict[tuple[int, int], tuple[int, _Piece]] = {}
        for window in (encoding, *encoding.overflowing):
            offsets = window.offsets
            feed = {
                "input_ids": np.asarray([window.ids], dtype=np.int64),
                "attention_mask": np.asarray([window.attention_mask], dtype=np.int64),
            }
            logits = self.session.run(None, feed)[0]
            if logits.shape != (1, len(offsets), 51) or not np.isfinite(logits).all():
                raise ValueError("Invalid local token scores")
            scores = logits[0].astype(np.float64)
            probs = np.exp(scores - scores.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            people = probs[:, _PERSON].sum(axis=1).tolist()
            companies = probs[:, _ORG].sum(axis=1).tolist()
            for i, (a, b) in enumerate(offsets):
                if a == b:
                    continue
                if not 0 <= a < b <= len(text):
                    raise ValueError("Invalid text offset")
                depth = min(i, len(offsets) - 1 - i)
                # At seams prefer the view with more context on both sides.
                if (a, b) not in best or depth > best[a, b][0]:
                    best[a, b] = (depth, _Piece(a, b, people[i], companies[i]))
        return [best[pos][1] for pos in sorted(best)]


# Token offsets, word boundaries and line structure are independent sources of
# evidence. Never reconstruct the text from lowercased or de-accented wordpieces.
_LETTERS = r"(?:[^\W\d_][\u0300-\u036f]*)+"
_WORD = re.compile(rf"{_LETTERS}(?:[-’'‐‑]{_LETTERS})*")
_LINK = re.compile(r"\b(?:https?://|www\.)\S+|(?<![\w.+-])[\w.+-]+@[\w.-]+", re.I)
_ROLE = re.compile(
    r"\b(?:name|surname|named|given|family|nm|contact|employee|caller|patient|pt|doctor|dr|mr|"
    r"mrs|ms|customer|recipient|owner|member|subscriber|vendor|company|org|employer|worker|"
    r"parent|son|daughter|husband|wife|mother|father|sister|brother|manager|nurse|client|"
    r"claimant|agent|called|signed|attn|work|firm|business|dba|speaker|officer)"
    r"""[ \t.:,=\[\]"'/>|–—-]{1,8}$""",
    re.I,
)
_SPEAKER = re.compile(r"(?:^|\n|\[)[ \t]*\d{1,2}:\d\d(?::\d\d)?\]?[ \t]+$")
_PARTY = re.compile(r"\b(?:v(?:s)?\.?|versus)[ \t]+$", re.I)
_SELF = re.compile(r"\b(?:it'?s|my name is|name'?s|i am|i['’]?m|this is|speaking to) +$", re.I)


def _vocabulary(words: str) -> frozenset[str]:
    return frozenset(words.split())


# Function words, titles, common form keys and calendar words are poor anchors.
_STOP = _vocabulary("""
    a an the of if and or for from to around about who by on as with without at per in
    are is was were be has had have can not just all please i he she it we you they
    his her its my their your me our us this these that there which hi hello thanks thank
    yes no ok re fw fwd sent reply info number id code phone fax tel today tomorrow
    address mail email date ref contact account card birth dob ssn tax pin pay usd zip
    name first last surname given family customer client patient member vendor supplier
    employee user officer agent company caller mr mrs ms miss dr prof rev dear sir madam
    subject section case message line report type requester group team amount total item
    form notes description details terms service order receipt support quantity
    vs versus manager administrator staff new next previous old department original office payment
    father mother dad mom wife husband son daughter stepdad brother sister friend parent
    mon monday tue tues tuesday wed wednesday thu thursday fri friday sat saturday sun sunday
""")
_JOINERS = _vocabulary(
    "de di du da do dos das el al le la del den der van von bin bint y en und et e and of the"
)
_SUFFIX = _vocabulary("""
    jr sr ii iii iv llp llc lp plc ltd pty corp sarl gmbh inc co limited company
    group service services associates team partners
""")


@dataclass(frozen=True)
class _Word:
    start: int
    end: int
    raw: str
    folded: str
    person: float
    org: float
    pieces: int
    role: bool
    excluded: bool

    @property
    def blocked(self) -> bool:
        return self.excluded or self.folded in _STOP

    @property
    def score(self) -> float:
        return max(self.person, self.org)

    @property
    def capital(self) -> bool:
        return self.raw[0].isupper() and not self.blocked


def _words(text: str, pieces: list[_Piece]) -> Iterable[_Word]:
    links = iter(_LINK.finditer(text))
    link = next(links, None)
    i = 0
    for match in _WORD.finditer(text):
        a, b = match.span()
        if b - a > 3 and match.group().lower().endswith(("'s", "’s")):
            b -= 2
        while link and link.end() <= a:
            link = next(links, None)
        while i < len(pieces) and pieces[i].end <= a:
            i += 1
        j = i
        person = org = 0.0
        while j < len(pieces) and pieces[j].start < b:
            person = max(person, pieces[j].person)
            org = max(org, pieces[j].org)
            j += 1
        raw = text[a:b]
        key = raw.casefold()
        excluded = bool(
            (link and link.start() < b)
            or (a and text[a - 1].isdigit())
            or text[b : b + 1].isdigit()
        )
        role = bool(_ROLE.search(text[max(0, a - 34) : a]))
        yield _Word(a, b, raw, key, person, org, j - i, role, excluded)


def _confident(text: str, word: _Word) -> bool:
    """A standalone word needs stronger evidence than a part of a name."""
    if word.blocked or word.folded in _JOINERS or len(word.raw) == 1:
        return False
    a, b = word.start, word.end
    before = text[max(0, a - 24) : a]
    if word.capital and (
        (_SPEAKER.search(before) and word.score > 0.002)
        or (word.role and word.score > 0.024)
        or (text[b : b + 1] == ":" and word.score > 0.055)
    ):
        return True
    if word.raw.isupper() and len(word.raw) <= 4:
        cell = before.endswith(("|", ";", "^")) and text[b : b + 1] in ("|", ";", "^")
        return word.score >= (0.1 if cell and len(word.raw) >= 3 else 0.45)
    if word.capital:
        # A short name embedded in prose differs from a heading at line start.
        within = bool(before) and not before.rstrip(" \t").endswith(("\n", ".", "!", "?"))
        return (
            word.score >= 0.24
            or (word.pieces >= 2 and word.score >= 0.105)
            or (word.score >= 0.135 and within and text[b : b + 1] != ":")
            or (word.pieces >= 2 and word.score >= 0.05 and b == len(text))
        )
    if _PARTY.search(before) and word.pieces > 1:
        return word.score > 0.03
    if word.role or _SELF.search(before):
        return word.score >= 0.10 or (
            word.role and word.score > 0.035 and text[b : b + 6].casefold().startswith(" and ")
        )
    return word.score >= 0.52 or (word.pieces >= 2 and word.score >= 0.36)


def _connected(text: str, left: _Word, right: _Word) -> bool:
    if right.start - left.end > 3:
        return False
    gap = text[left.end : right.start]
    return gap in (" ", "-", "^", "&", " & ", "‑", "\u00a0") or (
        gap in (". ", ".") and (len(left.raw) == 1 or left.folded in _SUFFIX)
    )


def _phrase_end(text: str, words: list[_Word], start: int) -> int:
    """Bound the extension, keeping connectors only between supported words."""
    first = words[start]
    end = start + 1
    party = bool(_PARTY.search(text[max(0, first.start - 16) : first.start]))
    for j in range(end, min(len(words), start + 7)):
        word = words[j]
        if word.excluded or not _connected(text, words[j - 1], word):
            break
        initial = len(word.raw) == 1 and text[word.end : word.end + 1] == "."
        if word.folded == "v" and not initial and not word.raw.isupper():
            break
        if word.folded == "and" and first.person > first.org and first.person >= 0.55:
            break
        if initial and (word.raw.isupper() or word.score > 0.4):
            end = j + 1
        elif word.folded in _JOINERS:
            continue
        elif (
            word.capital
            or word.folded in _SUFFIX
            or (
                not word.blocked
                and (
                    word.score >= 0.27
                    or (word.score >= 0.10 and not first.capital)
                    or (party and j - start < 3 and word.score > 0.012)
                    or (first.role and words[j - 1].folded in _JOINERS and word.score > 0.03)
                    or (first.role and first.org > 0.14 and j - start < 4 and word.score > 0.015)
                )
            )
        ):
            end = j + 1
        else:
            break
    return end


def _accept(text: str, phrase: list[_Word]) -> bool:
    if not any(word.score > 0 for word in phrase):
        return False
    if any(_confident(text, word) for word in phrase):
        return True
    if len(phrase) == 1:
        return False
    peak = max(word.score for word in phrase)
    if len(phrase[0].raw) == 1 and text[phrase[0].end : phrase[1].start] == ". ":
        return peak > 0.10 or phrase[0].role
    if all(word.raw.isupper() for word in phrase):
        return peak >= 0.15 or phrase[0].role
    if peak > 0.055 or phrase[0].role:
        return True
    # Even confident models miss names surrounded by tabular data. Require
    # a row / column boundary on one side and a delimiter or number on the other.
    a, b = phrase[0].start, phrase[-1].end
    left = text[max(0, a - 9) : a].rstrip(" \t")
    right = text[b : b + 6].lstrip(" \t")
    fixed_width = (
        left[-1:].isdigit()
        and (not right or right.startswith(("\n", "\r")) or right[0].isdigit())
        and all(word.capital for word in phrase)
        and any(word.pieces > 1 for word in phrase)
    )
    if fixed_width and peak > 0.005:
        return True
    at_edge = not left or left.endswith(("\n", ";", ",", "|", "*"))
    return bool(at_edge and re.match(r"[,;|.*$\d]", right) and peak > 0.004)


def _decode(text: str, pieces: list[_Piece]) -> list[Finding]:
    words = list(_words(text, pieces))
    spans: list[Finding] = []
    i = 0
    while i < len(words):
        first = words[i]
        initial = len(first.raw) == 1 and text[first.end : first.end + 2] == ". "
        if first.excluded or not (
            first.capital
            or _confident(text, first)
            or (initial and (first.raw.isupper() or first.score > 0.075))
        ):
            i += 1
            continue
        end = _phrase_end(text, words, i)
        phrase = words[i:end]
        if not _accept(text, phrase):
            i += 1
            continue
        org = max(word.org for word in phrase)
        person = max(word.person for word in phrase)
        kind = "ORG" if org > person else "PERSON"
        spans.append(Finding(first.start, phrase[-1].end, kind, "local-layout"))
        i = end
    return spans


class LayoutNameResolver:
    """Opt-in, offline name detector. Construct once and reuse across documents."""

    name = "layout-names"

    def __init__(self, model_dir: str | Path, *, threads: int = 1) -> None:
        self._encoder = _Encoder(Path(model_dir), threads)

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> Iterable[Finding]:
        if not text.strip():
            return ()
        try:
            return _decode(text, self._encoder.pieces(text))
        except Exception:
            # Backend messages can contain input fragments. Fail the whole call.
            raise VaultResolverError("Local name detection failed") from None
