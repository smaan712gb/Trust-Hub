"""Optional offline name detection for English records. No user-specific name list."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from threading import Lock, local
from typing import Any

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

_WORD = re.compile(r"[^\W\d_]+(?:['’.-][^\W\d_]+)*|\d+|[^\s]")
_FORM = re.compile(r"(.)\1+")
_PARTICLES = {"de", "van", "von", "del", "la", "dos", "da", "der", "al", "bin", "di", "of", "&"}
_SUFFIXES = {"co", "corp", "inc", "ltd", "llc", "llp", "plc", "gmbh", "sarl", "limited", "company"}
_ROLES = frozenset(
    [
        "doctor",
        "dr",
        "mr",
        "ms",
        "mrs",
        "miss",
        "sir",
        "judge",
        "prof",
        "professor",
        "patient",
        "student",
        "daughter",
        "son",
        "husband",
        "wife",
        "mom",
        "mother",
        "father",
        "dad",
        "sister",
        "brother",
        "caller",
        "employee",
        "customer",
        "client",
        "member",
        "agent",
        "attorney",
        "holder",
        "claimant",
        "owner",
        "applicant",
        "contact",
        "person",
        "staff",
        "manager",
        "child",
        "beneficiary",
        "resident",
        "vendor",
        "company",
        "employer",
        "supplier",
        "business",
        "bank",
        "firm",
        "plaintiff",
        "defendant",
        "payee",
        "payer",
        "name",
    ]
)
_CUES = frozenset(
    [
        "for",
        "to",
        "by",
        "from",
        "called",
        "spoke",
        "signed",
        "met",
        "named",
        "asked",
        "told",
        "tell",
        "says",
        "said",
        "dear",
        "hello",
        "hi",
        "regards",
        "thanks",
        "attn",
        "attention",
        "contact",
        "behalf",
        "regarding",
        "re",
        "with",
        "is",
        "was",
        "vs",
        "versus",
        "v",
        "please",
    ]
)


def vocabulary() -> dict[str, int]:
    """Use a fixed frequency table so lookups do not cache user input."""
    from wordfreq import top_n_list

    return {word: i.bit_length() for i, word in enumerate(top_n_list("en", 200_000), 1)}


def english_pipeline() -> Any:
    import en_core_web_md

    return en_core_web_md.load(exclude=["parser", "senter", "attribute_ruler", "lemmatizer"])


def _features(
    text: str, words: Sequence[re.Match[str]], ranks: Mapping[str, int], nlp: Any
) -> Iterable[dict[str, Any]]:
    tokens = [w.group() for w in words]
    lower = [token.casefold() for token in tokens]
    counts = Counter(lower)
    rows: list[dict[str, Any]] = []
    doc = nlp(text)
    at = 0
    for j, (token, key) in enumerate(zip(tokens, lower, strict=True)):
        shape = _FORM.sub(
            r"\1",
            "".join(
                "X" if c.isupper() else "x" if c.isalpha() else "0" if c.isdecimal() else c
                for c in token
            ),
        )
        rank = ranks.get(key, 20)
        gap = text[words[j - 1].end() : words[j].start()] if j else ""
        left, right = words[j].span()
        while at + 1 < len(doc) and doc[at + 1].idx <= left:
            at += 1
        parsed = doc[at]
        previous = lower[j - 1] if j else ""
        if previous in {".", ":", ","} and j > 1:
            previous = lower[j - 2]
        joined = (left and text[left - 1].isdigit()) or (
            right < len(text) and text[right].isdigit()
        )
        row = {
            "entity": parsed.ent_type_ or "_",
            "pos": parsed.tag_,
            "proper": parsed.tag_.startswith("NNP"),
            "boundary": parsed.ent_iob_,
            "possible_name": parsed.ent_type_ in {"PERSON", "ORG"},
            "form": shape,
            "length": str(min(len(token), 10)),
            "rank": str(rank),
            "frequency": str(rank // 3),
            "case_rank": shape + str(rank // 3),
            "common": key if rank <= 14 or not token.isalpha() and len(token) == 1 else "_",
            "particle": key in _PARTICLES,
            "suffix": key.strip(".") in _SUFFIXES,
            "repeat": counts[key] > 1,
            "alpha": token.isalpha(),
            "title": token.istitle(),
            "upper": token.isupper(),
            "capital": token[0].isupper(),
            "lower": token.islower(),
            "short": len(token) < 3,
            "new_line": "\n" in gap,
            "space": bool(gap),
            "rare": rank > 16,
            "unlisted": rank == 20,
            "joint": "-" in key or "'" in key,
            "role": key in _ROLES,
            "after_role": previous in _ROLES,
            "after_cue": previous in _CUES,
            "after_field": previous in _ROLES and token[0].isupper(),
            "cue_rare": previous in _CUES and rank > 14,
            "connected_digit": bool(joined),
            "initial": token.isupper() and len(token) == 1,
            "tabular": len(gap) >= 2 or "\t" in gap or previous == "|",
            "genitive": key.endswith(("'s", "’s")),
            "prefix": key[:2],
            "ending": key[-2:],
            "numeric": token.isdecimal(),
            "common_cap": token.istitle() and rank < 13,
        }
        # Look up words in canonical case so that upper-case records and
        # informal lower-case text can share the same lexical evidence.
        if token.isalpha():
            lexeme = nlp.vocab[token.title()]
            if not lexeme.has_vector:
                lexeme = nlp.vocab[key]
            # Give every nonzero vector the same length, independent of
            # word frequency. Keep the original shape features alongside it.
            norm = lexeme.vector_norm
            if norm:
                scaled = (lexeme.vector * (4.0 / norm)).tolist()
                row.update({f"vec{dim}": value for dim, value in enumerate(scaled)})
        rows.append(row)

    for j, row in enumerate(rows):
        features = dict(row, bias=True, begin=j == 0, end=j == len(words) - 1)
        for offset in (-2, -1, 1, 2):
            k = j + offset
            if 0 <= k < len(rows):
                other = rows[k]
                for name in (
                    "form",
                    "frequency",
                    "common",
                    "suffix",
                    "capital",
                    "rare",
                    "particle",
                    "role",
                    "connected_digit",
                    "tabular",
                    "numeric",
                    "pos",
                    "entity",
                ):
                    features[f"{offset}:{name}"] = other[name]
                if abs(offset) == 1:
                    features[f"{offset}:forms"] = row["form"] + "/" + other["form"]
                    features[f"{offset}:both_rare"] = row["rare"] and other["rare"]
        yield features


class CpuNameResolver:
    """Tag name spans on CPU using a locally trained CRF and English word ranks."""

    name = "cpu-names"

    def __init__(self, model: bytes, threshold: float = 0.02) -> None:
        """Use trusted, locally trained CRFsuite weights only."""
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between zero and one")
        self.threshold = threshold
        self._model = model
        self._ranks = vocabulary()
        self._nlp = english_pipeline()
        self._lock = Lock()
        self._state = local()

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> Iterable[Finding]:
        try:
            yield from self._scan(text)
        except Exception as exc:
            raise VaultResolverError(f"CPU name detection failed ({type(exc).__name__})") from None

    def _scan(self, text: str) -> Iterable[Finding]:
        import pycrfsuite

        words = list(_WORD.finditer(text))
        if not words:
            return
        if not hasattr(self._state, "tagger"):
            tagger = pycrfsuite.Tagger()
            tagger.open_inmemory(self._model)
            self._state.tagger = tagger
        tagger = self._state.tagger
        # spaCy's string store is shared across calls. Release newly added strings
        # before returning any findings and never interleave two memory zones.
        with self._lock, self._nlp.memory_zone():
            tagger.set(list(_features(text, words, self._ranks, self._nlp)))
        # Use token marginals instead of the single most likely sequence:
        # a name can be likely even when its exact span and type are uncertain.
        labels = []
        for i in range(len(words)):
            if 1 - tagger.marginal("O", i) < self.threshold:
                labels.append("O")
                continue
            scores = {
                k: tagger.marginal("B-" + k, i) + tagger.marginal("I-" + k, i)
                for k in ("PERSON", "ORG")
            }
            kind = max(scores, key=scores.__getitem__)
            inside = tagger.marginal("I-" + kind, i) > tagger.marginal("B-" + kind, i)
            labels.append(("I-" if inside else "B-") + kind)
        start = None
        kind = ""
        for i, label in enumerate([*labels, "O"]):
            new_line = 0 < i < len(words) and "\n" in text[words[i - 1].end() : words[i].start()]
            if start is not None and (label != "I-" + kind or new_line):
                end = words[i - 1].end()
                if any(c.isalpha() for c in text[start:end]):
                    yield Finding(start, end, kind, self.name)
                start = None
            if label != "O" and start is None:
                start = words[i].start()
                kind = label[2:]
