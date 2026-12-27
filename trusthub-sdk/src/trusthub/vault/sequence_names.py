"""Opt-in English PERSON/ORG recognition. No network, entity directory or document cache.

A local TinyLens encoder supplies evidence, never the final spans. A small linear-chain
CRF calibrates it for records with initials, short speaker turns and organization names.
Build the calibration from the supplied synthetic practice data (see the benchmark).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

# tinylens/pii-detection-small at 7628024ea46af27f06306d947b8dedde3774b5a7 (Apache-2.0)
_ASSETS = {
    "config.json": "736bcbf16640ec6b8c951c4f9856b5fd0d8996d6fc25357cd195980acd7b6033",
    "tokenizer.json": "91f1def9b9391fdabe028cd3f3fcc4efd34e5d1f08c3bf2de513ebb5911a1854",
    "model_quantized.onnx": "3e79aae5b09261f3508a938e43792ea47d0826004fe4bd8a8ac4ed31dca38b66",
}
# Keep offsets into the original Unicode string. Separate English possessives.
_WORD = re.compile(r"[^\W\d_]+(?:[’'\-‐](?![sS]\b)[^\W\d_]+)*|\d+|[^\s]")
_TAGS = ("O", "B-PERSON", "I-PERSON", "B-ORG", "I-ORG")
_GROUPS = (
    "inc incorporated llc pllc llp corp corporation co ltd limited plc gmbh ag nv bv pty sarl sa "
    "srl ltda partners sons enterprises industries group labs bros",
    "mr mrs miss ms mx professor judge prof officer sgt dr rev",
    "name first last middle patient claimant beneficiary payer payee sender receiver defendant "
    "respondent plaintiff client employer spouse customer vendor supplier provider debtor employee "
    "insured caller recipient borrower manager signer holder contact applicant attorney "
    "requester staff cardholder witness member mother father daughter child son wife husband",
    "i my its im am is hi dear hello hey from with and by of or at as for to per his her "
    "our their w",
    "yes no all a an the you he she it in on we this was are call email paid total date new "
    "order status id reference account file case number tel fax phone thank thanks note "
    "subject signed re",
    "junior senior jr sr iii ii iv esq phd",
    "van von da de du dos al del la der le ten bin ibn den el y",
    "jan feb mar apr may jun jul aug sep sept oct nov dec january february march april june july "
    "august september october november december monday tuesday wednesday thursday friday "
    "saturday sunday",
)
_ROLE = {w: str(n) for n, group in enumerate(_GROUPS) for w in group.split()}
_Tokens = list[re.Match[str]]


def _read(root: Path, filename: str) -> bytes:
    data = (root / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != _ASSETS[filename]:
        raise VaultResolverError(f"Unexpected local name model file: {filename}")
    return data


class _Encoder:
    """One vote per word. A window edge should not outweigh a better contextual view."""

    def __init__(self, root: Path) -> None:
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        labels = json.loads(_read(root, "config.json"))["id2label"]
        self.people = [int(i) for i, k in labels.items() if k[2:] in ("first_name", "last_name")]
        self.firms = [int(i) for i, k in labels.items() if k[2:] == "company_name"]
        self.other = [int(i) for i in labels if int(i) not in self.people + self.firms]
        self.codec = Tokenizer.from_str(_read(root, "tokenizer.json").decode())
        self.codec.enable_truncation(max_length=512, stride=64)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.cpu = ort.InferenceSession(
            _read(root, "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )

    def margins(self, text: str, words: _Tokens) -> list[tuple[float, float]]:
        np = self.np
        best = [(-30.0, -30.0)] * len(words)
        quality = [-1] * len(words)
        head = self.codec.encode(text)
        first = 0
        for window in [head, *head.overflowing]:
            inputs = {
                "input_ids": np.asarray([window.ids], dtype=np.int64),
                "attention_mask": np.asarray([window.attention_mask], dtype=np.int64),
            }
            logits = self.cpu.run(None, inputs)[0][0]
            rest = logits[:, self.other].max(axis=1)
            people = logits[:, self.people].max(axis=1) - rest
            firms = logits[:, self.firms].max(axis=1) - rest
            offsets = window.offsets
            while first < len(words) and words[first].end() <= offsets[1][0]:
                first += 1
            j = first
            current: dict[int, tuple[float, float, int]] = {}
            for pos, (start, end) in enumerate(offsets):
                if start == end:
                    continue
                while j < len(words) and words[j].end() <= start:
                    j += 1
                k = j
                while k < len(words) and words[k].start() < end:
                    p, c, depth = current.get(k, (-30.0, -30.0, 0))
                    depth = max(depth, min(pos, len(offsets) - 1 - pos))
                    current[k] = max(p, float(people[pos])), max(c, float(firms[pos])), depth
                    k += 1
            for k, (p, c, depth) in current.items():
                if depth > quality[k]:
                    quality[k], best[k] = depth, (p, c)
        return best


def _shape(word: str) -> str:
    if word.isdigit():
        return "D"
    if not word[0].isalpha():
        return word if word in ',;/-.|+*=:<>"#*@&()[]^' else "p"
    if len(word) == 1:
        return "I" if word.isupper() else "i"
    if word.islower():
        return "l"
    if word.isupper():
        return "A" if len(word) > 3 else "a"
    return "T" if word.istitle() else "M"


def _bucket(person: float, firm: float) -> tuple[str, str]:
    # Coarse evidence is less sensitive than a hard cutoff to small INT8 drift.
    margin = max(person, firm)
    level = str(sum(margin > v for v in (-8, -6, -4, -2, 0, 2, 5)))
    side = "P" if person > firm else "C"
    return level, side + level if level != "0" else "_"


def _features(text: str, words: _Tokens, margins: list[tuple[float, float]]) -> list[list[str]]:
    # Only categories, no document words, identifiers or byte offsets become feature keys.
    boundary = ("#", "#", "#", "#")
    obs = [boundary, boundary]
    gaps = ["B"]
    for i, (word, pair) in enumerate(zip(words, margins, strict=True)):
        raw = word.group()
        obs.append((_shape(raw), _ROLE.get(raw.casefold(), "_"), *_bucket(*pair)))
        if i:
            between = text[words[i - 1].end() : word.start()]
            gaps.append("B" if "\n" in between or "\r" in between else "S" if between else "T")
    gaps.append("B")
    obs.extend((boundary, boundary))
    result = []
    for i in range(len(words)):
        before, left, here, right, after = obs[i : i + 5]
        shape, role, level, model = here
        ls, lr, ll, lm = left
        rs, rr, rl, rm = right
        gap, following = gaps[i : i + 2]
        values = (
            *here,
            *left,
            *right,
            gap,
            following,
            ls + shape,
            shape + rs,
            ls + shape + rs,
            shape + role,
            shape + level,
            role + level,
            shape + model,
            shape + gap,
            shape + following,
            shape + lr,
            shape + rr,
            shape + lm,
            shape + rm,
            lr + role,
            role + rr,
            ls + gap + shape,
            shape + following + rs,
            gap + model,
            model + following,
            lr + level,
            level + rr,
            lm + model,
            model + rm,
            ll + level,
            level + rl,
            before[1] + ls,
            rs + after[1],
            before[1] + shape,
            shape + after[1],
        )
        result.append([f"{j}={v}" for j, v in enumerate(values)])
    return result


def _decode(
    words: _Tokens, rows: list[list[str]], weights: dict[str, list[float]], edges: list[list[float]]
) -> list[int]:
    """Most likely legal BIO path, with a recall preference for this redaction use case."""
    state = [0.0, -math.inf, -math.inf, -math.inf, -math.inf]
    back = []
    for i, (word, features) in enumerate(zip(words, rows, strict=True)):
        emission = [0.0] * len(_TAGS)
        for name in features:
            if name in weights:
                for j, val in enumerate(weights[name]):
                    emission[j] += val
        raw = word.group()
        letter = raw[0].isalpha()
        if not letter:
            emission[1] = emission[3] = -math.inf
            if raw not in {".", ",", "&", "^", "-", "<", '"'}:
                emission[2] = emission[4] = -math.inf
        split = i == 0 or any(
            ch in word.string[words[i - 1].end() : word.start()] for ch in "\n\r\t|"
        )
        # The two bonuses were selected on A-C only. Prefer recall at span starts
        # but require local evidence to keep extending a name.
        pointers, scores = [], []
        for j, (value, costs) in enumerate(zip(emission, edges, strict=True)):
            if j in (2, 4):
                k = j if state[j] + costs[j] > state[j - 1] + costs[j - 1] else j - 1
                score = -math.inf if split else state[k] + costs[k] + 1.15
            else:
                options = [x + y for x, y in zip(state, costs, strict=True)]
                k = options.index(max(options))
                score = (options[k] if i else 0.0) + (3.05 if j else 0.0)
            pointers.append(k)
            scores.append(value + score)
        state = scores
        back.append(pointers)
    at = state.index(max(state))
    path = []
    for row in reversed(back):
        path.append(at)
        at = row[at]
    return path[::-1]


def _spans(words: _Tokens, path: list[int]) -> Iterable[Finding]:
    start = 0
    while start < len(words):
        tag = path[start]
        if tag == 0:
            start += 1
            continue
        end = start + 1
        while end < len(words) and path[end] == tag + 1:
            end += 1
        last = end - 1
        while last > start and not words[last].group()[0].isalpha():
            last -= 1
        if last > start or len(words[start].group()) > 1:
            yield Finding(words[start].start(), words[last].end(), _TAGS[tag][2:], "sequence-names")
        start = end


class SequenceNameResolver:
    """Optional English text resolver. Call after the strict patterns, without a name list."""

    name = "sequence-names"

    def __init__(self, root: Path, calibration: Path) -> None:
        self._encoder = _Encoder(root)
        params = json.loads(calibration.read_bytes())
        self._weights: dict[str, list[float]] = params["weights"]
        self._edges: list[list[float]] = params["edges"]
        if (
            params["version"] != 1
            or len(self._edges) != len(_TAGS)
            or not self._weights
            or any(
                len(row) != len(_TAGS) or not all(math.isfinite(n) for n in row)
                for row in [*self._weights.values(), *self._edges]
            )
        ):
            raise VaultResolverError("Invalid sequence name calibration")

    def find(self, text: str) -> Iterable[Finding]:
        words = list(_WORD.finditer(text))
        if not words:
            return []
        try:
            rows = _features(text, words, self._encoder.margins(text, words))
            return list(_spans(words, _decode(words, rows, self._weights, self._edges)))
        except Exception as exc:
            problem = type(exc).__name__
            raise VaultResolverError(f"Local name detection failed ({problem})") from None

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
