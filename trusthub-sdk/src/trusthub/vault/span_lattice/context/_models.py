"""Small CPU inference adapters. Only the exact local artifacts listed in the guide."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from numpy.typing import NDArray
from tokenizers import Tokenizer  # type: ignore[import-untyped]

Vector = NDArray[np.float32]
_WORDS = re.compile(r"\w+(?:[-_]\w+)*|\S")
_ATOMS = re.compile(r"[^\W\d_]+|\d+|[^\s]")
_NAMES = ("person", "company")
_RECORD = (
    "name",
    "organization",
    "address",
    "money",
    "date of birth",
    "case number",
    "customer id",
    "bank account number",
)


class Match(NamedTuple):
    start: int
    end: int
    label: str
    score: float


Views = tuple[list[Match], list[Match]]


def _checked(path: Path, size: int, digest: str) -> bytes:
    # Hash the very bytes passed to the parser, including for the tokenizers.
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Missing or truncated model asset: {path.name}")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unrecognized model asset: {path.name}")
    return data


def _session(data: bytes) -> ort.InferenceSession:
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    opt.log_severity_level = 3
    return ort.InferenceSession(data, opt, providers=["CPUExecutionProvider"])


def _tokens(data: bytes) -> Tokenizer:
    tok = Tokenizer.from_str(data.decode("utf-8"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def _check(x: Vector, shape: tuple[int, ...]) -> None:
    if x.shape != shape or not np.isfinite(x).all():
        raise ValueError("Invalid inference result")


def _norm(v: Vector, floor: float = 1e-7) -> Vector:
    return np.asarray(v / max(floor, float(np.linalg.norm(v))), dtype=np.float32)


class Encoder:
    """Use the last layer of the sentence encoder for short bounded contexts."""

    def __init__(self, root: Path) -> None:
        self.tok = _tokens(
            _checked(
                root / "tokenizer.json",
                466247,
                "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
            )
        )
        self.session = _session(
            _checked(
                root / "model_quint8_avx2.onnx",
                23046789,
                "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
            )
        )

    def context(self, left: str, value: str, right: str) -> list[Vector]:
        """Sample the center and its neighbors, then repeat with a neutral term."""
        variants = (value, "Everton")
        items = self.tok.encode_batch([left + s + right for s in variants])
        size = max(len(t.ids) for t in items)
        if size > 192:
            raise ValueError("Sentence window too long")
        feed = {}
        for key, attr in (
            ("input_ids", "ids"),
            ("attention_mask", "attention_mask"),
            ("token_type_ids", "type_ids"),
        ):
            parts = [getattr(t, attr) for t in items]
            feed[key] = np.array([p + [0] * (size - len(p)) for p in parts], dtype=np.int64)
        result: Vector = self.session.run(None, feed)[0]
        _check(result, (2, size, 384))
        features: list[Vector] = []
        for i, t in enumerate(items):
            idx = [
                j
                for j, (a, b) in enumerate(t.offsets)
                if len(left) < b and a < len(left) + len(variants[i])
            ]
            if not idx or idx[0] < 1 or idx[-1] + 1 >= size:
                raise ValueError("Invalid term offsets")
            features.extend(
                (
                    _norm(result[i, idx].mean(axis=0)) * 7,
                    _norm(result[i, idx[0] - 1]) * 2,
                    _norm(result[i, idx[-1] + 1]) * 2,
                )
            )
        return features

    def payment(self, left: str, right: str) -> NDArray[np.float64]:
        """Pool neighboring terms after substituting a fixed amount."""
        text = left + " USD 100 " + right
        enc = self.tok.encode(text)
        n = len(enc.ids)
        if n > 192:
            raise ValueError("Amount window too long")
        feed = {
            name: np.array([ids], dtype=np.int64)
            for name, ids in (
                ("input_ids", enc.ids),
                ("attention_mask", enc.attention_mask),
                ("token_type_ids", enc.type_ids),
            )
        }
        result: Vector = self.session.run(None, feed)[0]
        _check(result, (1, n, 384))
        groups: list[list[Vector]] = [[], [], []]
        for match in _ATOMS.finditer(text):
            a, b = match.span()
            idx = [j for j, (i, k) in enumerate(enc.offsets) if a < k and i < b]
            if not idx:
                continue
            v = _norm(result[0, idx].mean(axis=0), 0.00001)
            groups[0 if b <= len(left) else 2 if a >= len(left) + 9 else 1].append(v)
        before, amount, after = groups

        def pool(items: list[Vector]) -> Vector:
            if not items:
                return np.zeros(384, dtype=np.float32)
            return _norm(np.mean(items, axis=0), 1e-6)

        return np.concatenate(
            (
                pool(before + after) * 4,
                pool(amount) * 2,
                pool(before[-5:]) * 2,
                pool(after[:5]) * 1.5,
            )
        ).astype(np.float64)


class Tagger:
    """Evaluate two different label sets, retaining exact character offsets."""

    def __init__(self, root: Path) -> None:
        self.tok = _tokens(
            _checked(
                root / "tokenizer.json",
                8649232,
                "ee028763434d18611c1c36356ea1d050e90a9fa94ede57fac48b39f85f818ad1",
            )
        )
        self.net = _session(
            _checked(
                root / "onnx/model_quint8.onnx",
                196757174,
                "0514c8fd86d0513ce5351a3267f132b57d5bcd8f99a90d43cde1228092881d19",
            )
        )

    def views(self, text: str) -> Views:
        if len(text) > 32768:
            raise ValueError("Record too long")
        words = list(_WORDS.finditer(text))
        if len(words) > 2400:
            raise ValueError("Too many terms")
        return self._scan(words, _NAMES), self._scan(words, _RECORD)

    def _window(self, words: list[re.Match[str]], labels: tuple[str, ...]) -> Vector:
        prefix = [s for label in labels for s in ("<<ENT>>", label)] + ["<<SEP>>"]
        n = len(words)
        enc = self.tok.encode(prefix + [w[0] for w in words], is_pretokenized=True)
        if len(enc.ids) > 456:
            raise OverflowError("Too many word pieces")
        if enc.ids.count(128001) != len(labels) or enc.ids.count(128002) != 1:
            raise ValueError("Unexpected control token")
        mask = [0] * len(enc.ids)
        ids = enc.word_ids
        for j, i in enumerate(ids):
            if i is None or i < len(prefix) or (j and ids[j - 1] == i):
                continue
            mask[j] = i - len(prefix) + 1
        if [i for i in mask if i] != list(range(1, n + 1)):
            raise ValueError("Incomplete word alignment")
        start = np.repeat(np.arange(n, dtype=np.int64), 12)
        end = start + np.tile(np.arange(12, dtype=np.int64), n)
        span = np.stack([start, end], axis=-1)
        keep = end < n
        span[~keep] = 0
        feed = {
            "input_ids": np.asarray([enc.ids], dtype=np.int64),
            "attention_mask": np.asarray([enc.attention_mask], dtype=np.int64),
            "words_mask": np.asarray([mask], dtype=np.int64),
            "text_lengths": np.asarray([[n]], dtype=np.int64),
            "span_idx": span[None, :, :],
            "span_mask": keep[None, :],
        }
        logits: Vector = self.net.run(["logits"], feed)[0]
        _check(logits, (1, n, 12, len(labels)))
        return np.asarray(1.0 / (1.0 + np.exp(-np.clip(logits[0], -70.0, 70.0))), dtype=np.float32)

    def _scan(self, words: list[re.Match[str]], labels: tuple[str, ...]) -> list[Match]:
        hits: list[Match] = []
        pos = 0
        while pos < len(words):
            end = min(pos + 192, len(words))
            while True:
                try:
                    p = self._window(words[pos:end], labels)
                    break
                except OverflowError:
                    # Subsequent windows overlap by 32 words. Halving 65 would
                    # otherwise make a full pass without advancing a single word.
                    if end - pos <= 48:
                        raise
                    end = pos + max(48, (end - pos) // 2)
            # Each start belongs to one window, with space for a 12-word match.
            lo = pos + (12 if pos else 0)
            hi = end - (20 if end < len(words) else 0)
            indices = np.argwhere(p >= 0.025)
            if len(indices) + len(hits) > 8192:
                raise ValueError("Too many proposed spans")
            for i, j, k in indices:
                a = pos + int(i)
                b = a + int(j)
                if lo <= a < hi and b < end:
                    hits.append(
                        Match(words[a].start(), words[b].end(), labels[int(k)], float(p[i, j, k]))
                    )
            if end >= len(words):
                break
            pos = end - 32
        return hits
