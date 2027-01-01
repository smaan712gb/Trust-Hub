"""Find person and organization spans with a local CPU model and two linear classifiers."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

# Horizon-Labs/pii-redactor-small, revision 953c5777caaac9741586d3bd64f87a4905ea3a9a.
_MODEL = "0866ce86f352b1a1149049e87511aa68b1cb87958a3a4fa5ef5f63536d94ffa0"
_TOKENIZER = "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f"
# Its config.json gives O, begin/inside for PERSON, ORGANIZATION and LOCATION.
_LABELS = (0, 41, 42, 35, 36, 27, 28)
_WORD = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
Span = tuple[int, int]


def _read(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong local model file: {path.name}")
    return data


def _words(text: str) -> list[Span]:
    return [m.span() for m in _WORD.finditer(text)]


def _shape(s: str) -> list[float]:
    return [
        s.istitle(),
        s.islower(),
        s.isupper(),
        s.isalpha(),
        any(c.isdigit() for c in s),
        s.isascii(),
        s[0].isupper(),
        any(c.isupper() for c in s[1:]),
        len(s) == 1,
        len(s) == 2,
        min(len(s), 16) / 8,
    ]


def _separator(s: str) -> list[float]:
    return [
        s == " ",
        s.isspace(),
        not s,
        "\n" in s,
        "." in s or "," in s,
        ":" in s,
        "&" in s,
        "@" in s,
        "=" in s,
        "/" in s,
        any(c in s for c in "!?;"),
        min(4, len(s)),
    ]


def _groups(member: Sequence[bool], join: Sequence[bool]) -> Iterator[Span]:
    """Keep a whole linked component whenever it contains a recognized word."""
    if len(join) != max(0, len(member) - 1):
        raise ValueError("Inconsistent word and boundary counts")
    start = 0
    for i in range(len(member)):
        if i == len(join) or not join[i]:
            if any(member[start : i + 1]):
                yield start, i + 1
            start = i + 1


class _Encoder:
    def __init__(self, directory: Path) -> None:
        tokenizer = _read(directory / "tokenizer.json", _TOKENIZER)
        model = _read(directory / "onnx/model_quantized.onnx", _MODEL)

        import onnxruntime as ort  # type: ignore[import-untyped]
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            model, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = Tokenizer.from_buffer(tokenizer)
        self._tokenizer.enable_truncation(max_length=512, stride=64)

    def _scores(self, text: str, words: list[Span]) -> NDArray[np.float64]:
        """Pool subword predictions onto source offsets, including overlapping windows."""
        import numpy as np

        encoded = self._tokenizer.encode(text)
        offsets = []
        logits = []
        for chunk in (encoded, *encoded.overflowing):
            inputs = {
                "input_ids": np.asarray([chunk.ids], dtype=np.int64),
                "attention_mask": np.asarray([chunk.attention_mask], dtype=np.int64),
            }
            (output,) = self._session.run(None, inputs)
            for (a, b), row in zip(chunk.offsets, output[0], strict=True):
                if a < b:
                    offsets.append((a, b))
                    logits.append(row)

        scores = np.stack(logits).astype(np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("Non-finite token scores")
        mass = np.exp(scores - scores.max(axis=1, keepdims=True))
        mass /= mass.sum(axis=1, keepdims=True)
        selected = mass[:, _LABELS]
        rest = np.maximum(0, 1 - selected.sum(axis=1))
        names = selected[:, 1:5].reshape(-1, 2, 2).sum(axis=2)
        odds = np.log((names + 1e-6) / (1 - names + 1e-6)) / 6
        signal = np.column_stack((selected, rest, names, odds))

        starts, ends = np.asarray(words).T
        word_ids, token_ids = [], []
        for t, (a, b) in enumerate(offsets):
            for w in range(ends.searchsorted(a, side="right"), starts.searchsorted(b)):
                word_ids.append(w)
                token_ids.append(t)
        mean = np.zeros((len(words), signal.shape[1]))
        peak = np.zeros((len(words), 6))
        np.add.at(mean, word_ids, signal[token_ids])
        np.maximum.at(peak, word_ids, signal[token_ids, 1:7])
        mean /= np.maximum(1, np.bincount(word_ids, minlength=len(words)))[:, None]
        return np.column_stack((mean, peak))

    def features(
        self, text: str, words: list[Span]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Score each word in context and each boundary between consecutive words."""
        import numpy as np

        signal = self._scores(text, words)
        shape = [_shape(text[a:b]) for a, b in words]
        here = np.column_stack((signal, shape))
        gaps = [text[: words[0][0]]]
        gaps.extend(text[b:c] for (_, b), (c, _) in zip(words, words[1:], strict=False))
        gaps.append(text[words[-1][1] :])
        sep = np.asarray([_separator(s) for s in gaps], dtype=float)
        pad = np.zeros((1, here.shape[1]))
        left = np.vstack((pad, here[:-1]))
        right = np.vstack((here[1:], pad))
        membership = np.column_stack((np.ones(len(words)), here, sep[:-1], sep[1:], left, right))
        links = np.column_stack((np.ones(len(words) - 1), here[:-1], here[1:], sep[1:-1]))
        return membership, links, signal[:, 8:10]


class MentionResolver:
    """Detect English names in free text. The model directory is always local."""

    name = "mentions"

    def __init__(self, model_dir: str | Path) -> None:
        self._encoder = _Encoder(Path(model_dir))
        import numpy as np

        weights = json.loads(Path(__file__).with_name("mentions.json").read_bytes())
        self._member = np.asarray(weights["member"], dtype=float)
        self._join = np.asarray(weights["join"], dtype=float)
        if (
            self._member.shape != (112,)
            or self._join.shape != (71,)
            or not (np.isfinite(self._member).all() and np.isfinite(self._join).all())
        ):
            raise ValueError("Invalid local classifier weights")

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def find(self, text: str) -> list[Finding]:
        words = _words(text)
        if not words:
            return []
        try:
            members, links, scores = self._encoder.features(text, words)
            include = (members @ self._member >= 0).tolist()
            join = (links @ self._join >= 0).tolist()
            findings = []
            for i, j in _groups(include, join):
                person, org = scores[i:j].sum(axis=0)
                kind = "PERSON" if person >= org else "ORG"
                findings.append(Finding(words[i][0], words[j - 1][1], kind, self.name))
            return findings
        except Exception:
            raise VaultResolverError("The local name resolver failed") from None
