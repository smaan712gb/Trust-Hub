"""Opt-in English name spans. No customer list, downloads or changes to vault defaults.

See benchmarks/span_names.md for the two frozen CPU models and local calibration.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    Matrix = NDArray[np.float32]

_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|[\u0300-\u036f])*(?:['’‑-][^\W\d_]+)*|\d+")
# Join e.g. "E. L.", "Last, First", "North & East", or surname<<given.
_GAP = re.compile(r"""[ \t+^.<,"“”&'’‑-]{0,6}""")
_LEGAL_FORM = re.compile(r"LLC|LLP|Ltd|PLC|Inc|Incorporated|Corp|Corporation|GmbH", re.I)
_FIELD = re.compile(
    r"(?:^|[\r\n|;])[ \t]*(?:company|organization|organisation|customer|supplier|vendor|"
    r"employer|buyer|name|employee|contact|client)[ \t]*[:=][ \t]*\Z", re.I,
)
_CONTEXT = "/encoder/layer.3/output/LayerNorm/Add_1_output_0"
_MAX_CHARS = 32_768

# Never accept a substitute graph, external weights or a tokenizer from another release.
_FILES = {
    "mini/model_qint8_arm64.onnx": (
        23026053, "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474"
    ),
    "mini/tokenizer.json": (
        466247, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
    ),
    "cbx/model.onnx": (
        16546836, "d38276833ed74da1b9a4c58863270784e73c076f75a932c712c2c9b7016b5994"
    ),
    "cbx/tokenizer.json": (
        522766, "0cfc19ee6eab7e444b6c260e7767be978b6abd1776a9e3b180503f9f6e340593"
    ),
}


def _verified(directory: Path, filename: str) -> bytes:
    length, expected = _FILES[filename]
    with (directory / filename).open("rb") as stream:
        data = stream.read(length + 1)
    if len(data) != length or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Wrong local asset: {filename}")
    return data


def _windows(ids: list[int]) -> Iterator[tuple[list[int], slice]]:
    """Reserve two special IDs per window and keep each content position exactly once."""
    content = ids[1:-1]
    size, margin = 384, 32
    for start in range(0, len(content), size - 2 * margin):
        part = content[start : start + size]
        last = start + len(part) == len(content)
        # Include the special IDs in model input but never in the stitched output.
        keep = slice(1 + (margin if start else 0), -1 if last else -1 - margin)
        yield [ids[0], *part, ids[-1]], keep
        if last:
            break


class _Encoder:
    def __init__(self, directory: Path, context: bool) -> None:
        import onnx
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.context = context
        prefix = "mini" if context else "cbx"
        raw = _verified(directory, f"{prefix}/tokenizer.json")
        self.tokenizer = Tokenizer.from_str(raw.decode())
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        if not context:
            # Don't keep the BPE cache of words from documents across calls.
            self.tokenizer.model._resize_cache(0)

        graph = _verified(directory, "mini/model_qint8_arm64.onnx" if context else "cbx/model.onnx")
        if context:
            # Read a contextual word representation, before sentence-level pooling.
            model = onnx.load_model_from_string(graph)
            del model.graph.output[:]
            model.graph.output.append(
                onnx.helper.make_tensor_value_info(_CONTEXT, onnx.TensorProto.FLOAT, [1, None, 384])
            )
            graph = model.SerializeToString()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])

    def _pieces(self, ids: list[int]) -> Matrix:
        import numpy as np

        chunks = []
        for window, keep in _windows(ids):
            x = np.array([window], dtype=np.int64)
            inputs = {"input_ids": x}
            if self.context:
                inputs.update(attention_mask=np.ones_like(x), token_type_ids=np.zeros_like(x))
            values = self.session.run(None, inputs)[0][0]
            chunks.append(values[keep])
        return np.concatenate(chunks)

    def words(self, text: str, words: list[re.Match[str]]) -> Matrix:
        import numpy as np

        enc = self.tokenizer.encode(text)
        values = self._pieces(enc.ids)
        offsets = enc.offsets[1:-1]
        start = 0
        pooled = []
        for word in words:
            while start < len(offsets) and offsets[start][1] <= word.start():
                start += 1
            end = start
            while end < len(offsets) and offsets[end][0] < word.end():
                end += 1
            if end == start:
                raise ValueError("No aligned subword")
            chunk = values[start:end]
            pooled.append(chunk.mean(0) if self.context else chunk.max(0))
        return np.stack(pooled)


def _shape(text: str, words: list[re.Match[str]]) -> Matrix:
    import numpy as np

    def gap(s: str) -> list[bool]:
        return [
            not s, s == " ", "\n" in s, "\t" in s, s.isspace() and len(s) > 1,
            "." in s, "," in s, ":" in s, "&" in s, "-" in s, len(s) > 4,
            any(c in s for c in "][|/=@_"),
        ]

    features = []
    for i, word in enumerate(words):
        s = word[0]
        left = words[i - 1].end() if i else 0
        right = words[i + 1].start() if i + 1 < len(words) else len(text)
        features.append([
            s.isdigit(), s.isupper(), s.istitle(), s.islower(), s[0].isupper(), len(s) == 1,
            len(s) <= 2, len(s) > 7, not s.isascii(), not s.isalnum(), not i, i == len(words) - 1,
            *gap(text[left:word.start()]), *gap(text[word.end():right]),
        ])
    return np.asarray(features, dtype=np.float32)


def _neighbors(x: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    import numpy as np

    padded = np.pad(x, ((1, 1), (0, 0)))
    return x, padded[:-2], padded[2:]


class WordFeatures:
    """Shared by the one-time local fit and inference. No word identities as columns."""

    def __init__(self, directory: Path) -> None:
        self.context = _Encoder(directory, context=True)
        self.pii = _Encoder(directory, context=False)

    def __call__(self, text: str, words: list[re.Match[str]]) -> Matrix:
        import numpy as np

        context = self.context.words(text, words)
        shape = _shape(text, words)
        # Center within the document and include its overall casing/punctuation style.
        return np.hstack((
            (context - context.mean(0)) * 0.48,
            *_neighbors(self.pii.words(text, words) * 0.12),
            *_neighbors(shape),
            np.broadcast_to(shape.mean(0) * 4, shape.shape),
        ))


def _company_end(text: str, words: list[re.Match[str]], start: int, end: int) -> int:
    """Complete an already detected org, e.g. '... Supply, LLC'. Never start a finding."""
    if _LEGAL_FORM.fullmatch(words[end - 1][0]):
        return end
    for i in range(end, min(end + 2, start + 8, len(words))):
        gap = text[words[i - 1].end():words[i].start()]
        if not re.fullmatch(r",? {1,3}", gap):
            break
        if _LEGAL_FORM.fullmatch(words[i][0]):
            return i + 1
        if gap.startswith(",") or not words[i][0][0].isupper():
            break
    return end


def _spans(text: str, words: list[re.Match[str]], p: list[list[float]]) -> list[Finding]:
    # Five outputs per word: in any name, person, org, linked left, linked right.
    result = []
    start = 0
    while start < len(words):
        end = start + 1
        while (
            end < len(words)
            and end - start < 8
            and math.sqrt(p[end - 1][4] * p[end][3]) >= 0.01
            and _GAP.fullmatch(text[words[end - 1].end():words[end].start()])
        ):
            end += 1
        # A strong word can carry a weak initial or name particle inside a linked span.
        scores = p[start:end]
        # A named form field can corroborate an already linked multiword candidate.
        left = words[start].start()
        field = (
            len(scores) > 1
            and all(w[0][0].isupper() for w in words[start:end])
            and _FIELD.search(text, max(0, left - 32), left)
        )
        threshold = 0.05 if field else 0.15
        if any(sum(row[:3]) / 2 >= threshold for row in scores):
            person = sum(row[1] for row in scores)
            org = sum(row[2] for row in scores)
            kind = "PERSON" if person >= org else "ORG"
            if kind == "ORG":
                end = _company_end(text, words, start, end)
            result.append(Finding(words[start].start(), words[end - 1].end(), kind, "span-names"))
        start = end
    return result


class SpanNameResolver:
    """Text-only, local name detection for short English documents."""

    name = "span-names"

    def __init__(self, directory: Path) -> None:
        import numpy as np

        self.features = WordFeatures(directory)
        # Fixed-size numeric arrays only. No Python model deserialization.
        with np.load(directory / "span-head.npz", allow_pickle=False) as saved:
            self._weights = tuple(saved[k] for k in ("w", "b", "v", "c"))
        shapes = [(4, 639, 64), (4, 1, 64), (4, 64, 5), (4, 1, 5)]
        for arr, shape in zip(self._weights, shapes, strict=True):
            if arr.shape != shape or arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError("Invalid local span calibration")

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}

    def _score(self, text: str, words: list[re.Match[str]]) -> list[list[float]]:
        import numpy as np

        w, b, v, c = self._weights
        x = self.features(text, words)
        logits = np.maximum(0, x @ w + b) @ v + c
        scores = (1 / (1 + np.exp(-np.clip(logits, -80, 80)))).mean(0)
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite local score")
        result: list[list[float]] = scores.tolist()
        return result

    def find(self, text: str) -> list[Finding]:
        if len(text) > _MAX_CHARS:
            raise VaultResolverError("Split long documents before finding names")
        words = list(_WORD.finditer(text))
        if not words:
            return []
        try:
            return _spans(text, words, self._score(text, words))
        except Exception:
            raise VaultResolverError("Local name detection failed") from None
