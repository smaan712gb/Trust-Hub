"""Read pinned MiniLM artifacts from local files and expose middle-layer word features."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

from trusthub.exceptions import VaultResolverError

from ._features import Word, relations, words

# sentence-transformers/all-MiniLM-L6-v2, commit 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
_FILES = {
    "tokenizer.json": (466247, "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"),
    "model_quint8_avx2.onnx": (
        23046789,
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    ),
}
_WIDTH = 384
_WINDOW = 240
_MARGIN = 40


def _checked(path: Path) -> bytes:
    size, digest = _FILES[path.name]
    with path.open("rb") as f:
        data = f.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise VaultResolverError(f"Wrong size or SHA-256 for {path.name}")
    return data


def _prefix(graph_bytes: bytes) -> bytes:
    # These intermediate states retain more word-level detail than the pooling layer.
    # Copy the original output type and keep just the ancestors of blocks 3 and 4.
    onnx = import_module("onnx")
    model = onnx.load_model_from_string(graph_bytes)
    graph = model.graph
    for layer in (2, 3):
        entry = graph.output.add()
        entry.CopyFrom(graph.output[0])
        entry.name = f"/encoder/layer.{layer}/output/LayerNorm/Add_1_output_0"
    del graph.output[0]
    required = {out.name for out in graph.output}
    nodes = []
    for node in reversed(graph.node):
        if required.intersection(node.output):
            nodes.append(node)
            required.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(nodes))
    params = [p for p in graph.initializer if p.name in required]
    del graph.initializer[:]
    graph.initializer.extend(params)
    return bytes(model.SerializeToString())


@dataclass
class Features:
    items: list[Word]
    edges: list[int]
    tokens: Any
    pairs: Any


class Encoder:
    """The optional stack is imported only on explicit construction."""

    def __init__(self, directory: Path) -> None:
        vocab = _checked(directory / "tokenizer.json")
        graph = _checked(directory / "model_quint8_avx2.onnx")
        self.np = import_module("numpy")
        self.tokenizer = import_module("tokenizers").Tokenizer.from_buffer(vocab)
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        ort = import_module("onnxruntime")
        ort.disable_telemetry_events()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            _prefix(graph), options, providers=["CPUExecutionProvider"]
        )

    def _states(self, ids: list[int]) -> Any:
        # Adjacent windows overlap by two margins. Each piece gets exactly one vector.
        np = self.np
        size = len(ids)
        states = np.empty((size, _WIDTH), dtype=np.float32)
        for start in range(0, size, _WINDOW - 2 * _MARGIN):
            end = min(start + _WINDOW, size)
            seq = np.asarray([[101, *ids[start:end], 102]], dtype=np.int64)
            first, second = self.session.run(
                None,
                {
                    "input_ids": seq,
                    "attention_mask": np.ones_like(seq),
                    "token_type_ids": np.zeros_like(seq),
                },
            )
            a = 0 if start == 0 else _MARGIN
            b = end - start if end == size else _WINDOW - _MARGIN
            states[start + a : start + b] = (
                first[0, 1 + a : 1 + b] + second[0, 1 + a : 1 + b]
            ) * 0.5
            if end == size:
                break
        if not np.isfinite(states).all():
            raise ValueError("Non-finite word vectors")
        return states

    def extract(self, text: str) -> Features | None:
        items = words(text)
        if not items:
            return None
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        offsets = encoded.offsets
        states = self._states(encoded.ids)
        np = self.np
        vectors = []
        shapes = []
        pos = 0
        for w in items:
            while pos < len(offsets) and offsets[pos][1] <= w.start:
                pos += 1
            stop = pos
            while stop < len(offsets) and offsets[stop][0] < w.end:
                stop += 1
            if stop == pos:
                # The normalizer can discard characters, for example modifier marks.
                raise ValueError("Cannot align word pieces")
            vectors.append(states[pos:stop].mean(0))
            count = min(6, stop - pos)
            shapes.append([*w.features, count / 3, count > 1, count > 2, count / len(w.text)])
        context = np.asarray(vectors, dtype=np.float32)
        surface = np.asarray(shapes, dtype=np.float32)
        features = np.hstack((0.5 * context, 2 * surface))
        # A second view scores whether two words belong to the very same span.
        links = relations(text, items)
        edges = list(links)
        indices = np.asarray(edges, dtype=np.int32)
        joint = np.hstack((0.30 * context, 1.5 * surface))
        extra = np.asarray(list(links.values()), dtype=np.float32).reshape(-1, 20)
        pairs = np.hstack((joint[indices], joint[indices + 1], 2.5 * extra))
        return Features(items, edges, features, pairs)
