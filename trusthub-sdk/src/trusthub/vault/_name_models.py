"""Pinned, local-only ONNX inputs used by the optional name resolver.

The model IDs determine the label indices below. We don't install model packages,
load model Python, contact the Hub, or accept third-party code from a model folder.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort  # type: ignore[import-untyped]
from tokenizers import Tokenizer

from trusthub.exceptions import VaultResolverError


@dataclass(frozen=True)
class Model:
    slug: str
    repo: str
    revision: str
    file: str
    sha256: str
    tokenizer_sha256: str
    person: tuple[int, ...]
    company: tuple[int, ...]


# The tokenizer, the encoder and the aggregation coefficients are a single version.
MODELS = (
    Model(
        "compact",
        "onnx-community/bert-small-pii-detection-ONNX",
        "6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c",
        "onnx/model_int8.onnx",
        "40e94266f077c088d3dda3e12fe7be8faa1cae862c3e3fe84b799439c509095a",
        "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        (29, 30),
        (25, 26),  # PERSON, ORGANIZATION
    ),
    Model(
        "ettin",
        "rulesentry-io/ettin-32m-nemotron-pii-onnx",
        "a7564cc972723bd22ccb3c7a248aadb456adb267",
        "model.onnx",
        "b28686142e62f70dbd5ee9b325b8f8ad8a1daa6089581320026e26b67eb6d713",
        "c7a995f78d60cc3c253902f4b5becfe2f9d0b44f78e6e2f81a343a0cb71789e6",
        (24, 31, 77, 83),
        (8, 63),  # first_name + last_name, company_name
    ),
    Model(
        "moz8",
        "Mozilla/smart-pii-redactor-v1-onnx",
        "5febfa13dbaa8771072af90914fee0de8bbcf6b7",
        "onnx/model_uint8.onnx",
        "52b15779ef165a2dc842d62e3313136bd1300861bc57bf70a6a0bace9e0c542f",
        "34db0a1703b637fb1be0fd0a16496d73a0ef728fb37f35bbcfa4936a8f331fe1",
        (1, 2),
        (13, 14),  # PERSON, ORG
    ),
)


def verified_bytes(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise VaultResolverError("Wrong local name model or tokenizer version")
    return data


class Encoder:
    def __init__(self, root: Path, spec: Model) -> None:
        folder = root / spec.slug
        self._spec = spec
        self.tokenizer = Tokenizer.from_str(
            verified_bytes(folder / "tokenizer.json", spec.tokenizer_sha256).decode("utf-8")
        )
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        # Each pinned encoder has exactly one start and one end token.
        self._start, self._end = self.tokenizer.encode("").ids
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        # Three sequential sessions should not spin waiting for one another.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            verified_bytes(folder / spec.file, spec.sha256),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._inputs = {i.name for i in self._session.get_inputs()}

    def scores(self, text: str) -> np.ndarray:
        """Per-character person and organization evidence. Never average away an overlap."""
        result = np.zeros((len(text), 2), np.float32)
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        ids, spans = encoded.ids, encoded.offsets
        # Slice the entire token sequence explicitly. Keep original offsets and
        # 48 real tokens of context where two consecutive windows join.
        start_index = 0
        while start_index < len(ids):
            stop = min(len(ids), start_index + 254)
            chunk = [self._start, *ids[start_index:stop], self._end]
            available = {
                "input_ids": chunk,
                "attention_mask": [1] * len(chunk),
                "token_type_ids": [0] * len(chunk),
            }
            inputs = {key: np.asarray([available[key]], np.int64) for key in self._inputs}
            logits = self._session.run(None, inputs)[0][0, 1:-1]
            offsets = spans[start_index:stop]
            start_index = stop if stop == len(ids) else stop - 48
            if len(logits) != len(offsets) or not np.isfinite(logits).all():
                raise VaultResolverError("Invalid local name model output")
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            tags = (self._spec.person, self._spec.company)
            evidence = np.stack([probs[:, group].sum(axis=1) for group in tags], axis=1)
            for (start, end), row in zip(offsets, evidence, strict=True):
                if not 0 <= start <= end <= len(text):
                    raise VaultResolverError("Invalid local name tokenizer offsets")
                # Some subwords include preceding spaces.
                while start < end and text[start].isspace():
                    start += 1
                if start < end:
                    block = result[start:end]
                    np.maximum(block, row, out=block)
        return result
