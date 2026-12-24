"""Checked local data files only. No Hub client, HTTP, pickles or model Python code."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as rt
from tokenizers import Tokenizer
from trusthub.exceptions import VaultResolverError

# Same column order on both sides: B/I for PERSON, ORG, LOCATION, then an
# auxiliary (HONORIFIC on the left, PUBLIC_NAME on the right).
LEFT = (
    "grv",
    "model.quant.onnx",
    "b227845ff4989c9f7383874b841895dfbdb9a4d7a20ceb39c3f187271894bf2a",
    "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    512,
    [31, 32, 27, 28, 21, 22, 13, 14],
)
RIGHT = (
    "moz",
    "onnx/model_q4.onnx",
    "d4d7a4f984bd57032bc9a8d4c642879d5b460b995a317082f22d6e5d964c0357",
    "34db0a1703b637fb1be0fd0a16496d73a0ef728fb37f35bbcfa4936a8f331fe1",
    256,
    [1, 2, 13, 14, 17, 18, 21, 22],
)


def _checked(path: Path, expected: str) -> bytes:
    with path.open("rb") as source:
        data = source.read(32_000_001)
    if len(data) > 32_000_000 or hashlib.sha256(data).hexdigest() != expected:
        raise VaultResolverError("Incorrect paired-name artifact: " + path.name)
    return data


class _Encoder:
    def __init__(self, base: Path, spec: tuple, threads: int):
        subpath, filename, model_hash, token_hash, limit, self.columns = spec
        root = base / subpath
        self.tok = Tokenizer.from_buffer(_checked(root / "tokenizer.json", token_hash))
        self.tok.no_padding()
        self.tok.enable_truncation(max_length=limit, stride=48)
        opts = rt.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = threads
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        opts.log_severity_level = 4
        self.session = rt.InferenceSession(
            _checked(root / filename, model_hash), opts, providers=["CPUExecutionProvider"]
        )

    def pieces(self, text: str) -> list:
        enc = self.tok.encode(text, add_special_tokens=True)
        seen = {}
        # Prefer the occurrence with the most context on its shorter side.
        for window in (enc, *enc.overflowing):
            ids = window.ids
            result = self.session.run(
                None,
                {
                    "input_ids": np.asarray([ids], dtype=np.int64),
                    "attention_mask": np.asarray([window.attention_mask], dtype=np.int64),
                },
            )[0][0]
            if result.shape[0] != len(ids) or not np.isfinite(result).all():
                raise ValueError("Invalid local token scores")
            probs = np.exp(result - result.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            selected = probs[:, self.columns].tolist()
            for n, (offset, row) in enumerate(zip(window.offsets, selected, strict=True)):
                if offset[0] >= offset[1]:
                    continue
                depth = min(n, len(ids) - 1 - n)
                if offset not in seen or depth > seen[offset][0]:
                    seen[offset] = (depth, (*offset, *row, ids[n]))
        return [seen[key][1] for key in sorted(seen)]


class Pair:
    """Sequential CPU sessions. Callers keep weights, never previous inputs or labels."""

    def __init__(self, models: Path, threads: int = 2):
        if not isinstance(threads, int) or not 1 <= threads <= 32:
            raise ValueError("Choose 1 to 32 CPU threads")
        self.left = _Encoder(Path(models), LEFT, threads)
        self.right = _Encoder(Path(models), RIGHT, threads)

    def pieces(self, text: str) -> tuple[list, list]:
        return self.left.pieces(text), self.right.pieces(text)
