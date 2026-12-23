"""Local taggers for record privacy. No model discovery, downloads or remote Python."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Files:
    directory: str
    repository: str
    revision: str
    # Repository path, byte count, SHA-256. Each directory holds the three basenames.
    assets: tuple[tuple[str, int, str], ...]

    def read(self, root: Path, index: int) -> bytes:
        remote, size, digest = self.assets[index]
        path = root / self.directory / Path(remote).name
        with path.open("rb") as stream:
            content = stream.read(size + 1)
        if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Unexpected record model file: {self.directory}/{path.name}")
        return content


RECORDS = Files(
    "newmean",
    "newmean-ai/pii-large",
    "1434be9ffb6f789468acdfedde9faedaae6f297e",
    (
        ("config.json", 1251, "bad7b048fa9ff467cd99e3e0fe12fa490d266ff28d0f02458febcec3a11642ff"),
        (
            "tokenizer.json",
            2554906,
            "547c77a3f8f9ef1373006affb044bc8d487868a11e3cd199e72e6ba2266969fa",
        ),
        (
            "onnx/model_q4e.onnx",
            15492704,
            "576a030d803517d21423a2dc97d7a83fcb68563eec768ee7fbb0d95da91def40",
        ),
    ),
)
CONTACTS = Files(
    "lens",
    "tinylens/pii-detection-base",
    "e61141e24c4342d3c3b1a20a56ed2b4982018466",
    (
        ("config.json", 6311, "7b7b18b3734922b8bde10232dff85b963167d80dc08cbf8cba1f08cc6eea2f76"),
        (
            "tokenizer.json",
            669176,
            "1af4308a2c3bb1fa20bffc3c14b491ba070ecaa3f57f2418d1c386dd73f930ed",
        ),
        (
            "onnx/model_quantized.onnx",
            65919480,
            "a0d9524db2ae3181945299c6ea497fd619a791be79643deabb7eb741153c8ef5",
        ),
    ),
)
# One model understands fields, the second contributes names and handles only.
_RECORD_TYPES = {
    "PERSON": "PERSON",
    "PERSON_L2": "PERSON",
    "ORG": "ORG",
    "USERNAME": "USERNAME",
    "DATE_OF_BIRTH": "DOB",
    "ID_NUMBER": "OTHERID",
    "FINANCIAL": "ACCOUNT",
    "EMAIL": "EMAIL",
    "PHONE": "PHONE",
    "ADDRESS": "ADDRESS",
    "SECRET": "SECRET",
}
_CONTACT_TYPES = {
    "first_name": "PERSON",
    "last_name": "PERSON",
    "company_name": "ORG",
    "user_name": "USERNAME",
}


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str
    confidence: float


class Tagger:
    """Non-generative BIO predictions. Text is never part of an instruction."""

    def __init__(self, root: Path, files: Files) -> None:
        config = json.loads(files.read(root, 0))
        tokenizer = files.read(root, 1)
        graph = files.read(root, 2)
        try:
            self.np = import_module("numpy")
            ort = import_module("onnxruntime")
            self.tokenizer = import_module("tokenizers").Tokenizer.from_str(tokenizer.decode())
        except ImportError as exc:
            raise ImportError("Record privacy needs numpy, tokenizers and onnxruntime") from exc
        self.contacts = files == CONTACTS
        mapping = _CONTACT_TYPES if self.contacts else _RECORD_TYPES
        self.labels = [
            (tag.startswith("I-"), mapping.get(tag[2:]))
            for tag in (config["id2label"][str(i)] for i in range(len(config["id2label"])))
        ]
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=512 if self.contacts else 256, stride=64)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(graph, opts, providers=["CPUExecutionProvider"])

    def _predict(self, encoding: Any, cut_left: int, cut_right: int) -> Iterator[tuple[Span, bool]]:
        np = self.np
        ids = np.asarray([encoding.ids], dtype=np.int64)
        logits = self.session.run(
            ["logits"],
            {
                "input_ids": ids,
                "attention_mask": np.ones_like(ids),
            },
        )[0][0]
        if logits.shape != (ids.shape[1], len(self.labels)) or not np.isfinite(logits).all():
            raise ValueError("Record model returned invalid scores")
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        best = probabilities[:, 1:].argmax(axis=1) + 1
        offsets = encoding.offsets
        for i in range(1 + cut_left, len(best) - cut_right - 1):
            start, end = offsets[i]
            inside, kind = self.labels[best[i]]
            if (
                not kind
                or end <= start
                or 1 - probabilities[i, 0] < (0.25 if self.contacts else 0.10)
            ):
                continue
            yield Span(start, end, kind, float(probabilities[i, best[i]])), inside

    def spans(self, text: str) -> Iterator[Span]:
        encoded = self.tokenizer.encode(text)
        windows = [encoded, *encoded.overflowing]
        current = None
        for n, window in enumerate(windows):
            # Divide the 64 overlapping real tokens at their midpoint. Keep context on
            # both sides and let a span continue across the seam. Two special tokens per window.
            for part, inside in self._predict(
                window, 32 if n else 0, 32 if n + 1 < len(windows) else 0
            ):
                if current and (
                    current.end > part.start
                    or (
                        inside
                        and current.kind == part.kind
                        and not text[current.end : part.start].strip()
                    )
                ):
                    current = Span(
                        current.start,
                        max(current.end, part.end),
                        current.kind,
                        max(current.confidence, part.confidence),
                    )
                else:
                    if current:
                        yield current
                    current = part
        if current:
            yield current
