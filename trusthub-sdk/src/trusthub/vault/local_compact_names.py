"""Opt-in local name detection using a pinned compact INT8 BERT export.

This probabilistic PERSON/ORG detector is English-focused and does not
guarantee complete redaction. Use other resolvers for other kinds of PII.
The caller supplies a trusted read-only directory; no model downloads or
external inference are performed here.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from threading import Lock

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

ARTIFACT_HASHES = {
    "config.json": "0e4a9201c26b524b3b406dce8b2e1ccc178680775f9c579c351af1d9e3cc0ed7",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "onnx/model_int8.onnx": "40e94266f077c088d3dda3e12fe7be8faa1cae862c3e3fe84b799439c509095a",
}
MODEL_REPOSITORY = "onnx-community/bert-small-pii-detection-ONNX"
MODEL_REVISION = "6cb4e77c2b2c7f81e731b88cffa9b7a6fc675a4c"
LABELS = ("O", "B-PERSON", "I-PERSON", "B-ORGANIZATION", "I-ORGANIZATION")
KINDS = {1: "PERSON", 2: "PERSON", 3: "ORG", 4: "ORG"}
CONFIG = ("token", 1, 4, 1, True)


def _verify_artifact(root):
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Expected a local directory")
    for name, expected in ARTIFACT_HASHES.items():
        path = root / name
        if not path.is_file() or any(p.is_symlink() for p in (path, path.parent)):
            raise ValueError("Missing or linked artifact")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Artifact digest mismatch")


def _windows(text):
    words = list(re.finditer(r"\S+", text))
    if len(words) <= 96:
        if words:
            yield 0, text
        return
    for first in range(0, len(words), 80):
        last = min(first + 96, len(words))
        start, end = words[first].start(), words[last - 1].end()
        yield start, text[start:end]
        if last == len(words):
            break


def units(rows, mode):
    import numpy as np

    if mode == "token":
        return [(a, b, e) for a, b, _, e in rows]
    grouped = []
    for a, b, w, e in rows:
        if grouped and w is not None and grouped[-1][2] == w and a <= grouped[-1][1]:
            old = grouped[-1]
            grouped[-1] = (old[0], max(old[1], b), w, old[3] + [e])
        else:
            grouped.append((a, b, w, [e]))
    out = []
    for a, b, _, es in grouped:
        # B is evidence of a start at the first subtoken; later subtokens
        # may have I labels. Aggregate without rewarding extra wordpieces.
        first = es[0]
        tail = np.asarray(es[1:])
        if len(tail):
            e = first.copy()
            e[0] = np.mean([x[0] for x in es])
            for j in (1, 3):
                evidence = np.maximum(tail[:, j], tail[:, j + 1])
                e[j] = (first[j] + sum(evidence)) / len(es)
                e[j + 1] = (first[j + 1] + sum(evidence)) / len(es)
        else:
            e = first.copy()
        out.append((a, b, e))
    return out


def decode(text, rows, config):
    import numpy as np

    mode, bias, continuation, penalty = config
    seq = units(rows, mode)
    if not seq:
        return []
    # Start and continuation scores are independent. A legal BIO sequence
    # may start an entity only with B; I may follow same-category B or I.
    trans = np.zeros((5, 5), dtype=np.float64)
    for j in (2, 4):
        trans[:, j] = -np.inf
        trans[j - 1, j] = trans[j, j] = 0.0
    start = np.array([0.0, bias - penalty, -np.inf, bias - penalty, -np.inf])
    bias_vector = np.array([0, bias - penalty, continuation, bias - penalty, continuation])
    dp = seq[0][2] + start
    history = []
    for i, (a, _b, e) in enumerate(seq[1:], 1):
        t = trans
        prev_end = seq[i - 1][1]
        if a > prev_end and not text[prev_end:a].isspace():
            t = trans.copy()
            t[:, 2] = t[:, 4] = -np.inf
        scores = dp[:, None] + t
        prev = scores.argmax(axis=0)
        dp = scores[prev, np.arange(5)] + e + bias_vector
        history.append(prev)
    state = int(dp.argmax())
    states = [state]
    for prev in reversed(history):
        state = int(prev[state])
        states.append(state)
    states.reverse()
    current = None
    spans = []
    for (a, b, _), s in zip(seq, states, strict=True):
        if s == 0:
            if current:
                spans.append(current)
                current = None
        elif s in (2, 4) and current and current[2] == KINDS[s]:
            current = (current[0], max(b, current[1]), current[2])
        else:
            if current:
                spans.append(current)
            current = (a, b, KINDS[s])
    if current:
        spans.append(current)
    return spans


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def consensus(text, rows, config):
    mode, bias, cont, limit, drop = config
    base = decode(text, rows, ("word", 2, 6, 1))
    alternate = decode(text, rows, (mode, bias, cont, 0))
    words = units(rows, "word")
    out = []
    for a, b, k in base:
        peers = [(x, y) for x, y, t in alternate if t == k and overlap(a, b, x, y)]
        relevant = [(x, y, e) for x, y, e in words if a <= x < y <= b]
        if not peers:
            # A disagreement is not automatically a false positive.
            # Only the explicitly experimental drop variant permits removal
            # when even the raw target emission never wins in this span.
            ids = (1, 2) if k == "PERSON" else (3, 4)
            if drop and relevant and all(max(e[j] for j in ids) < e[0] for _, _, e in relevant):
                continue
            out.append((a, b, k))
            continue
        left = max(a, min(x for x, _ in peers))
        right = min(b, max(y for _, y in peers))
        # Do not trim inside a tokenizer word, and never split a span.
        covered = [(x, y) for x, y, _ in relevant if overlap(x, y, left, right)]
        if not covered:
            out.append((a, b, k))
            continue
        first, last = covered[0][0], covered[-1][1]
        remove_left = sum(y <= first for x, y, _ in relevant)
        remove_right = sum(x >= last for x, y, _ in relevant)
        if remove_left + remove_right <= limit and overlap(a, b, first, last) * 2 >= b - a:
            out.append((first, last, k))
        else:
            out.append((a, b, k))
    return out


class _Engine:
    def __init__(self, root, threads):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        c = json.loads((root / "config.json").read_text(encoding="utf-8"))
        self.labels = {int(k): v for k, v in c["id2label"].items()}
        if set(self.labels) != set(range(len(self.labels))):
            raise ValueError("Invalid label indices")
        rev = {label: i for i, label in self.labels.items()}
        if len(rev) != len(self.labels) or not set(LABELS) <= set(rev):
            raise ValueError("Unexpected label schema")
        self.ids = [rev[x] for x in LABELS[1:]]
        self.other = [i for i in self.labels if i not in self.ids]
        self.limit = min(512, int(c["max_position_embeddings"]))
        self.tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tok.no_truncation()
        self.tok.no_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(
            str(root / "onnx/model_int8.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.inputs = {x.name for x in self.sess.get_inputs()}
        if not (
            {"input_ids", "attention_mask"}
            <= self.inputs
            <= {"input_ids", "attention_mask", "token_type_ids"}
        ):
            raise ValueError("Unexpected model inputs")
        if [o.name for o in self.sess.get_outputs()] != ["logits"]:
            raise ValueError("Unexpected model outputs")

    def infer(self, text):
        import numpy as np

        chunks = []
        for offset, chunk in _windows(text):
            enc = self.tok.encode(chunk, add_special_tokens=True)
            if len(enc.ids) > self.limit:
                raise ValueError("Token budget exceeded")
            values = {
                "input_ids": enc.ids,
                "attention_mask": enc.attention_mask,
                "token_type_ids": enc.type_ids,
            }
            feed = {k: np.array([values[k]], dtype=np.int64) for k in self.inputs}
            logits = self.sess.run(["logits"], feed)[0]
            if logits.shape != (1, len(enc.ids), len(self.labels)) or not np.isfinite(logits).all():
                raise ValueError("Invalid logits")
            rows = []
            for i, ((a, b), special, wid) in enumerate(
                zip(enc.offsets, enc.special_tokens_mask, enc.word_ids, strict=True)
            ):
                if special or a == b:
                    continue
                if not 0 <= a < b <= len(chunk):
                    raise ValueError("Invalid offset")
                raw = logits[0, i]
                emission = np.array([max(raw[self.other]), *raw[self.ids]], dtype=np.float64)
                rows.append((offset + a, offset + b, wid, emission))
            if rows:
                chunks.append(rows)
        return chunks


class LocalCompactNameResolver:
    """Explicitly opt-in CPU-only PERSON/ORG detector."""

    name = "local-compact-names"

    def __init__(self, directory: str | Path, *, threads: int = 2):
        if type(threads) is not int or not 1 <= threads <= 8:
            raise ValueError("threads must be an integer from 1 through 8")
        try:
            root = Path(directory).absolute()
            _verify_artifact(root)
            self._engine = _Engine(root, threads)
        except Exception:
            raise VaultResolverError("Could not load local compact detector") from None
        self._lock = Lock()

    def find(self, text):
        try:
            if not isinstance(text, str):
                raise TypeError("Expected text")
            with self._lock:
                spans = set()
                for rows in self._engine.infer(text):
                    spans.update(consensus(text, rows, CONFIG))
                result = []
                for a, b, kind in sorted(spans):
                    if not 0 <= a < b <= len(text) or kind not in ("PERSON", "ORG"):
                        raise ValueError("Invalid span")
                    result.append(Finding(a, b, kind, self.name))
                return result
        except Exception:
            raise VaultResolverError("Local compact detection failed") from None

    def classify_fields(self, paths):
        return {}
