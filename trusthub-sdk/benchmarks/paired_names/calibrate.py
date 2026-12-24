"""Reproduce the 1-D classifier from the four practice sets and 42 invented snippets."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from trusthub.vault.tokenizer import _UNSEEN

from .decoder import features
from .fiction import PRACTICE, unpack
from .models import Pair


def training_examples():
    for key in "abcd":
        path = Path(__file__).parents[1] / "corpus" / f"set_{key}.json"
        data = json.loads(path.read_text(encoding="utf-8").replace("<join>", ""))
        for document in data:
            text = _UNSEEN.sub("", document["text"])
            spans = []
            for item in document["sensitive"]:
                if item["kind"] in {"PERSON", "ORG"}:
                    for m in re.finditer(re.escape(item["value"]), text):
                        spans.append((*m.span(), item["kind"]))
            yield text, spans
    for line in PRACTICE:
        yield unpack(line)


def fit(x, y):
    # Logistic regression by Newton steps, ridge penalty except on the bias.
    w = np.zeros(x.shape[1])
    h = 3.0 * np.eye(len(w))
    h[0, 0] = 0
    for _ in range(40):
        prob = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30.0, 30.0)))
        g = x.T @ (prob - y) + h @ w
        delta = np.linalg.solve((x.T * (prob * (1.0 - prob))) @ x + h, g)
        w -= delta
        if np.max(np.abs(delta)) < 1e-8:
            return w
    raise RuntimeError("Calibration did not converge")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    args = parser.parse_args()
    pair = Pair(args.models)
    xs, ys = [], []
    for text, labels in training_examples():
        spans, x, _ = features(text, *pair.pieces(text))
        if spans:
            xs.append(x)
            ys.extend(int(any(a < j and i < b for a, b, _ in labels)) for i, j in spans)
    coef = fit(np.vstack(xs), np.asarray(ys))
    print("WEIGHTS =", tuple(round(float(v), 7) for v in coef))


if __name__ == "__main__":
    main()
