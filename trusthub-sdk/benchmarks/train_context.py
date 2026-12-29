"""Refit three local logistic heads using public A-C and invented records.

Example commands and pinned assets in context.md. No network access, pickle,
credentials or writes to the package. Refuse to overwrite an existing file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from context_samples import business, payments, sequences
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from span_lattice import SpanLatticeResolver, positions, read_set

from trusthub.vault.span_lattice.context._features import (
    NAMES,
    extended,
    features,
    proposals,
    proposed,
    usable,
)
from trusthub.vault.span_lattice.context._models import Encoder, Tagger
from trusthub.vault.span_lattice.context._payments import MONEY, contexts


def name_examples(encoder, tagger):
    """Produce a direct span table and a second table including surrounding context."""
    lattice = SpanLatticeResolver()
    sets = {key: read_set(key) for key in "abc"}
    sets.update(sequences=sequences(), business=business())
    direct, joint = [], []
    for key, records in sets.items():
        sizes = len(direct), len(joint)
        for doc in records:
            text = doc["text"]
            base = list(lattice.find(text))
            views = tagger.views(text)
            targets, other = [], set()
            for tag in doc["sensitive"]:
                mask = positions(text, tag["value"])
                if tag["kind"] in NAMES:
                    targets.append(mask)
                else:
                    other.update(mask)
            boxes = set(proposals(text, base, views))
            for a, b in sorted(boxes.union(proposed(text))):
                points = {i for i in range(a, b) if not text[i].isspace()}
                if not points or points.intersection(other):
                    continue
                overlap = max((len(points & v) / len(points | v) for v in targets), default=0.0)
                inside = max((len(points & v) / len(points) for v in targets), default=0.0)
                # A fragment of a real name is a poor negative example.
                if 0 < overlap < 0.84 and inside >= 0.5:
                    continue
                y = int(overlap >= 0.84 and inside > 0.8)
                if (a, b) in boxes:
                    direct.append((features(text, a, b, base, views), y))
                if usable(text, a, b):
                    joint.append((extended(text, a, b, base, views, encoder), y))
        print(key, "direct", len(direct) - sizes[0], "joint", len(joint) - sizes[1], flush=True)
    return direct, joint


def fit_names(rows, penalty):
    """L2 on the non-intercept coefficients. Products use the inference precision."""
    x = np.stack([v for v, _ in rows])
    sign = 1 - 2 * np.asarray([label for _, label in rows], dtype=np.float32)

    def objective(w):
        current = w.astype(np.float32)
        margin = (x @ current[:-1] + current[-1]) * sign
        loss = float(np.logaddexp(0.0, margin.astype(np.float64)).sum())
        residual = expit(margin) * sign
        grad = np.concatenate([x.T @ residual, [residual.sum()]])
        loss += 0.5 * penalty * (w[:-1] @ w[:-1])
        grad[:-1] += penalty * w[:-1]
        return loss, grad

    start = np.zeros(x.shape[1] + 1, dtype=np.float64)
    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=250, maxls=48, ftol=1e-7, gtol=1e-4),
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(str(result.message))
    print(x.shape, "iterations", result.nit, "loss", round(result.fun, 4), flush=True)
    return result.x.astype(np.float32)


def fit_amounts(encoder):
    """Supervise both sides of matched templates with the same amount."""
    values, labels = [], []
    for doc in payments():
        text = doc["text"]
        found = list(MONEY.finditer(text))
        if len(found) != 1 or found[0][0] != doc["candidate"]:
            raise ValueError("Misaligned training payment")
        values.append(encoder.payment(*contexts(text, *found[0].span())))
        labels.append(int(bool(doc["sensitive"])))
    x = np.stack(values)
    model = LogisticRegression(C=1.4, max_iter=540, tol=1e-7, solver="lbfgs").fit(x, labels)
    if model.n_iter_[0] >= 540:
        raise RuntimeError("Payment fit did not converge")
    print("payments", x.shape, "iterations", model.n_iter_[0], flush=True)
    return np.r_[model.coef_[0], model.intercept_]


def serialize(heads):
    parts = {}
    for name, vec in heads.items():
        spec = ".9g" if vec.dtype == np.float32 else ".17g"
        numbers = [float(format(float(x), spec)) for x in vec]
        if not np.array_equal(vec, np.array(numbers, dtype=vec.dtype)):
            raise ValueError("Unexpected rounding loss")
        parts[name] = numbers
    return json.dumps(parts, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("tagger", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a new output file")
    encoder = Encoder(args.encoder)
    amount = fit_amounts(encoder)
    direct, joint = name_examples(encoder, Tagger(args.tagger))
    data = serialize(
        {
            "amount": amount,
            "span": fit_names(direct, 4.0),
            "joint": fit_names(joint, 5.0),
        }
    )
    with args.destination.open("x", encoding="utf-8", newline="\n") as out:
        out.write(data)


if __name__ == "__main__":
    main()
