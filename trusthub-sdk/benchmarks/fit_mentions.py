"""Reproduce the two linear classifiers using only the four development collections."""

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from trusthub.vault.mentions import _Encoder, _words


def fit(matrix, target, cost):
    # The first column is the intercept. Penalize all other coefficients.
    weights = 1 + (cost - 1) * target

    def value_and_gradient(w):
        z = matrix @ w
        loss = weights @ (np.logaddexp(0, z) - z * target) + 0.5 * (w[1:] @ w[1:])
        grad = matrix.T @ (weights * (expit(z) - target))
        grad[1:] += w[1:]
        return loss, grad

    result = minimize(
        value_and_gradient,
        np.zeros(matrix.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.tolist()


def example(model, document):
    text = document["text"]
    words = _words(text)
    mentions = [
        match.span()
        for item in document["sensitive"]
        if item["kind"] in ("PERSON", "ORG")
        for match in re.finditer(re.escape(item["value"]), text)
    ]

    def inside(a, b):
        return int(any(start <= a and b <= end for start, end in mentions))

    membership, links, _ = model.features(text, words)
    present = [inside(a, b) for a, b in words]
    connected = [inside(a, b) for (a, _), (_, b) in zip(words, words[1:], strict=False)]
    return membership, links, present, connected


def train(model_dir: Path):
    encoder = _Encoder(model_dir)
    rows = []
    for key in "abcd":
        path = Path(__file__).parent / "corpus" / f"set_{key}.json"
        for doc in json.loads(path.read_text(encoding="utf-8").replace("<join>", "")):
            rows.append(example(encoder, doc))
    member, join, present, connected = zip(*rows, strict=True)
    return {
        "member": fit(np.vstack(member), np.concatenate(present), 4),
        "join": fit(np.vstack(join), np.concatenate(connected), 1),
    }


if __name__ == "__main__":
    print(json.dumps(train(Path(sys.argv[1])), indent=2))
