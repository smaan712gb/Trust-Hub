"""Fit the offline resolver on the four synthetic practice sets, never on the exam."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from trusthub.vault.offline_names import _WORD, _Encoder, _features, _Float


def fit(x: _Float, y: np.ndarray) -> tuple[_Float, _Float, _Float]:
    """Regularized multinomial logistic regression. The background logit is fixed to zero."""
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.035)
    x = np.clip((x - mean) / scale, -5.0, 5.0).astype(np.float64)
    rows = np.arange(len(y))
    regularization = 20.0

    def loss(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta.reshape(-1, 2)
        scores = np.pad(x @ w[1:] + w[0], ((0, 0), (1, 0)))
        p = softmax(scores, axis=1)
        cost = -np.log(p[rows, y].clip(1e-30, 1)).sum()
        cost += regularization / 2 * np.square(w[1:]).sum()
        p[rows, y] -= 1
        gradient = np.vstack((p[:, 1:].sum(axis=0), x.T @ p[:, 1:] + regularization * w[1:]))
        return float(cost), gradient.ravel()

    result = minimize(
        loss,
        np.zeros((x.shape[1] + 1) * 2),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(f"Could not fit the name projection: {result.message}")
    return mean, scale, result.x.reshape(-1, 2).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Trusted local model directory")
    options = parser.parse_args()
    encoder = _Encoder(options.folder)
    features, targets = [], []
    kinds = {"PERSON": 1, "ORG": 2}
    for letter in "abcd":
        path = Path(__file__).parent / "corpus" / f"set_{letter}.json"
        for document in json.loads(path.read_text(encoding="utf-8").replace("<join>", "")):
            text = document["text"]
            words = list(_WORD.finditer(text))
            labels = [
                (*match.span(), kinds[item["kind"]])
                for item in document["sensitive"]
                if item["kind"] in kinds
                for match in re.finditer(re.escape(item["value"]), text)
            ]
            for start, hidden in encoder.windows(words):
                window = words[start : start + len(hidden)]
                x = _features(text, window, hidden)
                for word, row in zip(window, x, strict=True):
                    if word[0][0].isalpha():
                        features.append(row)
                        targets.append(
                            next(
                                (k for a, b, k in labels if a < word.end() and word.start() < b), 0
                            )
                        )
        print(f"Encoded practice set {letter.upper()}", flush=True)
    mean, scale, weights = fit(np.stack(features), np.asarray(targets))
    np.savez(options.folder / "names.npz", mean=mean, scale=scale, weights=weights)


if __name__ == "__main__":
    main()
