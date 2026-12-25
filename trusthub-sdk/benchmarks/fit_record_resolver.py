"""Reproduce the word calibration on the invented practice sets A, B and C only."""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from trusthub.vault.record_resolver import _PART, _WEIGHTS, RecordResolver, _features


def observations(resolver):
    root = Path(__file__).with_name("corpus")
    for letter in "abc":
        raw = (root / f"set_{letter}.json").read_text(encoding="utf-8").replace("<join>", "")
        for record in json.loads(raw):
            text = record["text"]
            parts = list(_PART.finditer(text))
            if not parts:
                continue
            features, _ = _features(text, parts, resolver._scores(text, parts))
            # Training targets only. Never passed to a tagger or used at inference.
            private = np.zeros(len(text), dtype=bool)
            for item in record["sensitive"]:
                for match in re.finditer(re.escape(item["value"]), text):
                    private[slice(*match.span())] = True
            labels = [private[slice(*p.span())].mean() >= 0.5 for p in parts]
            yield features, labels


def fit(x, y):
    """Newton steps for logistic loss plus the squared L2 norm, intercept included."""
    weights = np.zeros(x.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-(x @ weights)))
        curvature = x.T @ (x * (p * (1 - p))[:, None]) + 2 * np.eye(x.shape[1])
        gradient = x.T @ (p - y) + 2 * weights
        step = np.linalg.solve(curvature, gradient)
        weights -= step
        if np.abs(step).max() < 1e-7:
            return weights
    raise RuntimeError("Calibration failed to converge")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    rows, labels = zip(*observations(RecordResolver(args.model_dir)), strict=True)
    weights = fit(np.vstack(rows), np.hstack(labels).astype(float))
    print(", ".join(f"{w:.6f}" for w in weights))
    print("Largest difference from bundled coefficients", np.max(np.abs(weights - _WEIGHTS)))


if __name__ == "__main__":
    main()
