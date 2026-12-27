"""Rebuild the three readouts from the four development sets. No private inputs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from trusthub.vault.context_names._encoder import Encoder, Features

CORPUS = Path(__file__).parent / "corpus"


def _targets(doc: dict[str, Any], f: Features) -> tuple[Any, Any]:
    # Assign labels by offsets. A positive link requires ONE name covering both words.
    spans = [
        (m.start(), m.end(), 1 if entry["kind"] == "PERSON" else 2)
        for entry in doc["sensitive"]
        if entry["kind"] in {"PERSON", "ORG"}
        for m in re.finditer(re.escape(entry["value"]), doc["text"])
    ]
    tokens = np.zeros(len(f.items), dtype=int)
    for a, b, label in spans:
        for j, w in enumerate(f.items):
            if a <= w.start and w.end <= b:
                tokens[j] = label
    edges = np.array(
        [
            any(a <= f.items[i].start and f.items[i + 1].end <= b for a, b, _ in spans)
            for i in f.edges
        ],
        dtype=bool,
    )
    return tokens, edges


def _fit(x: Any, y: Any) -> list[float]:
    # Logistic loss, L2 penalty with C = 0.2, unpenalized intercept.
    x = np.asarray(x, dtype=np.float64)
    center = x.mean(axis=0)
    x -= center
    signed = 2.0 * y - 1

    def objective(v: Any) -> tuple[float, Any]:
        w = v[:-1]
        margin = signed * (x @ w + v[-1])
        loss = np.logaddexp(0, -margin).sum() + 2.5 * (w @ w)
        error = -signed * expit(-margin)
        grad = np.r_[x.T @ error + 5 * w, error.sum()]
        return float(loss), grad

    result = minimize(
        objective,
        np.zeros(x.shape[1] + 1),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7},
    )
    if not result.success:
        raise RuntimeError(result.message)
    weights = result.x
    weights[-1] -= center @ weights[:-1]
    return list(np.round(weights, 6).tolist())


def train(
    groups: dict[str, list[tuple[Any, Any, Any, Any]]], holdout: str = ""
) -> dict[str, list[float]]:
    rows = [row for group, items in groups.items() if group != holdout for row in items]
    tokens, labels, pairs, joined = zip(*rows, strict=True)
    x = np.vstack(tokens)
    y = np.concatenate(labels)
    return {
        "name": _fit(x, y != 0),
        "organization": _fit(x[y != 0], y[y != 0] == 2),
        "join": _fit(np.vstack(pairs), np.concatenate(joined)),
    }


def samples(encoder: Encoder) -> dict[str, list[tuple[Any, Any, Any, Any]]]:
    groups = {}
    for group in ("a", "b", "c", "d"):
        rows = []
        raw = (CORPUS / f"set_{group}.json").read_text(encoding="utf-8")
        for doc in json.loads(raw.replace("<join>", "")):
            f = encoder.extract(doc["text"])
            if f is not None:
                y, links = _targets(doc, f)
                rows.append((f.tokens, y, f.pairs, links))
        groups[group] = rows
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path, help="Write a new JSON file without overwriting")
    parser.add_argument(
        "--check-folds", action="store_true", help="Also evaluate held-out sets A to D"
    )
    args = parser.parse_args()
    encoder = Encoder(args.model)
    groups = samples(encoder)
    output = train(groups)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("{\n")
        for index, (key, row) in enumerate(output.items()):
            if index:
                stream.write(",\n")
            stream.write(f'  "{key}": [\n')
            lines = [json.dumps(row[i : i + 8])[1:-1] for i in range(0, len(row), 8)]
            stream.write("    " + ",\n    ".join(lines) + "\n  ]")
        stream.write("\n}\n")

    if args.check_folds:
        from context_names import score

        from trusthub.vault.context_names import ContextNameResolver

        # Swap all three readouts before scoring the corresponding development set.
        # Each fit excludes that entire file. The encoder itself is frozen.
        model = ContextNameResolver(args.model)
        results = {}
        for group in groups:
            model._weights = model._arrays(train(groups, group))
            raw = (CORPUS / f"set_{group}.json").read_text(encoding="utf-8")
            results[group] = score(json.loads(raw.replace("<join>", "")), model)
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
