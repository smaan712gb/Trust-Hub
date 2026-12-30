"""Reproduce the name experiment on an invented corpus, entirely offline.

Run inside trusthub-sdk with its dependencies installed. The optional refit uses
only the three fixed practice sets. Normal evaluation loads no training data.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver, SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault.tokens import TOKEN
from trusthub.vault.word_names import CalibratedNameResolver, _features

_NAMES = {"PERSON", "ORG"}


def _read(path: Path) -> list[dict[str, Any]]:
    records = json.loads(path.read_text(encoding="utf-8").replace("<join>", ""))
    if not isinstance(records, list) or not records:
        raise ValueError("Expected a nonempty list of invented documents")
    return records


def _refit(resolver: CalibratedNameResolver) -> list[float]:
    """Reproduce the frozen weights, not an installation or evaluation step."""
    import numpy as np

    rows = []
    targets = []
    for letter in "abc":
        for doc in _read(Path(__file__).parent / "corpus" / f"set_{letter}.json"):
            text = doc["text"]
            words = resolver._analyze(text)
            spans = [
                m.span()
                for item in doc["sensitive"]
                if item["kind"] in _NAMES
                for m in re.finditer(re.escape(item["value"]), text)
            ]
            for i, word in enumerate(words):
                rows.append(_features(text, words, i))
                targets.append(any(a <= word.start and word.end <= b for a, b in spans))
    # Logistic regression with L2 penalty 2, leaving the intercept unpenalized.
    x = np.asarray(rows, dtype=float)
    y = np.asarray(targets, dtype=float)
    weights = np.zeros(x.shape[1])
    penalty = 2 * np.eye(len(weights))
    penalty[0, 0] = 0
    for _ in range(24):
        p = 1 / (1 + np.exp(-x @ weights))
        hessian = x.T @ ((p * (1 - p))[:, None] * x) + penalty
        update = np.linalg.solve(hessian, x.T @ (y - p) - penalty @ weights)
        weights += update
        if np.max(np.abs(update)) < 1e-8:
            break
    return [round(float(v), 7) for v in weights]


def _coverage(text: str, redacted: str, vault: TokenVault) -> bytearray:
    """Map replacements back to original offsets. A partial name is not complete."""
    hidden = bytearray(len(text))
    previous = 0
    restored = []
    pos = 0
    for match in TOKEN.finditer(redacted):
        unchanged = redacted[previous : match.start()]
        restored.append(unchanged)
        pos += len(unchanged)
        value = vault.value_of(match.group())
        if value is not None:
            hidden[pos : pos + len(value)] = b"\x01" * len(value)
        restored.append(value if value is not None else match.group())
        pos += len(restored[-1])
        previous = match.end()
    restored.append(redacted[previous:])
    if "".join(restored) != text:
        raise ValueError("Document did not round trip")
    return hidden


def _trial(
    corpus: list[dict[str, Any]], resolvers: list[SensitivityResolver]
) -> tuple[float, int, int, int]:
    elapsed = 0.0
    full = total = collateral = 0
    for doc in corpus:
        text = doc["text"]
        vault = TokenVault()
        start = time.perf_counter()
        output = SemanticTokenizer(vault, resolvers).tokenize(text)
        elapsed += time.perf_counter() - start
        hidden = _coverage(text, output, vault)
        labelled = bytearray(len(text))
        for item in doc["sensitive"]:
            complete = True
            spans = list(re.finditer(re.escape(item["value"]), text))
            if not spans:
                raise ValueError("Label missing from document")
            for match in spans:
                for i in range(*match.span()):
                    labelled[i] = 1
                    if text[i].isalnum() and not hidden[i]:
                        complete = False
            if item["kind"] in _NAMES:
                total += 1
                full += int(complete)
        collateral += sum(
            not c.isspace() and hidden[i] and not labelled[i] for i, c in enumerate(text)
        )
    return 1000 * elapsed / len(corpus), full, total, collateral


def evaluate(
    corpus: list[dict[str, Any]], resolver: CalibratedNameResolver, trials: int
) -> dict[str, Any]:
    strict = PatternResolver(EVERYTHING, strict=True)
    resolvers: list[SensitivityResolver] = [strict, resolver]
    SemanticTokenizer(TokenVault(), resolvers).tokenize("Send the draft to Nora Fenn.")
    runs = [_trial(corpus, resolvers) for _ in range(trials)]
    if len({run[1:] for run in runs}) != 1:
        raise ValueError("Coverage changed across runs")
    _, full, total, extra = runs[0]
    times = [run[0] for run in runs]
    official = measure(corpus, resolvers)
    found = sum(int(official["by_kind"].get(k, "0/0").split("/")[0]) for k in _NAMES)
    return {
        "strict_only": measure(corpus, [strict]),
        "strict_and_word_names": official,
        "names_hidden": f"{found}/{total}",
        "all_alphanumerics_all_occurrences": f"{full}/{total}",
        "extra_nonspace_characters": extra,
        "mean_ms_per_document": [round(n, 3) for n in times],
        "overall_mean_ms": round(statistics.mean(times), 3),
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, help="Local TinyLens model folder")
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--refit", action="store_true", help="Print weights from sets A-C")
    choice.add_argument("--corpus", type=Path, help="Run the frozen resolver on invented data")
    cli.add_argument("--trials", type=int, default=3)
    if (args := cli.parse_args()).trials < 1:
        cli.error("--trials must be positive")
    resolver = CalibratedNameResolver(args.folder)
    if args.refit:
        print(json.dumps(_refit(resolver)))
    else:
        print(json.dumps(evaluate(_read(args.corpus), resolver, args.trials), indent=2))


if __name__ == "__main__":
    main()
