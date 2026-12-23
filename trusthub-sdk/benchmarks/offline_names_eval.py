"""Prepare, reproduce or measure the opt-in local name resolver on invented documents."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault._name_features import WORD
from trusthub.vault._name_models import MODELS, verified_bytes
from trusthub.vault.offline_names import OfflineNameResolver
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokens import TOKEN

_NAMES = ("PERSON", "ORG")


def fetch(root: Path) -> None:
    """Explicit, one-time online preparation. This command never reads a corpus."""
    for model in MODELS:
        for file, digest in (
            ("tokenizer.json", model.tokenizer_sha256),
            (model.file, model.sha256),
        ):
            path = root / model.slug / file
            if path.exists():
                verified_bytes(path, digest)
                continue
            url = f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{file}"
            with urllib.request.urlopen(url, timeout=120) as response:
                data = response.read(140_000_000)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Could not verify {model.slug}/{file}")
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as stream:
                stream.write(data)
            print(f"Verified {model.slug}/{file}")


def corpus(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8").replace("<join>", ""))


def positions(text: str, value: str) -> list[int]:
    """All non-space character positions, including repeated occurrences."""
    if not value or value not in text:
        raise ValueError("Label must occur in the text")
    result = []
    start = text.index(value)
    while start >= 0:
        result.extend(i for i in range(start, start + len(value)) if not text[i].isspace())
        start = text.find(value, start + 1)
    return result


def fit(resolver: OfflineNameResolver) -> np.ndarray:
    """Fit the 36 scalar coefficients on practice sets A-C only. Never changes a file."""
    rows, targets = [], []
    for letter in "abc":
        for doc in corpus(Path(__file__).parent / "corpus" / f"set_{letter}.json"):
            text = doc["text"]
            words = list(WORD.finditer(text))
            if not words:
                continue
            positive = set()
            for item in doc["sensitive"]:
                if item["kind"] in _NAMES:
                    positive.update(positions(text, item["value"]))
            rows.append(resolver._features(text, words)[0])
            targets.extend(bool(positive.intersection(range(*w.span()))) for w in words)
    x, y = np.vstack(rows), np.asarray(targets, dtype=float)
    # Newton steps, L2 penalty on all terms except the intercept.
    penalty = 4.0 * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    weights = np.zeros(x.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-(x @ weights)))
        gradient = x.T @ (p - y) + penalty @ weights
        hessian = x.T @ ((p * (1 - p))[:, None] * x) + penalty
        step = np.linalg.solve(hessian, gradient)
        weights -= step
        if np.abs(step).max() < 1e-7:
            return weights
    raise ValueError("Calibration did not converge")


def _mask(text: str, resolvers: list[SensitivityResolver]) -> bytearray:
    vault = TokenVault()
    redacted = SemanticTokenizer(vault, resolvers).tokenize_text(text)
    mask = bytearray()
    last = 0
    for token in TOKEN.finditer(redacted):
        value = vault.value_of(token.group())
        if value is None:
            raise ValueError("Unknown token in evaluation")
        mask.extend(bytes(token.start() - last))
        mask.extend(b"\1" * len(value))
        last = token.end()
    mask.extend(bytes(len(redacted) - last))
    if TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), redacted) != text:
        raise ValueError("Could not reconstruct input")
    return mask


def audit(docs: list[dict], resolvers: list[SensitivityResolver]) -> dict:
    """A separate pass. A single unmasked letter or punctuation mark loses full credit."""
    covered, alnum, total = Counter(), Counter(), Counter()
    outside = 0
    for doc in docs:
        text = doc["text"]
        mask = _mask(text, resolvers)
        labelled = set()
        for item in doc["sensitive"]:
            offsets = positions(text, item["value"])
            labelled.update(offsets)
            kind = item["kind"]
            if kind in _NAMES:
                total[kind] += 1
                covered[kind] += int(all(mask[i] for i in offsets))
                alnum[kind] += int(all(mask[i] for i in offsets if text[i].isalnum()))
        outside += sum(
            1
            for i, hidden in enumerate(mask)
            if hidden and i not in labelled and not text[i].isspace()
        )
    return {
        "fully_hidden": {k: f"{covered[k]}/{total[k]}" for k in _NAMES},
        "letters_and_digits_hidden": {k: f"{alnum[k]}/{total[k]}" for k in _NAMES},
        "unlabelled_characters_hidden": outside,
    }


def run(docs: list[dict], resolvers: list[SensitivityResolver], repeats: int) -> dict:
    SemanticTokenizer(TokenVault(), resolvers).tokenize("A warm-up call from Reva Pellion.")
    means = []
    previous = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = measure(docs, resolvers)
        means.append(round(1000 * (time.perf_counter() - start) / len(docs), 3))
        if result["stopped_by_an_error"]:
            raise RuntimeError("At least one document failed. Do not report partial results.")
        counts = {key: value for key, value in result.items() if not key.endswith("_ms")}
        if previous is not None and counts != previous:
            raise RuntimeError("Scores changed between runs")
        previous = counts
    pairs = [result["by_kind"].get(kind, "0/0").split("/") for kind in _NAMES]
    hits, total = (sum(map(int, items)) for items in zip(*pairs, strict=True))
    return {
        "sensitive_values": result,
        "combined_names": f"{hits}/{total}",
        "mean_ms_including_scoring_per_run": means,
        "separate_audit": audit(docs, resolvers),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--fetch", action="store_true", help="Download six pinned files, then exit")
    action.add_argument("--fit", action="store_true", help="Reproduce the calibration on A-C")
    action.add_argument("--corpus", type=Path, help="Path to a labelled synthetic corpus")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.fetch:
        fetch(args.models)
        return

    start = time.perf_counter()
    resolver = OfflineNameResolver(args.models)
    load_ms = round(1000 * (time.perf_counter() - start), 2)
    if args.fit:
        print(json.dumps(fit(resolver).round(6).tolist()))
        return
    docs = corpus(args.corpus)
    if not docs:
        parser.error("Empty corpus")
    strict = PatternResolver(EVERYTHING, strict=True)
    print(
        json.dumps(
            {
                "model_load_ms": load_ms,
                "strict_patterns": run(docs, [strict], args.repeats),
                "strict_with_offline_names": run(docs, [strict, resolver], args.repeats),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
