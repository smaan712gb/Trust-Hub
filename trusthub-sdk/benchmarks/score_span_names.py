"""Calibrate on synthetic A–D or score a local name resolver. See span_names.md."""

from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from statistics import mean

import numpy as np
from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.span_names import _WORD, SpanNameResolver, WordFeatures
from trusthub.vault.tokens import TOKEN


def _read(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8").replace("<join>", ""))


def _labels(doc: dict, words: list[re.Match[str]]) -> np.ndarray:
    """Separate membership from boundaries: adjacent names need not be one name."""
    labels = np.zeros((len(words), 5), dtype=bool)
    for item in doc["sensitive"]:
        kind = item["kind"]
        if kind not in {"PERSON", "ORG"}:
            continue
        for match in re.finditer(re.escape(item["value"]), doc["text"]):
            indexes = [
                i for i, w in enumerate(words)
                if w.start() < match.end() and match.start() < w.end()
            ]
            labels[indexes, 0] = True
            labels[indexes, 1 if kind == "PERSON" else 2] = True
            labels[indexes[1:], 3] = True
            labels[indexes[:-1], 4] = True
    return labels


def _views(doc: dict) -> Iterator[dict]:
    """Include short fields and sentences, also negatives, without cutting a label."""
    yield doc
    text = doc["text"]
    labels = [
        (m.start(), m.end(), item)
        for item in doc["sensitive"]
        if item["kind"] in {"PERSON", "ORG"}
        for m in re.finditer(re.escape(item["value"]), text)
    ]
    start = 0
    for separator in re.finditer(r"[\r\n]+|(?<=[!?.;])\s+|\Z", text):
        end = separator.start()
        part = text[start:end]
        if (
            part != text
            and 1 <= len(_WORD.findall(part)) <= 18
            and not any(a < start < b or a < end < b for a, b, _ in labels)
        ):
            tags = [s for a, b, s in labels if start <= a and b <= end]
            yield {"text": part, "sensitive": tags}
            if part != part.lower():
                yield {
                    "text": part.lower(),
                    "sensitive": [dict(s, value=s["value"].lower()) for s in tags],
                }
        start = separator.end()


def fit(directory: Path, omit: str | None) -> None:
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPClassifier

    encoder = WordFeatures(directory)
    whole, augmented = [], []
    for letter in "abcd":
        if letter == omit:
            continue
        rows = _read(Path(__file__).parent / "corpus" / f"set_{letter}.json")
        for row in rows:
            for doc in _views(row):
                text = doc["text"]
                words = list(_WORD.finditer(text))
                if words:
                    pair = encoder(text, words), _labels(doc, words)
                    augmented.append(pair)
                    if doc is row:
                        whole.append(pair)

    # Keep two heads specialized for longer documents. The other two see more
    # short, sometimes uncased examples, including fields without names.
    heads = []
    for examples, passes, seeds in [(whole, 16, (13, 23)), (augmented, 10, (39, 97))]:
        xs, ys = zip(*examples, strict=True)
        x, y = np.vstack(xs), np.vstack(ys)
        for seed in seeds:
            classifier = MLPClassifier(
                hidden_layer_sizes=(64,),
                alpha=0.02,
                learning_rate_init=0.004,
                batch_size=256,
                random_state=seed,
                max_iter=passes,
                n_iter_no_change=passes,
                tol=0,
            )
            # Deliberately stop after a fixed number of passes, before fitting to convergence.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                classifier.fit(x, y)
            heads.append(classifier)
    np.savez(
        directory / "span-head.npz",
        w=np.stack([h.coefs_[0] for h in heads]),
        b=np.stack([h.intercepts_[0][None, :] for h in heads]),
        v=np.stack([h.coefs_[1] for h in heads]),
        c=np.stack([h.intercepts_[1][None, :] for h in heads]),
    )


def _mask(text: str, encoded: str, vault: TokenVault) -> bytearray:
    """Restore by position, never by searching for a possibly repeated part of a name."""
    bits = bytearray()
    source = []
    last = 0
    for match in TOKEN.finditer(encoded):
        prefix = encoded[last:match.start()]
        original = vault.value_of(match[0])
        source.extend((prefix, original or match[0]))
        bits.extend(bytes(len(prefix)))
        bits.extend(b"\1" * len(original) if original else bytes(len(match[0])))
        last = match.end()
    source.append(encoded[last:])
    bits.extend(bytes(len(encoded) - last))
    if "".join(source) != text:
        raise ValueError("A document did not round-trip")
    return bits


def score(directory: Path, data: list[dict]) -> dict:
    started = time.perf_counter()
    strict = PatternResolver(EVERYTHING, strict=True)
    resolvers = [strict, SpanNameResolver(directory)]
    setup = time.perf_counter() - started
    took = []
    total, full, exact = Counter(), Counter(), Counter()
    extra_letters = 0
    for doc in data:
        text = doc["text"]
        vault = TokenVault()
        start = time.perf_counter()
        encoded = SemanticTokenizer(vault, resolvers).tokenize(text)
        took.append((time.perf_counter() - start) * 1000)
        mask = _mask(text, encoded, vault)
        labelled = bytearray(len(text))
        for item in doc["sensitive"]:
            positions = [
                i for m in re.finditer(re.escape(item["value"]), text)
                for i in range(m.start(), m.end())
            ]
            for i in positions:
                labelled[i] = 1
            kind = item["kind"]
            if kind in {"PERSON", "ORG"}:
                total[kind] += 1
                letters = [i for i in positions if text[i].isalnum()]
                full[kind] += bool(letters) and all(mask[i] for i in letters)
                exact[kind] += bool(positions) and all(mask[i] for i in positions)
        extra_letters += sum(
            c.isalnum() and mask[i] and not labelled[i] for i, c in enumerate(text)
        )

    return {
        "official": measure(data, resolvers),
        "all_occurrences": {
            kind: {
                "total": count,
                "all_letters_and_digits_masked": full[kind],
                "all_characters_masked": exact[kind],
            } for kind, count in total.items()
        },
        "masked_unlabelled_letters_and_digits_including_strict": extra_letters,
        "setup_ms": round(setup * 1000, 2),
        "mean_ms": round(mean(took), 3),
        "mean_ms_including_setup": round((sum(took) + 1000 * setup) / len(data), 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fit", action="store_true")
    mode.add_argument("--score", type=Path, help="Labelled JSON, synthetic text only")
    parser.add_argument("--omit", choices=list("abcd"), help="Leave a set out of the fit")
    args = parser.parse_args()
    if args.fit:
        fit(args.models, args.omit)
    elif args.omit:
        parser.error("--omit only applies to --fit")
    else:
        print(json.dumps(score(args.models, _read(args.score)), indent=2))
