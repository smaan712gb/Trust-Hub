"""Train a name recognizer on invented examples and run the upstream measure()."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from sensitive_values import EVERYTHING, measure

from trusthub.vault.context_names import (
    _LABELS,
    ContextNameResolver,
    EnglishLexicon,
    _features,
    _parts,
    _predict,
)
from trusthub.vault.resolvers import PatternResolver
from trusthub.vault.tokenizer import SemanticTokenizer
from trusthub.vault.tokens import TOKEN, TokenVault


def load(root: Path, letters: str) -> list[dict]:
    documents = []
    for key in letters:
        data = (root / f"set_{key}.json").read_text(encoding="utf-8")
        documents.extend(json.loads(data.replace("<join>", "")))
    return documents


def ranges(document: dict):
    for item in document["sensitive"]:
        value = item["value"]
        if not value:
            continue
        start = 0
        while (pos := document["text"].find(value, start)) != -1:
            yield pos, pos + len(value), item["kind"]
            start = pos + len(value)


def fit(documents: list[dict], epochs: int = 7, *,
        lexicon: EnglishLexicon) -> ContextNameResolver:
    """Average structured-perceptron updates lazily so training costs scale with tokens."""
    examples = []
    ordinary = Counter()
    excluded = set()
    for index, doc in enumerate(documents):
        text = doc["text"]
        parts = _parts(text)
        labels = [0] * len(parts)
        private = set()
        for a, b, kind in ranges(doc):
            for i, p in enumerate(parts):
                if p.end() > a and p.start() < b:
                    private.add(i)
                    if kind in _LABELS[1:]:
                        labels[i] = _LABELS.index(kind)
        ordinary.update({
            p.group().casefold() for i, p in enumerate(parts)
            if i not in private and p.group()[0].isalpha()
        })
        excluded.update(parts[i].group().casefold() for i in private)
        examples.append((text, parts, labels))
        # Transcripts and fixed-width exports often lose the source capitalization.
        # Change the typography on a fixed subset, never the boundaries or labels.
        if (1 in labels or 2 in labels) and index % 4 in (0, 1):
            variant = text.lower() if index % 4 == 0 else text.upper()
            transformed = _parts(variant)
            if [m.span() for m in parts] == [m.span() for m in transformed]:
                examples.append((variant, transformed, labels))
    # Features can name common context words but never a training name or identifier.
    vocabulary = frozenset(w for w, n in ordinary.items() if n >= 2 and w not in excluded)
    batches = [(_features(t, p, vocabulary, lexicon), y) for t, p, y in examples]
    randomizer = random.Random(41)
    current = defaultdict(lambda: [0.0] * 3)
    totals = defaultdict(lambda: [0.0] * 3)
    step = 0

    def update(key: str, y: int, delta: float) -> None:
        current[key][y] += delta
        totals[key][y] += step * delta

    for _ in range(epochs):
        randomizer.shuffle(batches)
        for rows, expected in batches:
            predicted = _predict(rows, current, 0)
            gold_prev = guess_prev = 0
            for row, gold, guess in zip(rows, expected, predicted, strict=True):
                if gold != guess:
                    for key in row:
                        update(key, gold, 1)
                        update(key, guess, -1)
                if gold != guess or gold_prev != guess_prev:
                    update("prev:" + str(gold_prev), gold, 1)
                    update("prev:" + str(guess_prev), guess, -1)
                gold_prev, guess_prev = gold, guess
            step += 1
    if not step:
        raise ValueError("Empty training set")
    weights = {
        k: [round(x - y / step, 4) for x, y in zip(v, totals[k], strict=True)]
        for k, v in current.items()
    }
    return ContextNameResolver(vocabulary, weights, lexicon=lexicon)


def evaluate(documents, model, show=False):
    resolvers = [PatternResolver(EVERYTHING, strict=True), model]
    started = time.perf_counter()
    report = measure(documents, resolvers)
    report["wall_ms_per_doc"] = round((time.perf_counter() - started) * 1000 / len(documents), 3)
    complete = total = 0
    complete_by_kind = Counter()
    total_by_kind = Counter()
    extra_letters = 0
    # More demanding than the public metric: each letter of every name must be covered.
    for doc in documents:
        vault = TokenVault()
        masked = SemanticTokenizer(vault, resolvers).tokenize(doc["text"])
        pieces = []
        at = 0
        for match in TOKEN.finditer(masked):
            pieces.append(" " * (match.start() - at))
            pieces.append("*" * len(vault.value_of(match.group()) or ""))
            at = match.end()
        mask = "".join(pieces) + " " * (len(masked) - at)
        assert len(mask) == len(doc["text"])
        labelled = bytearray(len(mask))
        for a, b, kind in ranges(doc):
            labelled[a:b] = b"\x01" * (b - a)
            if kind not in _LABELS[1:]:
                continue
            total += 1
            total_by_kind[kind] += 1
            if all(mask[i] == "*" or not doc["text"][i].isalnum() for i in range(a, b)):
                complete += 1
                complete_by_kind[kind] += 1
            elif show:
                print("partial/miss", doc["id"], kind, doc["text"][a:b])
        extra_letters += sum(
            not labelled[i] and ch == "*" and doc["text"][i].isalnum()
            for i, ch in enumerate(mask)
        )
    report["full_name_occurrences"] = f"{complete}/{total}"
    report["full_names_by_kind"] = {
        k: f"{complete_by_kind[k]}/{v}" for k, v in total_by_kind.items()
    }
    report["unlabelled_alphanumerics_masked"] = extra_letters
    return report


def main(args=None, corpus_dir=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", default="abcd")
    parser.add_argument("--test", default="e")
    parser.add_argument("--wordnet", type=Path, required=True)
    parser.add_argument("--bias", type=float, nargs="+", default=[65.0])
    parser.add_argument("--holdout", type=Path, help="Optional separate labelled synthetic file")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--epochs", type=int, default=7)
    opts = parser.parse_args(args)
    if (not opts.train or not opts.test or set(opts.train) - set("abcd")
            or set(opts.test) - set("abcde") or set(opts.train) & set(opts.test)):
        parser.error("Use disjoint training/evaluation sets; E is for evaluation only")
    root = corpus_dir or Path(__file__).parent / "corpus"
    training = load(root, opts.train)
    started = time.perf_counter()
    model = fit(training, opts.epochs, lexicon=EnglishLexicon.load(opts.wordnet))
    print("train secs", round(time.perf_counter() - started, 2), "features", len(model.weights))
    if opts.holdout:
        documents = json.loads(opts.holdout.read_text(encoding="utf-8").replace("<join>", ""))
    else:
        documents = load(root, opts.test)
    for bias in opts.bias:
        model.bias = bias
        result = evaluate(documents, model, opts.show)
        print(json.dumps({"bias": bias, **result}))
    if opts.save:
        data = {"version": 1, "vocabulary": sorted(model.vocabulary),
                "bias": model.bias, "weights": model.weights}
        opts.save.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")),
                             encoding="utf-8")


if __name__ == "__main__":
    main()
