"""Train on the public synthetic documents and measure on a disjoint split."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

import pycrfsuite

from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault.cpu_names import _WORD, CpuNameResolver, _features, english_pipeline, vocabulary
from trusthub.vault.tokens import TOKEN

if __package__:
    from .sensitive_values import EVERYTHING, PatternResolver, measure
else:
    from sensitive_values import EVERYTHING, PatternResolver, measure

CORPUS = Path(__file__).parent / "corpus"
KINDS = {"PERSON", "ORG"}


def load(split):
    return json.loads((CORPUS / f"set_{split}.json").read_text(encoding="utf-8"))


def examples(docs, ranks, *, augment=False):
    nlp = english_pipeline()
    for index, doc in enumerate(docs):
        text = doc["text"]
        words = list(_WORD.finditer(text))
        tags = ["O"] * len(words)
        for item in sorted(doc["sensitive"], key=lambda x: -len(x["value"])):
            if item["kind"] not in KINDS:
                continue
            for match in re.finditer(r"(?<!\w)" + re.escape(item["value"]) + r"(?!\w)", text):
                span = [
                    i
                    for i, token in enumerate(words)
                    if token.end() > match.start() and token.start() < match.end()
                ]
                if not span or any(tags[i] != "O" for i in span):
                    continue
                for j, i in enumerate(span):
                    tags[i] = ("B-" if j == 0 else "I-") + item["kind"]
        yield list(_features(text, words, ranks, nlp)), tags
        # Include case variants of a subset of the training documents only.
        # Transform the document after labelling to avoid accidental matches.
        if augment and index % 4 in (0, 1):
            variant = text.lower() if index % 4 == 0 else text.upper()
            if variant != text:
                variant_words = list(_WORD.finditer(variant))
                if [w.span() for w in variant_words] == [w.span() for w in words]:
                    yield list(_features(variant, variant_words, ranks, nlp)), tags


def train(docs):
    trainer = pycrfsuite.Trainer(verbose=False)
    for features, labels in examples(docs, vocabulary(), augment=True):
        trainer.append(features, labels)
    trainer.set_params(
        {"c1": 0.05, "c2": 0.1, "max_iterations": 80, "feature.possible_transitions": True}
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "names.crfsuite"
        trainer.train(str(path))
        return path.read_bytes()


def coverage(docs, resolvers):
    """Count a name only when every occurrence is covered in full."""
    count = Counter()
    for doc in docs:
        vault = TokenVault()
        encoded = SemanticTokenizer(vault, resolvers).tokenize(doc["text"])
        masked = TOKEN.sub(
            lambda m, v=vault: " " * len(v.value_of(m.group()) or m.group()), encoded
        )
        for item in doc["sensitive"]:
            if item["kind"] not in KINDS:
                continue
            matches = list(re.finditer(re.escape(item["value"]), doc["text"]))
            if matches and all(not masked[m.start() : m.end()].strip() for m in matches):
                count[item["kind"]] += 1
    return dict(count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--split", choices=("d", "e"))
    group.add_argument(
        "--corpus",
        type=Path,
        help="Evaluate a separate synthetic JSON corpus after training on A-D",
    )
    args = parser.parse_args()
    splits = "abc" if args.split == "d" else "abcd"
    model = train([doc for s in splits for doc in load(s)])
    resolver = CpuNameResolver(model)
    docs = load(args.split) if args.split else json.loads(args.corpus.read_text(encoding="utf-8"))
    resolvers = [PatternResolver(EVERYTHING, strict=True), resolver]
    started = time.perf_counter()
    report = measure(docs, resolvers)
    report["mean_ms_including_scoring"] = round(
        1000 * (time.perf_counter() - started) / len(docs), 3
    )
    report["model_bytes"] = len(model)
    report["names_hidden_in_full"] = coverage(docs, resolvers)
    report["training_sets"] = splits
    report["evaluation_set"] = args.split or "external"
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
