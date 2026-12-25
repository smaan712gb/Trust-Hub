"""Supplement fool_the_detector.py with paired coverage on the same invented documents."""

import argparse
import json
from pathlib import Path

from fool_the_detector import ATTACKS
from sensitive_values import measure

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.record_resolver import RecordResolver
from trusthub.vault.tokens import TOKEN


def covered(text, clean, vault):
    """Identify source characters that came back from a token. Check exact restoration."""
    mask = bytearray(len(text))
    position = previous = 0
    for match in TOKEN.finditer(clean):
        raw = vault.value_of(match.group())
        if raw is not None:
            position += match.start() - previous
            end = position + len(raw)
            assert text[position:end] == raw
            mask[position:end] = b"\1" * len(raw)
            position, previous = end, match.end()
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), clean) == text
    return mask


def audit(documents, variant, resolvers):
    hidden, complete = set(), set()
    extra_values = extra_characters = 0
    for i, document in enumerate(documents):
        text = variant.format(text=document["text"])
        vault = TokenVault()
        clean = SemanticTokenizer(vault, resolvers).tokenize(text)
        visible = TOKEN.sub(" ", clean)
        mask = covered(text, clean, vault)
        expected = bytearray(len(text))
        values = [item["value"] for item in document["sensitive"]]
        for j, value in enumerate(values):
            if value not in visible:
                hidden.add((i, j))
            start = text.find(value)
            assert start >= 0 and value
            whole = True
            while start >= 0:
                for k in range(start, start + len(value)):
                    expected[k] = 1
                    if not mask[k] and not text[k].isspace():
                        whole = False
                start = text.find(value, start + 1)
            if whole:
                complete.add((i, j))
        extra_values += sum(
            not any(raw in label or label in raw for label in values)
            for _, raw in vault.known_values()
        )
        extra_characters += sum(
            bool(mask[k] and not expected[k] and not ch.isspace()) for k, ch in enumerate(text)
        )
    return hidden, complete, extra_values, extra_characters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--documents", type=int, default=40)
    parser.add_argument("--all-clean", action="store_true", help="Also score unmodified corpus")
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    selected = [d for d in corpus if d["sensitive"]]
    if not selected or args.documents < 1:
        parser.error("Need at least one labelled document")
    selected = selected[:: max(1, len(selected) // args.documents)][: args.documents]
    resolvers = [PatternResolver(), RecordResolver(args.model_dir)]
    if args.all_clean:
        print(json.dumps(measure(corpus, resolvers)), flush=True)
    print(len(selected), "documents,", sum(len(d["sensitive"]) for d in selected), "values")
    print("variant | hidden | kept | complete | kept complete | extra values | extra characters")
    baseline = audit(selected, ATTACKS["none"], resolvers)
    for name, variant in ATTACKS.items():
        result = baseline if name == "none" else audit(selected, variant, resolvers)
        hidden, complete, values, characters = result
        print(
            name,
            len(hidden),
            len(hidden & baseline[0]),
            len(complete),
            len(complete & baseline[1]),
            values,
            characters,
            sep=" | ",
            flush=True,
        )


if __name__ == "__main__":
    main()
