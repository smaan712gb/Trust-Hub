"""Score local names on synthetic data with the repository's unchanged measure()."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.dialogue_names import DialogueNameResolver
from trusthub.vault.tokens import TOKEN


def covered_positions(source: str, result: str, vault: TokenVault) -> bytearray:
    """Mark original offsets that were replaced, even for repeated values."""
    covered = bytearray(len(source))
    cursor = previous = 0
    for m in TOKEN.finditer(result):
        cursor += m.start() - previous
        value = vault.value_of(m.group())
        if not value or not source.startswith(value, cursor):
            raise ValueError("Cannot align a replacement with its source.")
        covered[cursor : cursor + len(value)] = b"\x01" * len(value)
        cursor += len(value)
        previous = m.end()
    if cursor + len(result) - previous != len(source):
        raise ValueError("Wrong document length after restoration.")
    return covered


def supplement(corpus, resolvers):
    # Separate pass. The clock covers exactly the tokenizer's work. Source
    # alignment and all stricter scoring happen after stopping the clock.
    timings = []
    found = letters = nonspace = count = 0
    for doc in corpus:
        text = doc["text"]
        vault = TokenVault()
        start = time.perf_counter()
        masked = SemanticTokenizer(vault, resolvers).tokenize(text)
        timings.append(1000 * (time.perf_counter() - start))
        flags = covered_positions(text, masked, vault)
        visible = TOKEN.sub(" ", masked)
        for item in doc["sensitive"]:
            if item["kind"] not in {"PERSON", "ORG"}:
                continue
            value = item["value"]
            matches = list(re.finditer(re.escape(value), text))
            if not value or not matches:
                raise ValueError("Missing ground truth in synthetic example.")
            remaining = [text[i] for m in matches for i in range(*m.span()) if not flags[i]]
            count += 1
            found += value not in visible
            letters += not any(c.isalnum() for c in remaining)
            nonspace += not any(not c.isspace() for c in remaining)
    return {
        "names": count,
        "names_hidden": found,
        "names_hidden_percent": round(100 * found / count, 2) if count else None,
        "all_letters_and_digits": letters,
        "all_nonspace": nonspace,
        "mean_ms": round(statistics.mean(timings), 2),
        "median_ms": round(statistics.median(timings), 2),
        "max_ms": round(max(timings), 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True, help="Synthetic JSON only")
    parser.add_argument("--out", type=Path)
    options = parser.parse_args()
    corpus = json.loads(options.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    strict = PatternResolver(EVERYTHING, strict=True)
    local = DialogueNameResolver(options.models)
    resolvers = [strict, local]
    # A single untimed call; no customer or vendor list.
    SemanticTokenizer(TokenVault(), resolvers).tokenize("Please call Maria at Clear River Ltd.")
    scores = measure(corpus, resolvers)
    if scores["stopped_by_an_error"]:
        raise RuntimeError("A document failed. Do not report a partial score.")
    report = {"official": scores, "supplement": supplement(corpus, resolvers)}
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if options.out:
        options.out.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
