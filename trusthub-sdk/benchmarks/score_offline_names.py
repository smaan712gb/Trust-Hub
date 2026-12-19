"""Measure the opt-in resolver without a directory. The original scorer stays unchanged."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from sensitive_values import EVERYTHING, measure

from trusthub.vault import (
    PatternResolver,
    SemanticTokenizer,
    SensitivityResolver,
    TokenVault,
)
from trusthub.vault.offline_names import OfflineNameResolver
from trusthub.vault.tokens import TOKEN


def coverage(text: str, masked: str, vault: TokenVault) -> bytearray:
    """Map replacement tokens back to positions, including identical repeated names."""
    hidden = bytearray(len(text))
    previous = source = 0
    for token in TOKEN.finditer(masked):
        value = vault.value_of(token[0])
        if value is None:
            continue
        start = source + token.start() - previous
        source = start + len(value)
        assert text[start:source] == value
        hidden[start:source] = b"\1" * len(value)
        previous = token.end()
    assert TOKEN.sub(lambda m: vault.value_of(m[0]) or m[0], masked) == text
    return hidden


def complete_names(corpus: list[dict], resolvers: list[SensitivityResolver]) -> dict[str, str]:
    """Stricter side metric: require every alphanumeric character of every occurrence."""
    total: Counter[str] = Counter()
    complete: Counter[str] = Counter()
    for doc in corpus:
        text = doc["text"]
        vault = TokenVault()
        masked = SemanticTokenizer(vault, resolvers).tokenize(text)
        hidden = coverage(text, masked, vault)
        for item in doc["sensitive"]:
            kind = item["kind"]
            if kind not in ("PERSON", "ORG"):
                continue
            for match in re.finditer(re.escape(item["value"]), text):
                total[kind] += 1
                if all(hidden[i] or not text[i].isalnum() for i in range(*match.span())):
                    complete[kind] += 1
    return {k: f"{complete[k]}/{n}" for k, n in total.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    dataset = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    start = time.perf_counter()
    resolvers: list[SensitivityResolver] = [
        PatternResolver(EVERYTHING, strict=True),
        OfflineNameResolver(args.folder),
    ]
    loaded = time.perf_counter()
    result = measure(dataset, resolvers)
    elapsed = time.perf_counter() - loaded
    report = {
        "strict_and_offline_names": result,
        "load_ms": round(1000 * (loaded - start), 3),
        "mean_ms_including_scoring": round(1000 * elapsed / len(dataset), 3),
        "complete_name_occurrences": complete_names(dataset, resolvers),
    }
    output = json.dumps(report, indent=2)
    print(output)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
