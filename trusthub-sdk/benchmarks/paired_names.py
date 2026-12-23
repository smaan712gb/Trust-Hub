"""Offline issue #9 measurement. Use invented documents and a local model directory."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.paired_names import PairedNameResolver
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokens import TOKEN


def _coverage(text: str, masked: str, vault: TokenVault) -> bytearray:
    """Follow output tokens back to input offsets, preserving duplicate occurrences."""
    coverage = bytearray(len(text))
    last = offset = 0
    for match in TOKEN.finditer(masked):
        offset += match.start() - last
        value = vault.value_of(match[0])
        if value is None:
            offset += len(match[0])
        else:
            if not text.startswith(value, offset):
                raise ValueError("Masked text did not round-trip")
            coverage[offset : offset + len(value)] = b"\x01" * len(value)
            offset += len(value)
        last = match.end()
    if TOKEN.sub(lambda m: vault.value_of(m[0]) or m[0], masked) != text:
        raise ValueError("Masked text did not round-trip")
    return coverage


def _extra_metrics(
    corpus: list[dict[str, Any]], resolvers: list[SensitivityResolver]
) -> dict[str, int | float]:
    """Separate pass. Time only the same operation as sensitive_values.measure."""
    elapsed = []
    whole = alphanumeric = names = outside = 0
    for doc in corpus:
        text = doc["text"]
        vault = TokenVault()
        start = time.perf_counter()
        masked = SemanticTokenizer(vault, resolvers).tokenize(text)
        elapsed.append((time.perf_counter() - start) * 1000)
        coverage = _coverage(text, masked, vault)
        annotated = bytearray(len(text))
        for item in doc["sensitive"]:
            matches = list(re.finditer(re.escape(item["value"]), text))
            for m in matches:
                annotated[m.start() : m.end()] = b"\x01" * len(m[0])
            if item["kind"] not in {"PERSON", "ORG"}:
                continue
            names += 1
            exposed = [
                text[i] for m in matches for i in range(m.start(), m.end()) if not coverage[i]
            ]
            if matches and not any(c.isalnum() for c in exposed):
                alphanumeric += 1
            if matches and all(c.isspace() for c in exposed):
                whole += 1
        outside += sum(
            bool(coverage[i] and not annotated[i] and not c.isspace()) for i, c in enumerate(text)
        )
    return {
        "mean_ms": round(statistics.mean(elapsed), 3),
        "all_letters_and_digits_hidden": alphanumeric,
        "fully_hidden_names": whole,
        "hidden_nonspace_characters_outside_labels": outside,
        "labelled_names": names,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--models", required=True, type=Path)
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    finder = PairedNameResolver(args.models)
    strict = PatternResolver(EVERYTHING, strict=True)
    resolvers: list[SensitivityResolver] = [strict, finder]
    # One unmeasured warm-up. Neither the labels nor a name list go to the resolver.
    SemanticTokenizer(TokenVault(), resolvers).tokenize("Hello from Emery Winterby.")
    result = measure(corpus, resolvers)
    if result["stopped_by_an_error"]:
        raise RuntimeError("At least one document was refused")
    print(
        json.dumps(
            {
                "strict_and_paired": result,
                "strict_only": measure(corpus, [strict]),
                "additional_checks": _extra_metrics(corpus, resolvers),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
