"""Measure strict patterns plus the local resolver, without a file of known names."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any

from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.context_names import ContextNameResolver
from trusthub.vault.tokens import TOKEN


def coverage(document: dict[str, Any], vault: TokenVault, tokenized: str) -> dict[str, int]:
    """Separate the repository metric from complete coverage of every occurrence."""
    text = document["text"]
    restored = TOKEN.sub(lambda m: vault.value_of(m[0]) or m[0], tokenized)
    if restored != text:
        raise ValueError("Round trip failed")

    def mask(match: re.Match[str]) -> str:
        source = vault.value_of(match[0])
        return match[0] if source is None else " " * len(source)

    visible = TOKEN.sub(mask, tokenized)
    hidden = [a != b and not a.isspace() for a, b in zip(text, visible, strict=True)]
    labelled = bytearray(len(text))
    names = alnum = complete = 0
    for entry in document["sensitive"]:
        spans = [m.span() for m in re.finditer(re.escape(entry["value"]), text)]
        if not spans:
            raise ValueError("Label absent from document")
        for a, b in spans:
            labelled[a:b] = b"\1" * (b - a)
        if entry["kind"] in ("PERSON", "ORG"):
            names += 1
            residual = "".join(visible[a:b] for a, b in spans)
            alnum += not any(c.isalnum() for c in residual)
            complete += not residual.strip()
    return {
        "names": names,
        "every_letter_and_digit": alnum,
        "every_nonspace_character": complete,
        "extra_nonspace_characters": sum(
            h and not y for h, y in zip(hidden, labelled, strict=True)
        ),
    }


def score(corpus: list[dict[str, Any]], model: ContextNameResolver) -> dict[str, Any]:
    resolvers = [PatternResolver(EVERYTHING, strict=True), model]
    SemanticTokenizer(TokenVault(), resolvers).tokenize("Call Mira Yew at Stillmill Goods.")
    # The repository reports median and maximum. Also time exactly the same region
    # three times to obtain arithmetic means. Verification stays outside the timer.
    runs = []
    checks = []
    for _ in range(3):
        elapsed = []
        totals: dict[str, int] = {}
        for doc in corpus:
            vault = TokenVault()
            started = time.perf_counter()
            text = SemanticTokenizer(vault, resolvers).tokenize(doc["text"])
            elapsed.append((time.perf_counter() - started) * 1000)
            for key, value in coverage(doc, vault, text).items():
                totals[key] = totals.get(key, 0) + value
        runs.append(
            {
                "mean_ms": round(statistics.mean(elapsed), 3),
                "p95_ms": round(sorted(elapsed)[math.ceil(len(elapsed) * 0.95) - 1], 3),
                "max_ms": round(max(elapsed), 3),
            }
        )
        checks.append(totals)
    if not all(c == checks[0] for c in checks):
        raise ValueError("Coverage varied across runs")
    return {"measure": measure(corpus, resolvers), "coverage": checks[0], "cpu": runs}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path, help="Directory containing both pinned local files")
    cli.add_argument("corpus", type=Path)
    args = cli.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    result = score(corpus, ContextNameResolver(args.model))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
