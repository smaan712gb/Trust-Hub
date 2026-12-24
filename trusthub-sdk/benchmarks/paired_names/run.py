"""Official scores and additional CPU time and coverage checks on fictional documents."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.tokens import TOKEN

from ..sensitive_values import EVERYTHING, measure
from .resolver import PairedNameResolver


def details(corpus, resolvers):
    """Time the entire tokenize call, then examine all occurrences outside the timer."""
    took = []
    all_chars = all_alnum = total = outside = 0
    for doc in corpus:
        vault = TokenVault()
        start = time.perf_counter_ns()
        out = SemanticTokenizer(vault, resolvers).tokenize(doc["text"])
        took.append((time.perf_counter_ns() - start) / 1e6)
        raw = doc["text"]
        labels = bytearray(len(raw))
        covered = bytearray(len(raw))
        i = j = 0
        for match in TOKEN.finditer(out):
            visible = out[j : match.start()]
            value = vault.value_of(match.group())
            assert value is not None
            assert raw.startswith(visible + value, i)
            i += len(visible)
            covered[i : i + len(value)] = b"\x01" * len(value)
            i += len(value)
            j = match.end()
        assert raw[i:] == out[j:]
        for item in doc["sensitive"]:
            value = item["value"]
            occurrences = list(re.finditer(re.escape(value), raw))
            assert occurrences
            positions = [q for m in occurrences for q in range(*m.span())]
            for q in positions:
                labels[q] = 1
            if item["kind"] in {"PERSON", "ORG"}:
                total += 1
                all_chars += all(covered[q] or raw[q].isspace() for q in positions)
                all_alnum += all(covered[q] or not raw[q].isalnum() for q in positions)
        outside += sum(
            bool(covered[i] and not labels[i] and not c.isspace()) for i, c in enumerate(raw)
        )
    return {
        "mean_ms": round(statistics.mean(took), 3),
        "p95_ms": round(sorted(took)[(95 * len(took) - 1) // 100], 3),
        "fully_hidden_alphanumeric": f"{all_alnum}/{total}",
        "fully_hidden_nonspace": f"{all_chars}/{total}",
        "extra_nonspace_characters": outside,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--corpus", type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled for round trips")
    base = PatternResolver(EVERYTHING, strict=True)
    pair = PairedNameResolver(args.models, threads=args.threads)
    resolvers = [base, pair]
    SemanticTokenizer(TokenVault(), resolvers).tokenize("Hello Sima Loring at Alpenglow Cabinets.")
    result = {
        "threads": args.threads,
        "official": measure(corpus, resolvers),
        "audit": details(corpus, resolvers),
        "strict_only": measure(corpus, [base]),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
