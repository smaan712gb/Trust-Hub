"""Score an offline record-name resolver on a labelled, invented corpus.

Once, save the MIT-licensed English log probabilities from explosion/spacy-lookups-data
to en_lexeme_prob.json (commit 180c5da7bead0535aee0b493910f8520bac7d966,
path spacy_lookups_data/data/en_lexeme_prob.json). No model or network is used here.
From trusthub-sdk with the SDK installed:

    python benchmarks/record_names.py benchmarks/corpus/set_a.json \\
        --frequencies /path/to/en_lexeme_prob.json

Compare strict patterns alone and strict patterns plus the new resolver. Both use
sensitive_values.measure unchanged. The additional pass times the same operation
as measure and checks every alphanumeric character of every name occurrence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver, SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault.record_names import RecordNameResolver
from trusthub.vault.tokens import TOKEN

_FREQUENCIES_SHA256 = "3760c83a27e340415fc65c5d0b48fcd1c2e963f76a1a81cffadb518004b1cd4f"
_Corpus = list[dict[str, Any]]
_run: Callable[[_Corpus, Sequence[SensitivityResolver]], dict[str, Any]] = measure


def _covered(original: str, masked: str, vault: TokenVault) -> bytearray:
    """Align tokens with the original offsets without logging any document values."""
    covered = bytearray(len(original))
    pos = previous = 0
    for match in TOKEN.finditer(masked):
        pos += match.start() - previous
        value = vault.value_of(match.group())
        if not value or not original.startswith(value, pos):
            raise ValueError("Token did not align with the source text")
        covered[pos : pos + len(value)] = b"\x01" * len(value)
        pos += len(value)
        previous = match.end()
    return covered


def _fully_hidden(text: str, value: str, covered: bytearray) -> bool:
    start = text.find(value)
    if not value or start < 0:
        return False
    while start >= 0:
        if any(c.isalnum() and not covered[start + i] for i, c in enumerate(value)):
            return False
        start = text.find(value, start + 1)
    return True


def _audit(corpus: _Corpus, resolvers: Sequence[SensitivityResolver]) -> dict[str, Any]:
    total: Counter[str] = Counter()
    hidden: Counter[str] = Counter()
    times = []
    for document in corpus:
        vault = TokenVault()
        text = document["text"]
        start = time.perf_counter()
        masked = SemanticTokenizer(vault, resolvers).tokenize(text)
        times.append((time.perf_counter() - start) * 1000)
        covered = _covered(text, masked, vault)
        for item in document["sensitive"]:
            kind = item["kind"]
            if kind in {"PERSON", "ORG"}:
                total[kind] += 1
                if _fully_hidden(text, item["value"], covered):
                    hidden[kind] += 1
    return {
        "full_names": {k: f"{hidden[k]}/{n}" for k, n in total.items()},
        "mean_ms": round(statistics.mean(times), 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Score an offline record-name resolver")
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--frequencies", type=Path, required=True)
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    if not corpus:
        parser.error("The corpus must contain at least one document")

    started = time.perf_counter()
    raw = args.frequencies.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _FREQUENCIES_SHA256:
        parser.error("Expected the pinned en_lexeme_prob.json (see this script's docstring)")
    names = RecordNameResolver(json.loads(raw))
    del raw
    load_ms = (time.perf_counter() - started) * 1000

    strict = PatternResolver(EVERYTHING, strict=True)
    combined: list[SensitivityResolver] = [strict, names]
    result = {
        "one_time_load_ms": round(load_ms, 2),
        "strict_only": _run(corpus, [strict]),
        "strict_and_record_names": _run(corpus, combined),
        "additional_check": _audit(corpus, combined),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
