"""Measure an offline name resolver on invented documents with the published scorer.

Run from the SDK directory. Load models once, then score whole documents individually.
This tool prints aggregate numbers only and never passes labels to a detector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from name_coverage import coverage, marked
from sensitive_values import EVERYTHING, measure
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.layout_names import MODEL_REVISION, LayoutNameResolver
from trusthub.vault.resolvers import SensitivityResolver


def audit(data: list[dict[str, Any]], resolvers: list[SensitivityResolver]) -> dict[str, Any]:
    """Time the same span as measure(), and separately examine every replacement."""
    counts: Counter[str] = Counter()
    elapsed: list[float] = []
    process: list[float] = []
    for doc in data:
        text = doc["text"]
        vault = TokenVault()
        before = time.process_time_ns()
        start = time.perf_counter_ns()
        safe = SemanticTokenizer(vault, resolvers).tokenize(text)
        elapsed.append((time.perf_counter_ns() - start) / 1_000_000)
        process.append((time.process_time_ns() - before) / 1_000_000)
        counts.update(coverage(text, doc["sensitive"], marked(text, safe, vault)))
    return {
        "complete_spans": dict(counts),
        "mean_ms": statistics.mean(elapsed),
        "process_mean_ms": statistics.mean(process),
        "median_ms": statistics.median(elapsed),
        "p95_ms": sorted(elapsed)[math.ceil(0.95 * len(elapsed)) - 1],
        "max_ms": max(elapsed),
    }


def names(scored: dict[str, Any]) -> dict[str, int | float]:
    found = count = 0
    for kind in ("PERSON", "ORG"):
        num, den = scored["by_kind"].get(kind, "0/0").split("/")
        found += int(num)
        count += int(den)
    if count == 0 or scored["stopped_by_an_error"]:
        raise ValueError("No names in the corpus or the resolver refused a document")
    return {"found": found, "total": count, "recall": found / count}


def evaluate(raw: bytes, detector: LayoutNameResolver, passes: int) -> dict[str, Any]:
    corpus = json.loads(raw.decode("utf-8").replace("<join>", ""))
    if not isinstance(corpus, list) or not corpus:
        raise ValueError("An invented, labeled document list is required")
    base = PatternResolver(EVERYTHING, strict=True)
    strict = measure(corpus, [base])
    resolvers: list[SensitivityResolver] = [base, detector]
    # Fixed warm-up input, with no measured labels, before the first scoring pass.
    SemanticTokenizer(TokenVault(), resolvers).tokenize("Contact Irinna Malkor at Olivane Tools.")
    scored = measure(corpus, resolvers)
    summary = names(scored)
    trials = [audit(corpus, resolvers) for _ in range(passes)]
    full = trials[0]["complete_spans"]
    if any(t["complete_spans"] != full for t in trials) or full["labels"] != summary["total"]:
        raise ValueError("Inconsistent coverage across runs")
    return {
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "strict_only": strict,
        "strict_with_layout_names": scored,
        "official_names": summary,
        "complete_spans": full,
        "warm_trials": [
            {k: v for k, v in trial.items() if k != "complete_spans"} for trial in trials
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--passes", type=int, default=3)
    args = parser.parse_args()
    if args.passes < 1:
        parser.error("--passes must be positive")
    start = time.perf_counter_ns()
    detector = LayoutNameResolver(args.model_dir, threads=args.threads)
    loaded = (time.perf_counter_ns() - start) / 1_000_000
    result = evaluate(args.corpus.read_bytes(), detector, args.passes)
    result.update(
        revision=MODEL_REVISION,
        load_ms=loaded,
        threads=args.threads,
        provider="CPUExecutionProvider",
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
