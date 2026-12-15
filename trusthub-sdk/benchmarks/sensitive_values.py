"""How many sensitive values does Trust Vault hide, and how often does it hide too much?

Reads a labelled corpus: ``[{"id", "domain", "text", "sensitive": [{"value", "kind"}]}]``.
Only synthetic data should ever be in it. These set-ups are measured:

    patterns   built-in patterns alone
    + names    patterns, plus the names the organization already has on file
               (the corpus's own PERSON and ORG values stand in for its customer list)
    strict     the same, also hiding every long number, code, amount and full date
    + model    strict patterns, no names on file, plus a language model on this computer
               (--local-model NAME, through Ollama)
    baselines  open-source detectors for comparison, alone and with strict patterns
               (--baseline presidio spacy:en_core_web_lg, see baselines.py)

    python benchmarks/sensitive_values.py corpus.json --out sensitive_values.json
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from trusthub.exceptions import VaultResolverError
from trusthub.vault import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    KnownValuesResolver,
    LocalModelResolver,
    PatternResolver,
    SemanticTokenizer,
    TokenVault,
)
from trusthub.vault.tokens import TOKEN


EVERYTHING = DEFAULT_PATTERNS + AMOUNT_PATTERNS


def measure(corpus: list[dict], resolvers, show: int = 0) -> dict:
    found, total = Counter(), Counter()
    by_domain = defaultdict(lambda: [0, 0])
    false_hits, clean_documents, perfect, took, shown = Counter(), 0, 0, [], 0
    altered_clean = refused = 0
    for document in corpus:
        vault = TokenVault()
        started = time.perf_counter()
        try:
            text = SemanticTokenizer(vault, resolvers).tokenize(document["text"])
        except VaultResolverError:
            refused += 1  # nothing would have been sent, so nothing leaked, but no work got done
            text = None
        if text is None:
            continue
        took.append((time.perf_counter() - started) * 1000)
        assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), text) == document["text"]
        visible = TOKEN.sub(" ", text)
        missed = 0
        for item in document["sensitive"]:
            total[item["kind"]] += 1
            by_domain[document["domain"]][1] += 1
            if item["value"] in visible:
                missed += 1
                if shown < show:
                    shown += 1
                    print("MISSED", document["id"], item)
            else:
                found[item["kind"]] += 1
                by_domain[document["domain"]][0] += 1
        perfect += missed == 0
        labelled = [item["value"] for item in document["sensitive"]]
        extra = [(k, v) for k, v in vault.known_values()
                 if not any(v in label or label in v for label in labelled)]
        false_hits.update(k for k, _ in extra)
        if not labelled:
            clean_documents += 1
            altered_clean += bool(extra)
        for kind, value in extra if show else []:
            print("EXTRA", document["id"], kind, repr(value))
    return {
        "documents": len(corpus), "stopped_by_an_error": refused, "sensitive_values": total.total(), "hidden": found.total(),
        "hidden_percent": round(100 * found.total() / total.total(), 1),
        "documents_with_nothing_missed": perfect,
        "names_hidden": f"{found['PERSON'] + found['ORG']}/{total['PERSON'] + total['ORG']}",
        "by_kind": {k: f"{found[k]}/{n}" for k, n in total.most_common()},
        "by_domain": {k: f"{a}/{b}" for k, (a, b) in by_domain.items()},
        "hidden_needlessly": false_hits.total(), "hidden_needlessly_by_kind": dict(false_hits),
        "documents_without_sensitive_values": clean_documents,
        "of_those_changed_needlessly": altered_clean,
        "mean_ms": round(statistics.mean(took), 2),
        "median_ms": round(statistics.median(took), 2), "slowest_ms": round(max(took), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--show", type=int, default=0, help="print this many misses")
    parser.add_argument("--local-model", nargs="*", default=[], help="Ollama model names")
    parser.add_argument("--baseline", nargs="*", default=[],
                        help="presidio, presidio-org or spacy:MODEL (optional, see baselines.py)")
    options = parser.parse_args()
    # Invented keys are stored in two halves, so secret scanners do not report them
    corpus = json.loads(options.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    names = defaultdict(set)
    for document in corpus:
        for item in document["sensitive"]:
            if item["kind"] in ("PERSON", "ORG"):
                names[item["kind"]].add(item["value"])
    result = {
        "date": time.strftime("%Y-%m-%d"),
        "patterns": measure(corpus, [PatternResolver()]),
        "patterns_and_names_on_file": measure(
            corpus, [PatternResolver(), KnownValuesResolver(names)]),
        "strict_and_names_on_file": measure(
            corpus, [PatternResolver(EVERYTHING, strict=True), KnownValuesResolver(names)], options.show),
    }
    if options.baseline:
        from baselines import baseline, versions

        result["machine"] = {"cpu": platform.processor(), "system": platform.platform(),
                             "python": platform.python_version(), **versions()}
    for name in options.baseline:
        resolver = baseline(name)
        label = name.replace(":", "_")
        result[f"{label}_alone"] = measure(corpus, [resolver])
        result[f"strict_and_{label}"] = measure(
            corpus, [PatternResolver(EVERYTHING, strict=True), resolver], options.show)
    for model in options.local_model:
        result[f"strict_and_local_model_{model}"] = measure(
            corpus, [PatternResolver(EVERYTHING, strict=True), LocalModelResolver(model)], options.show)
    print(json.dumps(result, indent=1))
    if options.out:
        options.out.write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
