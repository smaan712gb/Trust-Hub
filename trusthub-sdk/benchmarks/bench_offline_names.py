"""Measure offline name detection with the project's sensitive_values.py scorer.

Run on invented documents only. See docs/offline-names.md for setup and commands.
"""

import argparse
import json
import time
from pathlib import Path

from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver
from trusthub.vault.offline_names import OfflineNameResolver


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    corpus = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    names = OfflineNameResolver(args.model_dir, threads=args.threads)
    names.find("Call Iona Marchen at Blueberry Whistle Ltd.")  # One untimed warm-up.
    resolvers = [PatternResolver(EVERYTHING, strict=True), names]

    start = time.perf_counter()
    report = measure(corpus, resolvers)
    elapsed = time.perf_counter() - start
    # This also counts the scorer's restoration checks and comparisons.
    report["mean_ms_including_checks"] = round(elapsed * 1000 / len(corpus), 2)
    report["cpu_threads"] = args.threads
    counts = [report["by_kind"].get(kind, "0/0").split("/") for kind in ("PERSON", "ORG")]
    found, total = (sum(int(n) for n in column) for column in zip(*counts, strict=True))
    report["names_hidden"] = f"{found}/{total}"
    print(json.dumps(report, indent=2))
    if report["stopped_by_an_error"]:
        raise SystemExit("At least one document was refused")


if __name__ == "__main__":
    main()
