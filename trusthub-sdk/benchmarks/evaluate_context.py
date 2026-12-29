"""Run the existing synthetic benchmarks with the local context resolver.

Run from the SDK root in an environment with the optional inference packages.
The standard suite uses the same four practice sets in letter order.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fool_the_detector
from span_lattice import PatternResolver, compare, read_set

from trusthub.vault.span_lattice.context import ContextResolver


def standard(resolver):
    """Substitute only the constructor needed by the existing CLI entry point."""
    docs = [doc for letter in "abcd" for doc in read_set(letter)]
    with TemporaryDirectory() as temporary:
        source = Path(temporary) / "practice.json"
        source.write_text(json.dumps(docs), encoding="utf-8")
        argv = ["fool_the_detector.py", str(source), "--local-model", resolver.name]

        def local(name):
            if name != resolver.name:
                raise ValueError("Unexpected resolver")
            return resolver

        with (
            patch.object(fool_the_detector, "LocalModelResolver", local),
            patch.object(sys, "argv", argv),
        ):
            fool_the_detector.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("tagger", type=Path)
    parser.add_argument("--suite", choices=["standard", "paired"], default="paired")
    args = parser.parse_args()
    resolver = ContextResolver(args.encoder, args.tagger)
    if args.suite == "standard":
        standard(resolver)
    else:
        print(json.dumps(compare(read_set("d"), [PatternResolver(), resolver]), indent=2))


if __name__ == "__main__":
    main()
