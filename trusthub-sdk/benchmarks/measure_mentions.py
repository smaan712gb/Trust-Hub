"""Measure the local mention resolver with the official scorer and a whole-name audit."""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.mentions import MentionResolver
from trusthub.vault.tokens import TOKEN


def covered_positions(vault, result, text):
    """Reconstruct covered character offsets using the values actually replaced."""
    raw, cursor = [], 0
    covered = bytearray(len(text))
    offset = 0
    for match in TOKEN.finditer(result):
        before = result[cursor : match.start()]
        value = vault.value_of(match.group())
        if value is None:
            raise ValueError("Unrecognized token")
        raw.extend((before, value))
        offset += len(before)
        covered[offset : offset + len(value)] = bytes([1]) * len(value)
        offset += len(value)
        cursor = match.end()
    raw.append(result[cursor:])
    if "".join(raw) != text:
        raise ValueError("The document failed to round-trip")
    return covered


def evaluate(model_dir: Path, docs: list[dict]) -> dict:
    resolvers = [PatternResolver(EVERYTHING, strict=True), MentionResolver(model_dir)]
    SemanticTokenizer(TokenVault(), resolvers).tokenize("An update from Margo Sorren.")
    official = measure(docs, resolvers)
    if official["stopped_by_an_error"]:
        raise RuntimeError("The official run skipped documents")

    # Keep the official run untouched. Use the same timer boundaries in the audit pass.
    elapsed = []
    total = hidden = letters = nonspace = 0
    for row in docs:
        text = row["text"]
        vault = TokenVault()
        start = time.perf_counter()
        result = SemanticTokenizer(vault, resolvers).tokenize(text)
        elapsed.append((time.perf_counter() - start) * 1000)
        visible = TOKEN.sub(" ", result)
        covered = covered_positions(vault, result, text)
        for item in row["sensitive"]:
            if item["kind"] not in ("PERSON", "ORG"):
                continue
            name = item["value"]
            if not name or name not in text:
                raise ValueError("A named label is missing from its document")
            total += 1
            hidden += name not in visible
            positions = [
                i
                for match in re.finditer(re.escape(name), text)
                for i in range(match.start(), match.end())
            ]
            letters += all(covered[i] for i in positions if text[i].isalnum())
            nonspace += all(covered[i] for i in positions if not text[i].isspace())

    counts = [official["by_kind"].get(k, "0/0") for k in ("PERSON", "ORG")]
    expected = [sum(int(pair.split("/")[i]) for pair in counts) for i in (0, 1)]
    if expected != [hidden, total]:
        raise RuntimeError("The two passes disagree on name coverage")
    return {
        "official": official,
        "audit": {
            "mean_ms": statistics.fmean(elapsed),
            "names": total,
            "hidden": hidden,
            "all_letters_and_digits": letters,
            "all_nonspace": nonspace,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    documents = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    print(json.dumps(evaluate(args.model_dir, documents), indent=2))
