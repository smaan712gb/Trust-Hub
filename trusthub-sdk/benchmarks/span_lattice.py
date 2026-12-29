"""Evaluate the opt-in resolver on the repository's synthetic practice records."""

from __future__ import annotations

import json
from pathlib import Path

from fool_the_detector import ATTACKS
from sensitive_values import measure

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.span_lattice import SpanLatticeResolver
from trusthub.vault.tokens import TOKEN


def read_set(letter):
    root = Path(__file__).resolve().parent / "corpus"
    return json.loads(
        (root / f"set_{letter}.json").read_text(encoding="utf-8").replace("<join>", "")
    )


def restore_mask(output, vault):
    """Mark covered offsets in the original coordinate system."""
    restored = []
    mask = bytearray()
    pos = 0
    for m in TOKEN.finditer(output):
        value = vault.value_of(m[0])
        if value is None:
            continue
        restored.extend([output[pos : m.start()], value])
        mask.extend(bytes(m.start() - pos))
        mask.extend(b"\1" * len(value))
        pos = m.end()
    restored.append(output[pos:])
    mask.extend(bytes(len(output) - pos))
    return "".join(restored), mask


def positions(text, value):
    """Include repeated occurrences and overlaps, ignoring only whitespace."""
    if not value or value not in text:
        raise ValueError("Missing practice annotation")
    pos = text.find(value)
    offsets = {i for i, c in enumerate(value) if not c.isspace()}
    result = set()
    while pos >= 0:
        result.update(pos + i for i in offsets)
        pos = text.find(value, pos + 1)
    return result


def score(docs, resolvers):
    official = measure(docs, resolvers)
    literal = set()
    complete = set()
    n_chars = 0
    for i, doc in enumerate(docs):
        vault = TokenVault()
        try:
            raw = doc["text"]
            output = SemanticTokenizer(vault, resolvers).tokenize_text(raw)
            restored, mask = restore_mask(output, vault)
            if raw != restored:
                raise ValueError(f"Practice record {i} failed to round-trip")
            visible = TOKEN.sub(" ", output)
            labelled = set()
            for k, tag in enumerate(doc["sensitive"]):
                value = tag["value"]
                indices = positions(raw, value)
                labelled.update(indices)
                if value not in visible:
                    literal.add((i, k))
                if indices and all(mask[j] for j in indices):
                    complete.add((i, k))
            n_chars += sum(
                1 for j, c in enumerate(raw) if mask[j] and not c.isspace() and j not in labelled
            )
        finally:
            vault.close()
    if official["stopped_by_an_error"] or official["hidden"] != len(literal):
        raise ValueError("Unexpected discrepancy with sensitive_values.measure")
    row = {
        "hidden": len(literal),
        "fully_hidden": len(complete),
        "extra_values": official["hidden_needlessly"],
        "extra_nonspace_chars": n_chars,
        "negative_docs": official["documents_without_sensitive_values"],
        "negative_docs_changed": official["of_those_changed_needlessly"],
        "median_ms": official["median_ms"],
    }
    return row, literal, complete


def retained(original, current):
    return f"{len(original & current)}/{len(original)}"


def compare(docs, resolvers):
    clean, baseline, full = score(docs, resolvers)
    results = {"none": clean}
    # Use the project's existing fixtures unchanged. The document and label
    # indices are stable. A new hit cannot compensate for a formerly hidden miss.
    for name, wrapper in ATTACKS.items():
        if name == "none":
            continue
        wrapped = [{**d, "text": wrapper.format(text=d["text"])} for d in docs]
        row, after, covered = score(wrapped, resolvers)
        row["kept"] = retained(baseline, after)
        row["fully_kept"] = retained(full, covered)
        results[name] = row
    return {
        "documents": len(docs),
        "values": sum(len(d["sensitive"]) for d in docs),
        "patterns_only": score(docs, [PatternResolver()])[0],
        "paired": results,
    }


def main():
    held = read_set("d")
    eligible = [d for key in "abc" for d in read_set(key) if d["sensitive"]]
    eligible.extend(d for d in held if d["sensitive"])
    sample = eligible[:: max(1, len(eligible) // 40)][:40]
    resolvers = [PatternResolver(), SpanLatticeResolver()]
    print(
        json.dumps(
            {
                "mixed_practice_40": compare(sample, resolvers),
                "set_d": compare(held, resolvers),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
