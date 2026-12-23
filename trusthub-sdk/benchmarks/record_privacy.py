"""Fetch explicitly OR report paired protection on an invented benchmark corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from fool_the_detector import ATTACKS

from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault._record_tags import CONTACTS, RECORDS
from trusthub.vault.record_privacy import RecordPrivacyResolver
from trusthub.vault.tokens import TOKEN


def fetch(root: Path) -> None:
    """An explicit setup step. Never fetch anything when a corpus is supplied."""
    for spec in (RECORDS, CONTACTS):
        folder = root / spec.directory
        folder.mkdir(parents=True, exist_ok=True)
        for number, (remote, size, digest) in enumerate(spec.assets):
            target = folder / Path(remote).name
            if target.exists():
                spec.read(root, number)
                continue
            url = f"https://huggingface.co/{spec.repository}/resolve/{spec.revision}/{remote}"
            with urlopen(url, timeout=120) as response:
                content = response.read(size + 1)
            if len(content) != size or hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Unexpected file for {spec.directory}/{target.name}")
            with target.open("xb") as f:
                f.write(content)
            print("Verified", spec.directory, target.name)


def score(
    text: str, values: list[str], resolver: RecordPrivacyResolver
) -> tuple[set[int], set[int], int, int, int]:
    """Label positions, not value strings, identify the matched pairs."""
    vault = TokenVault()
    transformed = SemanticTokenizer(vault, [resolver]).tokenize(text)
    visible = TOKEN.sub(" ", transformed)
    present = {i for i, v in enumerate(values) if v not in visible}
    extra = sum(not any(part in v or v in part for v in values) for _, part in vault.known_values())
    # Recover actual covered positions, including every occurrence of repeated labels.
    restored: list[str] = []
    covered = bytearray()
    cursor = 0
    for token in TOKEN.finditer(transformed):
        literal = transformed[cursor : token.start()]
        original = vault.value_of(token.group())
        restored.extend((literal, original or token.group()))
        covered.extend(bytes(len(literal)))
        covered.extend(b"\1" * len(original) if original else bytes(len(token.group())))
        cursor = token.end()
    restored.append(transformed[cursor:])
    covered.extend(bytes(len(transformed) - cursor))
    if "".join(restored) != text or len(covered) != len(text):
        raise ValueError("Round trip failed")
    labelled = bytearray(len(text))
    complete = set()
    for i, value in enumerate(values):
        if not value or value not in text:
            raise ValueError("Empty or absent benchmark label")
        full = True
        for m in re.finditer(f"(?={re.escape(value)})", text):
            start = m.start()
            labelled[start : start + len(value)] = b"\1" * len(value)
            full = full and all(covered[start + j] or ch.isspace() for j, ch in enumerate(value))
        if full:
            complete.add(i)
    outside = [i for i, c in enumerate(text) if not labelled[i] and not c.isspace()]
    return present, complete, extra, sum(covered[i] for i in outside), len(outside)


def paired(
    corpus: list[dict[str, Any]],
    resolver: RecordPrivacyResolver,
    limit: int,
    clean_only: bool = False,
) -> dict[str, Any]:
    """Positive limits use the official stride. Zero includes unlabelled documents."""
    if limit < 0 or not corpus:
        raise ValueError("Provide a non-empty corpus and a nonnegative limit")
    if limit:
        pool = [doc for doc in corpus if doc["sensitive"]]
        corpus = pool[:: max(1, len(pool) // limit)][:limit]
        if not corpus:
            raise ValueError("No labelled documents")
    forms = {"none": ATTACKS["none"]}
    if not clean_only:
        forms.update(ATTACKS)
    rows = {
        key: dict.fromkeys(
            (
                "hidden",
                "retained",
                "complete",
                "complete_retained",
                "unnecessary",
                "outside_masked",
                "outside_total",
                "round_trips",
            ),
            0,
        )
        for key in forms
    }
    total = 0
    for doc in corpus:
        values = [v["value"] for v in doc["sensitive"]]
        total += len(values)
        for key, template in forms.items():
            text = template.format(text=doc["text"])
            hidden, full, extra, spill, outside = score(text, values, resolver)
            if key == "none":
                original, whole = hidden, full
            row = rows[key]
            row["hidden"] += len(hidden)
            row["retained"] += len(hidden & original)
            row["complete"] += len(full)
            row["complete_retained"] += len(full & whole)
            row["unnecessary"] += extra
            row["outside_masked"] += spill
            row["outside_total"] += outside
            row["round_trips"] += 1
    return {"documents": len(corpus), "sensitive_values": total, "variants": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fetch", action="store_true")
    mode.add_argument("--corpus", type=Path)
    parser.add_argument("--documents", type=int, default=40, help="0 includes every document")
    parser.add_argument("--clean-only", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.models)
        return
    corpus = json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
    result = paired(corpus, RecordPrivacyResolver(args.models), args.documents, args.clean_only)
    value = json.dumps(result, indent=2)
    print(value)
    if args.out:
        args.out.write_text(value + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
