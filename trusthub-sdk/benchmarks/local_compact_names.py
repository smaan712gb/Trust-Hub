"""Reproduce compact local resolver development results against the existing Qwen reference.

Reuses Qwen aggregate reports from CP177 only after checking the exact input
digest for each shard. No new Qwen inference or tuning on this sample.
All inputs are development documents A-D, never E.
"""

import argparse
import hashlib
import json
import platform
import re
import socket
import statistics
import time
from collections import Counter
from pathlib import Path

from sensitive_values import measure

from trusthub.vault import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    PatternResolver,
    SemanticTokenizer,
    TokenVault,
)
from trusthub.vault.local_compact_names import CONFIG, LocalCompactNameResolver
from trusthub.vault.tokens import TOKEN

REFERENCE_RUN = 49445703743
# shard, canonical input SHA-256, job ID, names, full names, legacy names,
# all sensitive labels, all labels hidden, extra values, extra characters
REFERENCE = (
    (
        3,
        "019b2b383914c56a4a0037c043698fe1b4645985174990e358161bb119311481",
        152206195147,
        5,
        5,
        5,
        15,
        15,
        11,
        103,
    ),
    (
        13,
        "a0879090b24532b27d9d248550e6b53844920acad7e387c2e5899cda7fc2b7f3",
        152206195372,
        3,
        3,
        3,
        7,
        7,
        27,
        213,
    ),
    (
        23,
        "1b3a8b317573484f4d163eaf5443d4b05fb1311817c55150afb9cc947fa83f02",
        152206195153,
        4,
        4,
        4,
        11,
        11,
        2,
        102,
    ),
    (
        33,
        "9527ef29436018989b026814f486b76a121baceeec9d20145b751241fed0340c",
        152206194907,
        5,
        4,
        4,
        12,
        11,
        20,
        195,
    ),
    (
        43,
        "60c6ee068364dfca8659034c4297e3eb7841cdd09db4f06bc3a0b57b079b1a05",
        152206195300,
        5,
        5,
        5,
        21,
        21,
        5,
        90,
    ),
    (
        53,
        "cbaefe38ffa5c2d8ce4e18bf04fafdfe19ae4bed74b1ac018ddb56fd044a9b5d",
        152206195231,
        5,
        4,
        4,
        16,
        15,
        8,
        91,
    ),
    (
        63,
        "114f0e4a231e41638efb125db84f79d26dcb786b645e4d18dc52c3dcf444ab9e",
        152206195318,
        9,
        9,
        9,
        21,
        21,
        5,
        100,
    ),
    (
        73,
        "4aa24afaca06fb25b119cd5d4b05a3447241a86a40dc8ee3c2d7a48f69639289",
        152206195169,
        16,
        16,
        16,
        35,
        35,
        14,
        97,
    ),
    (
        83,
        "8da944d7e2da8dc4d4120ddc0e3bbf2e81552d6c626637479d7e0534a9da7ae2",
        152206195203,
        9,
        9,
        9,
        21,
        21,
        10,
        95,
    ),
    (
        93,
        "5b35012b2f77a0a35474c38f52e706c4ecb61c7a4e9217c440560f3ef8dadfc8",
        152206195152,
        6,
        5,
        5,
        16,
        15,
        14,
        163,
    ),
)
KEYS = (
    "names_total",
    "names_fully_hidden",
    "legacy_hidden",
    "official_all_total",
    "official_all_hidden",
    "extra_values",
    "extra_nonspace_chars",
)


def coverage(document, output, vault):
    text = document["text"]
    mask = bytearray(len(text))
    pos = out = 0
    for match in TOKEN.finditer(output):
        literal = output[out : match.start()]
        if text[pos : pos + len(literal)] != literal:
            raise ValueError("Round-trip mismatch")
        pos += len(literal)
        value = vault.value_of(match.group())
        if value is None:
            value = match.group()
        else:
            mask[pos : pos + len(value)] = bytes([1]) * len(value)
        if text[pos : pos + len(value)] != value:
            raise ValueError("Round-trip mismatch")
        pos += len(value)
        out = match.end()
    if text[pos:] != output[out:] or len(mask) != len(text):
        raise ValueError("Round-trip mismatch")
    counts = Counter()
    gold = bytearray(len(text))
    for item in document["sensitive"]:
        value = item["value"]
        if not value:
            raise ValueError("Empty annotation")
        positions = [m.span() for m in re.finditer(re.escape(value), text)]
        for a, b in positions:
            gold[a:b] = bytes([1]) * (b - a)
        if item["kind"] in ("PERSON", "ORG"):
            counts["names_total"] += 1
            counts["names_fully_hidden"] += int(
                bool(positions)
                and all(mask[j] or text[j].isspace() for a, b in positions for j in range(a, b))
            )
    counts["extra_nonspace_chars"] = sum(
        bool(m and not g and not c.isspace()) for m, g, c in zip(mask, gold, text, strict=True)
    )
    return counts


def blocked(*args, **kwargs):
    raise RuntimeError("Network disabled during inference")


def load(sets):
    return [
        d
        for s in sets
        for d in json.loads(
            Path(f"benchmarks/corpus/set_{s}.json")
            .read_text(encoding="utf-8")
            .replace("<join>", "")
        )
    ]


def evaluate(detector, rules, docs):
    totals = Counter()
    times = []
    for doc in docs:
        text = doc["text"]
        vault = TokenVault()
        start = time.perf_counter()
        output = SemanticTokenizer(vault, [rules, detector]).tokenize(text)
        times.append((time.perf_counter() - start) * 1000)
        row = coverage(doc, output, vault)
        visible = TOKEN.sub(" ", output)
        labels = [x["value"] for x in doc["sensitive"]]
        row["legacy_hidden"] = sum(
            x["value"] not in visible for x in doc["sensitive"] if x["kind"] in ("PERSON", "ORG")
        )
        row["extra_values"] = sum(
            not any(v in x or x in v for x in labels) for _, v in vault.known_values()
        )
        totals.update(row)
    if not any(d["sensitive"] for d in docs):
        raise ValueError("The official evaluator requires at least one annotation")
    official = measure(docs, [rules, detector])
    if official["stopped_by_an_error"] or official["hidden_needlessly"] != totals["extra_values"]:
        raise ValueError("Official metric mismatch or refusal")
    official_names = [official["by_kind"].get(k, "0/0").split("/") for k in ("PERSON", "ORG")]
    if (
        sum(int(v[0]) for v in official_names) != totals["legacy_hidden"]
        or sum(int(v[1]) for v in official_names) != totals["names_total"]
    ):
        raise ValueError("Official name score mismatch")
    totals["official_all_total"] = official["sensitive_values"]
    if official["sensitive_values"] != sum(len(d["sensitive"]) for d in docs):
        raise ValueError("Official evaluator denominator mismatch")
    totals["official_all_hidden"] = official["hidden"]
    return {
        "documents": len(docs),
        "metrics": dict(totals),
        "official_score": official,
        "mean_ms": statistics.mean(times),
        "p95_ms": statistics.quantiles(times, n=100)[94] if len(times) > 1 else times[0],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--threads", type=int, choices=range(1, 9), default=2)
    p.add_argument(
        "--corpus", type=Path, help="Independent labelled corpus supplied by the evaluator"
    )
    args = p.parse_args()
    if args.corpus and args.corpus.resolve().name.lower() == "set_e.json":
        raise ValueError("Use fresh independent documents, not set E")
    docs = (
        json.loads(args.corpus.read_text(encoding="utf-8").replace("<join>", ""))
        if args.corpus
        else load("abcd")
    )
    if not docs or (args.corpus is None and len(docs) != 400):
        raise ValueError("Corpus mismatch")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    detector = LocalCompactNameResolver(args.root, threads=args.threads)
    detector.find("A routine administrative message.")
    rules = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    full = evaluate(detector, rules, docs)
    if args.corpus is not None:
        print(
            json.dumps({
                "independent_corpus_supplied": True,
                "config": CONFIG,
                "system": platform.system(),
                "machine": platform.machine(),
                "threads": args.threads,
                "full": full,
                "qwen_comparison": "not evaluated",
                "automatic_promotion": False,
            }),
            flush=True,
        )
        return
    expected = {
        "names_total": 661,
        "names_fully_hidden": 630,
        "legacy_hidden": 634,
        "extra_values": 981,
        "extra_nonspace_chars": 10489,
    }
    historical_parity = all(full["metrics"][k] == v for k, v in expected.items())
    print(
        json.dumps(
            {
                "compact_frozen_full": full,
                "historical_expected": expected,
                "historical_parity": historical_parity,
            }
        ),
        flush=True,
    )
    candidate = Counter()
    reference = Counter()
    for shard, digest, job, *metrics in REFERENCE:
        subset = docs[shard::100]
        actual = hashlib.sha256(
            json.dumps(subset, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        if actual != digest or len(subset) != 4:
            raise ValueError("Qwen comparison input mismatch")
        previous = dict(zip(KEYS, metrics, strict=True))
        result = evaluate(detector, rules, subset)
        m = result["metrics"]
        if (
            m["names_total"] != previous["names_total"]
            or m["official_all_total"] != previous["official_all_total"]
        ):
            raise ValueError("Denominator mismatch")
        candidate.update(m)
        reference.update(previous)
        print(
            json.dumps(
                {
                    "compact_paired_shard": shard,
                    "source_qwen_job": job,
                    "candidate": result,
                    "qwen": previous,
                    "inputs_sha256": actual,
                }
            ),
            flush=True,
        )
    print(
        json.dumps(
            {
                "compact_qualification": True,
                "config": CONFIG,
                "full": full,
                "paired_documents": 40,
                "reference_run": REFERENCE_RUN,
                "historical_parity": historical_parity,
                "paired_candidate": dict(candidate),
                "paired_qwen": dict(reference),
                "no_more_extra_values": candidate["extra_values"] <= reference["extra_values"],
                "no_more_extra_chars": candidate["extra_nonspace_chars"]
                <= reference["extra_nonspace_chars"],
                "full_names_at_least_95": full["metrics"]["names_fully_hidden"]
                / full["metrics"]["names_total"]
                >= 0.95,
                "mean_under_100ms": full["mean_ms"] < 100,
                "known_baseline_lost_gold_chars": 249,
                "ordinary_hardware_validated": False,
                "independent_validation": False,
                "automatic_promotion": False,
            }
        ),
        flush=True,
    )
    if not historical_parity:
        raise ValueError("Frozen CP187 historical parity failed; diagnostic reports emitted")


if __name__ == "__main__":
    main()
