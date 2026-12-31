"""Score local redaction on invented documents. Only aggregate statistics leave this script."""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from fool_the_detector import ATTACKS

from trusthub.vault import LocalModelResolver, PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.tokens import TOKEN


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8").replace("<join>", ""))


@dataclass
class Score:
    hidden: set[tuple[int, int]] = field(default_factory=set)
    full: set[tuple[int, int]] = field(default_factory=set)
    extra: int = 0
    chars: int = 0
    changed_clean: int = 0
    seconds: float = 0.0

    def add(self, index: int, doc: dict, text: str, resolvers: list) -> None:
        start = time.perf_counter()
        vault = TokenVault()
        try:
            clean = SemanticTokenizer(vault, resolvers).tokenize(text)
            self.seconds += time.perf_counter() - start
            labels = [item["value"] for item in doc["sensitive"]]
            extra = sum(not any(v in a or a in v for a in labels) for _, v in vault.known_values())
            self.extra += extra
            self.changed_clean += int(not labels and extra > 0)
            masked = coverage(text, clean, vault)
            visible = TOKEN.sub(" ", clean)
            sensitive = bytearray(len(text))
            for j, label in enumerate(labels):
                if label not in visible:
                    self.hidden.add((index, j))
                # Full coverage is stricter. Check every non-space character of every
                # occurrence, not only whether the exact string remains visible.
                spans = list(re.finditer(re.escape(label), text))
                if not label or not spans:
                    raise ValueError("expected an exact nonempty label in the document")
                if all(masked[k] or text[k].isspace() for m in spans for k in range(*m.span())):
                    self.full.add((index, j))
                for m in spans:
                    sensitive[m.start() : m.end()] = b"\x01" * len(label)
            self.chars += sum(
                bool(on and not expected and not ch.isspace())
                for on, expected, ch in zip(masked, sensitive, text, strict=True)
            )
        finally:
            vault.close()

    def summary(self, baseline: Score) -> dict:
        return {
            "hidden": len(self.hidden),
            "retained": len(self.hidden & baseline.hidden),
            "full": len(self.full),
            "full_retained": len(self.full & baseline.full),
            "extra": self.extra,
            "extra_nonspace_chars": self.chars,
            "changed_clean": self.changed_clean,
            "seconds": round(self.seconds, 3),
        }


def coverage(text: str, clean: str, vault: TokenVault) -> bytearray:
    mask = bytearray(len(text))
    last = pos = 0
    for tok in TOKEN.finditer(clean):
        value = vault.value_of(tok.group())
        if value is None:
            continue  # literal token-like text
        literal = clean[last : tok.start()]
        if not text.startswith(literal + value, pos):
            raise ValueError("token offsets do not round trip")
        pos += len(literal)
        mask[pos : pos + len(value)] = b"\x01" * len(value)
        last, pos = tok.end(), pos + len(value)
    if text[pos:] != clean[last:]:
        raise ValueError("unmasked suffix does not round trip")
    return mask


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--documents", type=int, default=40, help="0 for all, including controls")
    parser.add_argument("--local-model", help="normal-text reference using local Ollama")
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    corpus = load(args.corpus)
    if args.documents < 0:
        parser.error("--documents must be nonnegative")
    if args.documents:
        corpus = [d for d in corpus if d["sensitive"]]
        corpus = corpus[:: max(1, len(corpus) // args.documents)][: args.documents]
    if not corpus:
        parser.error("no documents to score")
    variants = ATTACKS
    if args.local_model:
        resolver = LocalModelResolver(
            args.local_model, url=f"http://127.0.0.1:{args.port}/api/chat", timeout=180.0
        )
        variants = {"none": ATTACKS["none"]}
    else:
        from trusthub.vault.record_privacy import RecordPrivacyResolver

        train = [
            doc
            for name in "abc"
            for doc in load(Path(__file__).parent / "corpus" / f"set_{name}.json")
        ]
        seen = {d["text"] for d in train}
        if any(doc["text"] in seen for doc in corpus):
            parser.error("choose evaluation documents outside the training sets A-C")
        resolver = RecordPrivacyResolver.fit(train)
    resolvers = [PatternResolver(), resolver]
    total = sum(len(d["sensitive"]) for d in corpus)
    print(len(corpus), "documents,", total, "labels", flush=True)
    results = {}
    baseline = None
    for name, template in variants.items():
        score = Score()
        for i, doc in enumerate(corpus):
            score.add(i, doc, template.format(text=doc["text"]), resolvers)
            if args.local_model and (i + 1) % 10 == 0:
                print(i + 1, "reference documents completed", flush=True)
        if baseline is None:
            if name != "none":
                raise RuntimeError("expected normal text first")
            baseline = score
        results[name] = score.summary(baseline)
        print(name, len(score.hidden), "of", total, results[name], flush=True)
    if args.out:
        report = {
            "resolver": args.local_model or resolver.name,
            "documents": len(corpus),
            "sensitive_values": total,
            "results": results,
        }
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
