"""Fit a small name-sequence calibrator on the public practice sets, then score offline."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from sensitive_values import EVERYTHING, measure

from trusthub.vault import PatternResolver
from trusthub.vault.sequence_names import (
    _TAGS,
    _WORD,
    SequenceNameResolver,
    _Encoder,
    _features,
)


def _labels(doc: dict[str, Any], words: list[re.Match[str]]) -> list[str]:
    tags = ["O"] * len(words)
    for entry in doc["sensitive"]:
        kind = entry["kind"]
        if kind not in ("PERSON", "ORG"):
            continue
        match = r"(?<![^\W\d_])" + re.escape(entry["value"]) + r"(?![^\W\d_])"
        for occurrence in re.finditer(match, doc["text"]):
            first = True
            for i, w in enumerate(words):
                if occurrence.start() <= w.start() and w.end() <= occurrence.end():
                    tags[i] = ("B-" if first else "I-") + kind
                    first = False
    return tags


def _docs(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf8").replace("<join>", ""))


def _fit(encoder: _Encoder) -> dict[str, Any]:
    import pycrfsuite

    trainer = pycrfsuite.Trainer(verbose=False)
    for key in "abc":
        for doc in _docs(Path(__file__).parent / "corpus" / f"set_{key}.json"):
            text = doc["text"]
            words = list(_WORD.finditer(text))
            trainer.append(
                _features(text, words, encoder.margins(text, words)), _labels(doc, words)
            )
    trainer.set_params(
        {
            "c1": 0.08,
            "c2": 0.42,
            "max_iterations": 130,
            "feature.possible_transitions": True,
            "feature.possible_states": True,
        }
    )
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "sequence.crfsuite"
        trainer.train(str(target))
        tagger = pycrfsuite.Tagger()
        tagger.open_inmemory(target.read_bytes())
        info = tagger.info()
        tagger.close()
    weights: dict[str, list[float]] = {}
    for (feature, tag), value in info.state_features.items():
        weights.setdefault(feature, [0.0] * len(_TAGS))[_TAGS.index(tag)] = value
    edges = [[info.transitions.get((p, t), 0.0) for p in _TAGS] for t in _TAGS]
    return {"version": 1, "weights": weights, "edges": edges}


def _complete_names(docs: list[dict[str, Any]], resolvers: list[Any]) -> dict[str, int]:
    """A partial replacement can pass measure(). Check every occurrence separately."""
    from trusthub.vault import SemanticTokenizer, TokenVault
    from trusthub.vault.tokens import TOKEN

    total = complete = uncovered_labels = 0
    for doc in docs:
        vault = TokenVault()
        text = doc["text"]
        output = SemanticTokenizer(vault, resolvers).tokenize(text)
        covered = bytearray(len(text))
        delta = 0
        for token in TOKEN.finditer(output):
            value = vault.value_of(token.group())
            if value is None:
                continue
            start = token.start() + delta
            if text[start : start + len(value)] != value:
                raise ValueError("Token offsets do not match source. Check normalized text.")
            covered[start : start + len(value)] = b"\x01" * len(value)
            delta += len(value) - len(token.group())
        for entry in doc["sensitive"]:
            if entry["kind"] not in ("PERSON", "ORG"):
                continue
            total += 1
            value = entry["value"]
            hits = list(re.finditer(re.escape(value), text))
            if not hits:
                uncovered_labels += 1
            elif all(
                covered[h.start() + i] for h in hits for i, ch in enumerate(value) if ch.isalnum()
            ):
                complete += 1
    return {
        "all_letters_hidden": complete,
        "total_names": total,
        "labels_not_in_text": uncovered_labels,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("assets", type=Path, help="Verified local TinyLens files")
    ap.add_argument("calibration", type=Path, help="Local JSON parameter file")
    ap.add_argument("--fit", action="store_true", help="Create a new calibration from A-C")
    ap.add_argument("--corpus", type=Path, nargs="+", help="Synthetic test data only")
    opts = ap.parse_args()
    if not (opts.fit or opts.corpus):
        ap.error("Choose --fit, --corpus or both")
    if opts.fit:
        params = _fit(_Encoder(opts.assets))
        with opts.calibration.open("x", encoding="utf-8") as stream:
            json.dump(params, stream, sort_keys=True, separators=(",", ":"))
    if not opts.corpus:
        return
    detector = SequenceNameResolver(opts.assets, opts.calibration)
    resolvers = [PatternResolver(EVERYTHING, strict=True), detector]
    list(detector.find("Good morning, Rika Fenn."))
    for path in opts.corpus:
        docs = _docs(path)
        started = time.perf_counter()
        scores = measure(docs, resolvers)
        elapsed = (time.perf_counter() - started) * 1000
        print(
            json.dumps(
                {
                    "corpus": path.name,
                    "wall_ms_per_doc_including_scoring": round(elapsed / len(docs), 3),
                    "official": scores,
                    "full_names": _complete_names(docs, resolvers),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
