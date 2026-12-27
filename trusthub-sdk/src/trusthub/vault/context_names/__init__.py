"""Opt-in local name detection. No customer file or network calls."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Any

from trusthub.exceptions import VaultResolverError
from trusthub.vault.resolvers import Finding

from ._encoder import Encoder, Features
from ._features import spans

_BLOCK = 4096
_OVERLAP = 512


class ContextNameResolver:
    """Score words and links between them. Use alongside strict patterns.

    Load once with a local directory holding the pinned tokenizer and encoder.
    The smaller classification weights ship in this package. No customer data
    is learned or kept between calls. See benchmarks/context_names.md.
    """

    name = "context-names"

    def __init__(self, directory: str | Path) -> None:
        try:
            self._encoder = Encoder(Path(directory))
            params = files(__package__).joinpath("coefficients.json").read_text(encoding="utf-8")
            self._weights = self._arrays(json.loads(params))
        except VaultResolverError:
            raise
        except ImportError:
            raise VaultResolverError("Install the optional context name dependencies") from None
        except Exception:
            raise VaultResolverError("Cannot load the local context name model") from None

    def _arrays(self, values: dict[str, list[float]]) -> dict[str, Any]:
        np = self._encoder.np
        out = {}
        for key, size in (("name", 503), ("organization", 503), ("join", 1025)):
            row = np.asarray(values[key], dtype=np.float64)
            if row.shape != (size,) or not np.isfinite(row).all():
                raise ValueError("Invalid classifier")
            out[key] = row
        return out

    def _score(self, key: str, matrix: Any) -> Any:
        np = self._encoder.np
        weights = self._weights[key]
        z = np.einsum("ij,j->i", matrix, weights[:-1]) + weights[-1]
        if not np.isfinite(z).all():
            raise ValueError("Non-finite score")
        return 1 / (1 + np.exp(-np.clip(z, -40, 40)))

    def _predict(self, text: str, f: Features) -> list[Finding]:
        confidence = self._score("name", f.tokens)
        org = self._score("organization", f.tokens)
        links = self._encoder.np.zeros(len(f.items))
        links[f.edges] = self._score("join", f.pairs)
        return [
            Finding(a, b, kind, self.name)
            for a, b, kind in spans(text, f.items, confidence, org, links)
        ]

    def find(self, text: str) -> list[Finding]:
        # Bound temporary memory, including on long input with few line breaks.
        # Assign each span to one block by its midpoint. The character margins
        # provide context across cuts, in addition to subword window overlap.
        try:
            found = []
            for left in range(0, len(text), _BLOCK):
                base = max(left - _OVERLAP, 0)
                part = text[base : left + _BLOCK + _OVERLAP]
                features = self._encoder.extract(part)
                if features is None:
                    continue
                for f in self._predict(part, features):
                    if left <= base + (f.start + f.end) // 2 < left + _BLOCK:
                        found.append(Finding(base + f.start, base + f.end, f.kind, f.rule))
            return found
        except Exception:
            # An exception or message from a third-party library can contain the input.
            raise VaultResolverError("The local context name resolver failed") from None

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
