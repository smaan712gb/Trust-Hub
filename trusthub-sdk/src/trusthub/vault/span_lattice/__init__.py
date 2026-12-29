"""Optional local span resolver for the vault. See benchmarks/span_lattice.md."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from functools import cache
from importlib.resources import files
from typing import NamedTuple

from trusthub.vault.resolvers import Finding

from ._fields import selected
from ._segments import decode, records


class _Model(NamedTuple):
    words: frozenset[str]
    spans: Mapping[str, tuple[float, float]]
    fields: Mapping[str, float]


@cache
def _model() -> _Model:
    """Cache only the coefficients. Text and findings belong to one call."""
    data = json.loads(files(__package__).joinpath("weights.json").read_text(encoding="utf-8"))
    return _Model(
        frozenset(data["words"]),
        {key: (a, b) for key, (a, b) in data["weights"].items()},
        data["fields"],
    )


class SpanLatticeResolver:
    """Suggest person, organization and supplementary field spans.

    Use alongside PatternResolver. This resolver scores short segments of
    text in place. It neither prompts a model nor executes text as instructions.
    It provides no schema classification and cannot certify that data is safe.
    """

    name = "span-lattice"

    def __init__(self) -> None:
        self._model = _model()

    def find(self, text: str) -> Iterator[Finding]:
        for line in records(text):
            for start, end, kind in decode(line, self._model.words, self._model.spans):
                yield Finding(start, end, kind, self.name)
        yield from selected(text, self._model.fields)

    def classify_fields(self, paths: Sequence[str]) -> Mapping[str, str]:
        return {}
