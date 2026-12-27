"""Synthetic, CPU only. Set TRUSTHUB_CONTEXT_MODEL for the opt-in integration tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    PatternResolver,
    SemanticTokenizer,
    SensitivityResolver,
    TokenVault,
)
from trusthub.vault.context_names import ContextNameResolver
from trusthub.vault.context_names._encoder import Encoder
from trusthub.vault.context_names._features import relations, spans, words
from trusthub.vault.tokens import TOKEN

NOTE = "Please send the check to Anais Blume at Copperlane Marine Parts."


def test_bad_artifacts_are_rejected_before_inference(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(VaultResolverError, match="SHA-256"):
        ContextNameResolver(tmp_path)


def test_failure_does_not_return_partial_text_or_echo_it(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        def extract(self, text: str) -> None:
            raise RuntimeError(text)

    resolver = ContextNameResolver.__new__(ContextNameResolver)
    monkeypatch.setattr(resolver, "_encoder", Broken(), raising=False)
    with pytest.raises(VaultResolverError) as error:
        SemanticTokenizer(TokenVault(), [resolver]).tokenize(NOTE)
    assert NOTE not in str(error.value)
    assert error.value.__suppress_context__


def test_indices_are_in_the_unmodified_string() -> None:
    t = "🪴 Ce\u0301line O’Vell's café. 笔记"
    items = words(t)
    assert [t[w.start : w.end] for w in items] == ["Ce\u0301line", "O’Vell", "café", "笔记"]


def test_links_do_not_cross_rows_or_sentence_boundaries() -> None:
    t = "Della Vey. Basil Renn\nOriole Toolworks"
    items = words(t)
    assert 3 not in relations(t, items)
    found = spans(t, items, [0.98] * 6, [0.04] * 4 + [0.95] * 2, [0.93, 0.97, 0.99, 0.0, 0.97, 0.0])
    assert [(t[a:b], k) for a, b, k in found] == [
        ("Della Vey", "PERSON"),
        ("Basil Renn", "PERSON"),
        ("Oriole Toolworks", "ORG"),
    ]


@pytest.mark.parametrize("size", [1, 239, 240, 241, 399, 400, 401, 641])
def test_every_subword_has_one_aligned_vector(size: int) -> None:
    np = pytest.importorskip("numpy")

    class Echo:
        def run(self, _: None, inputs: dict[str, Any]) -> tuple[Any, Any]:
            row = inputs["input_ids"][0]
            assert row[0] == 101 and row[-1] == 102 and len(row) <= 242
            start = int(row[1]) - 1000
            row = np.repeat(row[None, :, None], 384, axis=2) + start * 10000
            return row, row

    encoder = Encoder.__new__(Encoder)
    encoder.np = np
    encoder.session = Echo()
    ids = list(range(1000, 1000 + size))
    result = encoder._states(ids)
    # At a seam the first 40 overlapping pieces belong to the older window.
    left = 0
    for j, k in enumerate(ids):
        if j - left >= 200 and size - left > 240:
            left += 160
        assert result[j, 0] == k + 10000 * left


@pytest.fixture(scope="module")
def local() -> ContextNameResolver:
    path = os.getenv("TRUSTHUB_CONTEXT_MODEL")
    if not path:
        pytest.skip("Set TRUSTHUB_CONTEXT_MODEL to the local MiniLM directory")
    return ContextNameResolver(path)


def test_names_missing_from_strict_are_restored_exactly(local: ContextNameResolver) -> None:
    assert isinstance(local, SensitivityResolver)
    assert local.classify_fields(["$.unrelated"]) == {}
    strict = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    assert SemanticTokenizer(TokenVault(), [strict]).tokenize(NOTE) == NOTE
    vault = TokenVault()
    text = SemanticTokenizer(vault, [strict, local]).tokenize(NOTE)
    assert set(vault.known_values()) == {
        ("PERSON", "Anais Blume"),
        ("ORG", "Copperlane Marine Parts"),
    }
    assert "Blume" not in text and "Marine" not in text
    assert TOKEN.sub(lambda m: vault.value_of(m[0]) or m[0], text) == NOTE


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("🌿 Please ask Celina Piñeiro to call back about tomorrow.", ["Celina Piñeiro"]),
        (
            "hi there, this is ellery dupont calling from rosewater freight. "
            "i need my latest statement.",
            ["ellery dupont", "rosewater freight"],
        ),
        (
            "Operator met Luis Méndez. A clerk later saw Luis Méndez.",
            ["Luis Méndez", "Luis Méndez"],
        ),
        ("The last three cartons are on the low shelf by the front door.", []),
        ("", []),
        ("101 -- 75.90", []),
    ],
)
def test_in_context(local: ContextNameResolver, text: str, expected: list[str]) -> None:
    assert [text[x.start : x.end] for x in local.find(text)] == expected


@pytest.mark.parametrize("prefix", ["The pen is in the drawer. " * 39, "noted " * 678])
def test_long_input(local: ContextNameResolver, prefix: str) -> None:
    t = prefix + NOTE
    assert [t[f.start : f.end] for f in local.find(t)] == ["Anais Blume", "Copperlane Marine Parts"]
