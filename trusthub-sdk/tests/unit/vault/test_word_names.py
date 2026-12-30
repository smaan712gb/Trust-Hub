"""Only invented values. Set TRUSTHUB_TEST_TINYLENS to opt into the two-file model test."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault.tokens import TOKEN
from trusthub.vault.word_names import CalibratedNameResolver


def _fake(
    monkeypatch: pytest.MonkeyPatch, text: str, pieces: list[tuple[int, int, float, float]]
) -> CalibratedNameResolver:
    def predict(self: Any, document: str) -> list[tuple[int, int, float, float]]:
        assert document == text
        return pieces

    monkeypatch.setattr(CalibratedNameResolver, "_pieces", predict)
    return object.__new__(CalibratedNameResolver)


def test_subwords_and_original_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "⚙ Call Éla Varnel\nVendor: Wisprail Works"
    pieces = []
    for part in ("Call", "Éla", "Var", "nel", "Vendor", "Wisp", "rail", "Works"):
        start = text.index(part)
        p = 0.97 if part in {"Éla", "Var", "nel"} else 0.0
        q = 0.97 if part in {"Wisp", "rail", "Works"} else 0.0
        pieces.append((start, start + len(part), p, q))
    resolver = _fake(monkeypatch, text, pieces)
    assert isinstance(resolver, SensitivityResolver)
    assert not resolver.classify_fields(["$.name"])
    assert [(f.kind, text[f.start : f.end]) for f in resolver.find(text)] == [
        ("PERSON", "Éla Varnel"),
        ("ORG", "Wisprail Works"),
    ]
    vault = TokenVault()
    masked = SemanticTokenizer(vault, [resolver]).tokenize(text)
    assert TOKEN.sub("#", masked) == "⚙ Call #\nVendor: #"
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), masked) == text


def test_initial_does_not_swallow_next_column(monkeypatch: pytest.MonkeyPatch) -> None:
    text = "M. Vale | Vera\nNovan"
    pieces = [(0, 1, 0.98, 0.0), (3, 7, 0.98, 0.0), (10, 14, 0.98, 0.0), (15, 20, 0.98, 0.0)]
    resolver = _fake(monkeypatch, text, pieces)
    assert [text[f.start : f.end] for f in resolver.find(text)] == ["M. Vale", "Vera", "Novan"]


def test_fails_closed_without_echoing_input(monkeypatch: pytest.MonkeyPatch) -> None:
    private = "invented confidential note"

    def broken(self: Any, text: str) -> None:
        raise RuntimeError(text)

    monkeypatch.setattr(CalibratedNameResolver, "_pieces", broken)
    resolver = object.__new__(CalibratedNameResolver)
    assert list(resolver.find(" \n")) == []
    with pytest.raises(VaultResolverError) as exc:
        SemanticTokenizer(TokenVault(), [resolver]).tokenize(private)
    assert private not in str(exc.value)
    assert exc.value.__suppress_context__


def test_unknown_artifact_never_reaches_runtime(tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(VaultResolverError, match="tokenizer.json"):
        CalibratedNameResolver(tmp_path)


def test_model() -> None:
    folder = os.environ.get("TRUSTHUB_TEST_TINYLENS")
    if not folder:
        pytest.skip("provide local artifacts to run inference")
    # This is an opt-in test. No artifact is ever fetched by pytest.
    resolver = CalibratedNameResolver(Path(folder))
    cases: list[tuple[str, list[tuple[str, str]]]] = [
        ("Call Perrin Dale about the balance.", [("PERSON", "Perrin Dale")]),
        ("hi this is alina treves from billing, i called yesterday", [("PERSON", "alina treves")]),
        (
            "Applicant: Solène Fernández\nSupplier: Seabarrow Engines LLC",
            [("PERSON", "Solène Fernández"), ("ORG", "Seabarrow Engines LLC")],
        ),
        ("Please update these orders on Tuesday.", []),
        (
            "Rhea Tannis is the contact. "
            + "We filed the form. " * 125
            + "Call Perrin Dale at the end.",
            [("PERSON", "Rhea Tannis"), ("PERSON", "Perrin Dale")],
        ),
    ]

    def check(item: tuple[str, list[tuple[str, str]]]) -> None:
        text, expected = item
        assert [(f.kind, text[f.start : f.end]) for f in resolver.find(text)] == expected

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(check, cases * 2))
