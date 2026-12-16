"""Synthetic scores let CI exercise the resolver without model files or a network."""

import hashlib

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    LocalNameResolver,
    PatternResolver,
    SensitivityResolver,
    SemanticTokenizer,
    TokenVault,
)
from trusthub.vault.local_names import _checked, _context_findings, _names
from trusthub.vault.tokens import TOKEN


def _fill(text: str, people: list[float], companies: list[float], spans) -> None:
    for needle, kind, value in spans:
        i = text.index(needle)
        target = people if kind == "P" else companies
        target[i : i + len(needle)] = [value] * len(needle)


def test_reassemble_names_without_hiding_prose():
    text = "Dr. Zoë D. Lark-Smith’s invoice from Aster & Birch Studio, due tomorrow."
    people, companies = [0.0] * len(text), [0.0] * len(text)
    _fill(
        text,
        people,
        companies,
        [
            ("Dr", "P", 0.1),
            ("Zoë", "P", 0.9),
            ("D.", "P", 0.8),
            ("Lark-Smith", "P", 0.7),
            ("from", "C", 0.01),
            ("Aster", "C", 0.9),
            ("Birch", "C", 0.8),
            ("Stu", "C", 0.005),
            ("tomorrow", "P", 0.001),
        ],
    )
    assert [(text[f.start : f.end], f.kind) for f in _names(text, people, companies)] == [
        ("Zoë D. Lark-Smith", "PERSON"),
        ("Aster & Birch Studio", "ORG"),
    ]


def test_weak_word_alone_and_decomposed_accent():
    text = "Report\nAmelie\u0301, 2026"
    people = [0.005] * len(text)
    assert not list(_names(text, people, [0.0] * len(text)))
    people[text.index("Amelie")] = 0.9
    findings = list(_names(text, people, [0.0] * len(text)))
    assert [text[f.start : f.end] for f in findings] == ["Amelie\u0301"]


def test_separate_fields_round_trip(monkeypatch):
    resolver = LocalNameResolver.__new__(LocalNameResolver)
    resolver._strict_rules = None
    text = "Zoë Miro\nAcorn Forge, Zoë Miro"
    people, companies = [0.0] * len(text), [0.0] * len(text)
    _fill(
        text,
        people,
        companies,
        [("Zoë", "P", 0.9), ("Miro", "P", 0.9), ("Acorn", "C", 0.8), ("Forge", "C", 0.8)],
    )
    monkeypatch.setattr(resolver, "_scores", lambda _: (people, companies))
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.name"]) == {}
    vault = TokenVault()
    hidden = SemanticTokenizer(vault, [resolver]).tokenize(text)
    assert TOKEN.sub("#", hidden) == "#\n#, #"
    assert TOKEN.sub(lambda m: vault.value_of(m.group()), hidden) == text
    assert len(vault.known_values()) == 2


def test_model_errors_stop_tokenization_without_echoing_text(monkeypatch):
    resolver = LocalNameResolver.__new__(LocalNameResolver)
    resolver._strict_rules = None

    def fail(text):
        raise ValueError(text)

    monkeypatch.setattr(resolver, "_scores", fail)
    assert list(resolver.find("")) == []
    with pytest.raises(VaultResolverError) as caught:
        SemanticTokenizer(TokenVault(), [resolver]).tokenize("invented input")
    assert "invented input" not in str(caught.value)


def test_refuse_unexpected_model_bytes(tmp_path):
    asset = tmp_path / "weights"
    digest = hashlib.sha256(b"expected").hexdigest()
    asset.write_bytes(b"expected")
    assert _checked(asset, digest) == b"expected"
    asset.write_bytes(b"changed")
    with pytest.raises(VaultResolverError):
        _checked(asset, digest)


def test_strict_rules_are_merged_into_find(monkeypatch):
    text = "Order 9876543210123 was delivered on 12/31/2027."
    resolver = LocalNameResolver.__new__(LocalNameResolver)
    resolver._strict_rules = PatternResolver([*DEFAULT_PATTERNS, *AMOUNT_PATTERNS], strict=True)
    zeros = [0.0] * len(text)
    monkeypatch.setattr(resolver, "_scores", lambda _: (zeros, zeros))
    expected = list(resolver._strict_rules.find(text))
    assert expected
    assert resolver.find(text) == expected


def test_strict_rules_can_be_turned_off(monkeypatch):
    resolver = LocalNameResolver.__new__(LocalNameResolver)
    resolver._strict_rules = None
    text = "Order 9876543210123 was delivered on 12/31/2027."
    zeros = [0.0] * len(text)
    monkeypatch.setattr(resolver, "_scores", lambda _: (zeros, zeros))
    assert list(resolver.find(text)) == []


def test_context_rules_are_narrow():
    text = (
        'security answer "pumpernickel". Card valid to O9 / 3O. It goes out of date '
        "june of next year. SWIFT gpi\nfrom NBSTAEAD. A licence expires 05/02/2029."
    )
    assert [(text[f.start : f.end], f.kind) for f in _context_findings(text)] == [
        ("pumpernickel", "SECRET"),
        ("O9 / 3O", "CARDINFO"),
        ("june of next year", "CARDINFO"),
        ("NBSTAEAD", "BIC"),
    ]
