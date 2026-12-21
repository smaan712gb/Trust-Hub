"""Synthetic scores let CI exercise the resolver without model files or a network."""

import hashlib

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import LocalNameResolver, SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault.local_names import _checked, _names
from trusthub.vault.tokens import TOKEN


def test_reassemble_names_without_hiding_prose():
    text = "Dr. Zoë D. Lark-Smith’s invoice from Aster & Birch Studio, due tomorrow."
    people, companies = [0.0] * len(text), [0.0] * len(text)
    for scores, part, confidence in [
        (people, "Dr", 0.1),
        (people, "oë", 0.9),
        (people, "D.", 0.8),
        (people, "Lark", 0.7),
        (companies, "from", 0.01),
        (companies, "Aster", 0.9),
        (companies, "Birch", 0.8),
        (companies, "Stu", 0.005),
        (people, "tomorrow", 0.001),
    ]:
        i = text.index(part)
        scores[i : i + len(part)] = [confidence] * len(part)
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
    text = "Zoë Miro\nAcorn Forge, Zoë Miro"
    people, companies = [0.0] * len(text), [0.0] * len(text)
    people[text.index("Zoë")] = people[text.rindex("Zoë")] = 0.9
    people[text.index("Miro")] = people[text.rindex("Miro")] = 0.9
    companies[text.index("Acorn")] = companies[text.index("Forge")] = 0.8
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
