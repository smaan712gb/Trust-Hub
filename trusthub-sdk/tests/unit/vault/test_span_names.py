"""Invented names only. The mechanics do not need the optional model packages."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import PatternResolver, SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault.span_names import SpanNameResolver, _verified, _windows
from trusthub.vault.tokens import TOKEN


class _Stub(SpanNameResolver):
    def __init__(self, scores):
        self.scores = scores

    def _score(self, text, words):
        assert len(words) == len(self.scores)
        return self.scores


@pytest.mark.parametrize("n", [1, 31, 32, 33, 128, 383, 384, 385, 703, 704, 705, 1407, 4097])
def test_windows_never_drop_a_piece_or_emit_one_twice(n):
    pieces = list(range(n))
    stitched = []
    for ids, keep in _windows([-1, *pieces, -2]):
        assert (ids[0], ids[-1]) == (-1, -2)
        assert len(ids) <= 386
        stitched.extend(ids[keep])
    assert stitched == pieces


def test_small_initials_and_a_lowercase_surname_particle_stay_in_the_name():
    text = "📦 Ask L. de Brénot at Wharf & Loom."
    outside = [0, 0, 0, 0, 0]
    resolver = _Stub([
        outside, [0, 0, 0, 0, 1], [0, 0, 0, 1, 1], [1, 1, 0, 1, 0],
        outside, [1, 0, 1, 0, 1], [1, 0, 1, 1, 0],
    ])
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.name"]) == {}
    assert [(f.kind, text[f.start:f.end]) for f in resolver.find(text)] == [
        ("PERSON", "L. de Brénot"), ("ORG", "Wharf & Loom"),
    ]
    vault = TokenVault()
    encoded = SemanticTokenizer(vault, [resolver]).tokenize(text)
    assert TOKEN.sub("_", encoded) == "📦 Ask _ at _."
    assert TOKEN.sub(lambda m: vault.value_of(m[0]), encoded) == text


@pytest.mark.parametrize("separator", ["\n", "\r\n", " | ", ": ", "; "])
def test_independent_fields_cannot_merge_across_a_separator(separator):
    text = "Evelle" + separator + "Oakmere"
    resolver = _Stub([[1, 1, 0, 0, 1], [1, 0, 1, 1, 0]])
    assert [text[f.start:f.end] for f in resolver.find(text)] == ["Evelle", "Oakmere"]


@pytest.mark.parametrize("suffix", [" LLC", " Supply, LLC", ", Ltd", " Works GmbH"])
def test_legal_form_only_extends_an_org_and_never_duplicates_a_finding(suffix):
    text = "Norwall" + suffix
    positive = [1, 0, 1, 0, 0]
    weak = [0] * 5
    scores = [positive] + [weak] * (len(text.split()) - 2) + [positive]
    assert [(f.start, f.end) for f in _Stub(scores).find(text)] == [(0, len(text))]
    assert not _Stub([weak] * len(scores)).find(text)


@pytest.mark.parametrize(
    "gap, size", [("\n", 2), (" | ", 2), (":", 2), (" has ", 3), (", Next ", 3)]
)
def test_legal_form_stays_in_its_own_field(gap, size):
    text = "Norwall" + gap + "LLC"
    scores = [[1, 0, 1, 0, 0]] + [[0] * 5] * (size - 1)
    assert [text[f.start:f.end] for f in _Stub(scores).find(text)] == ["Norwall"]


def test_code_point_offsets_include_combining_accents_after_non_latin_text():
    text = "备注 📋 Nori\u0301n O’Dell"
    scores = [[0] * 5, [1, 1, 0, 0, 1], [1, 1, 0, 1, 0]]
    assert [text[f.start:f.end] for f in _Stub(scores).find(text)] == ["Nori\u0301n O’Dell"]


def test_field_hint_requires_a_link_and_capitals_and_a_whole_label():
    pair = [[0.08, 0, 0.08, 0, 1], [0, 0, 0, 1, 0]]
    resolver = _Stub([[0] * 5, *pair])
    text = "Supplier: Larkfell Goods"
    assert [text[f.start:f.end] for f in resolver.find(text)] == ["Larkfell Goods"]
    assert not resolver.find("Supplier: Pending assignment")
    assert not resolver.find("Notes: Larkfell Goods")
    assert not _Stub([[0] * 5] * 2 + pair).find("File name: Work Plan")
    assert not _Stub([[0] * 5, [0.08, 0, 0.08, 0, 0]]).find("Supplier: Pending")


def test_empty_text_and_weak_links_are_not_evidence_of_a_name():
    assert not _Stub([]).find("… !")
    assert not _Stub([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0]]).find("due today")


def test_inference_failure_stops_tokenization_without_echoing_the_input():
    class Broken(_Stub):
        def _score(self, text, words):
            raise ValueError(text)

    resolver = Broken([])
    with pytest.raises(VaultResolverError) as err:
        SemanticTokenizer(TokenVault(), [resolver]).tokenize("A private note about Zale.")
    assert "Zale" not in str(err.value)
    with pytest.raises(VaultResolverError, match="Split"):
        resolver.find("z" * 32769)


def test_wrong_model_is_rejected_before_parsing(tmp_path):
    (tmp_path / "mini").mkdir()
    (tmp_path / "mini" / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="Wrong local asset"):
        _verified(tmp_path, "mini/tokenizer.json")


def test_installed_models_hide_complete_values_and_leave_the_sentence_readable():
    directory = os.getenv("SPAN_NAME_MODELS")
    if not directory:
        pytest.skip("Fit the optional local heads and set SPAN_NAME_MODELS")
    resolver = SpanNameResolver(Path(directory))
    text = "Please ask Juna Fellwood at Cindermere Mills to sign."
    strict = PatternResolver(strict=True)
    assert SemanticTokenizer(TokenVault(), [strict]).tokenize(text) == text
    vault = TokenVault()
    encoded = SemanticTokenizer(vault, [strict, resolver]).tokenize(text)
    assert TOKEN.sub("_", encoded) == "Please ask _ at _ to sign."
    assert TOKEN.sub(lambda m: vault.value_of(m[0]), encoded) == text
    assert not resolver.find("There is no update. We can check again on Monday.")
    card = "Name: Estella Dervane\nCompany: Birchfen Machine Works LLC"
    assert [card[f.start:f.end] for f in resolver.find(card)] == [
        "Estella Dervane", "Birchfen Machine Works LLC",
    ]
