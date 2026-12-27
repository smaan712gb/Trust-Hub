"""Synthetic documents only. No model downloads, weights, or GPU required."""

from __future__ import annotations

import hashlib

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import dialogue_names as dn
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokenizer import SemanticTokenizer
from trusthub.vault.tokens import TOKEN, TokenVault


def _span(text, token, person=0.97, org=0.0):
    i = text.index(token)
    return i, i + len(token), person, org


def _readings(text, hits):
    return [(span.kind, text[span.start : span.end]) for span in dn._parts(text, hits)]


def test_original_offsets_after_unicode_subwords():
    text = "🕚 Élodie M. O’Neal‑Béry, on Tuesday."
    pieces = [_span(text, s) for s in ("lod", "M.", "Neal")]
    assert _readings(text, [pieces, [], []]) == [("PERSON", "Élodie M. O’Neal‑Béry")]


def test_duplicate_window_is_one_vote():
    text = "budget increased"
    one = _span(text, "budget", 0.35)
    assert not _readings(text, [[one] * 7, [], []])
    assert _readings(text, [[one], [one], []]) == [("PERSON", "budget")]


def test_separate_sentences_and_labels():
    text = "From: Hal. Ivy\nManager: Rina"
    pieces = [_span(text, s) for s in ("From", "Hal", "Ivy", "Manager", "Rina")]
    assert _readings(text, [pieces, [], []]) == [
        ("PERSON", "Hal"),
        ("PERSON", "Ivy"),
        ("PERSON", "Rina"),
    ]


def test_particles_and_company_suffix():
    text = "Eva van der Meir at Rocky Field Ltd."
    people = [_span(text, s) for s in ("Eva", "Meir")]
    work = [_span(text, s, 0, 0.94) for s in ("Rocky", "Field")]
    assert _readings(text, [people + work, [], []]) == [
        ("PERSON", "Eva van der Meir"),
        ("ORG", "Rocky Field Ltd."),
    ]


def test_lowercase_speaker_and_weak_salutation():
    text = "[09:15] mae: hi rohan\nmae: thanks"
    pieces = [_span(text, "mae", 0.27), _span(text, "rohan", 0.09)]
    assert _readings(text, [[], pieces, []]) == [
        ("PERSON", "mae"),
        ("PERSON", "rohan"),
        ("PERSON", "mae"),
    ]
    # No cross-document cache of speakers.
    assert _readings("mae: next call", [[], [], []]) == []


def test_no_names_from_capitalization_alone():
    assert not _readings("Open Enrollment on Tuesday, Please Call.", [[], [], []])


def test_no_votes_for_punctuation_or_whitespace():
    text = "Call | Hold"
    assert not _readings(text, [[_span(text, " | ")], [], []])


def test_malformed_installation(tmp_path):
    file = tmp_path / "tokenizer.json"
    file.write_bytes(b"unrelated data")
    with pytest.raises(VaultResolverError):
        dn._read(file, hashlib.sha256(b"expected").hexdigest())
    with pytest.raises(VaultResolverError) as error:
        dn.DialogueNameResolver(tmp_path)
    assert str(tmp_path) not in str(error.value)


def test_missing_encoder_cannot_silently_drop_a_vote():
    with pytest.raises(VaultResolverError):
        dn._parts("hello", [[], []])


def test_failure_does_not_echo_document(monkeypatch):
    class Broken:
        def __init__(self, path, spec):
            pass

        def spans(self, text):
            raise ValueError(text)

    monkeypatch.setattr(dn, "_Encoder", Broken)
    model = dn.DialogueNameResolver(".")
    assert isinstance(model, SensitivityResolver)
    assert model.find("\t  \n") == []
    assert model.classify_fields(["$.label"]) == {}
    with pytest.raises(VaultResolverError) as error:
        model.find("The example contents")
    assert "example contents" not in str(error.value)
    assert error.value.__suppress_context__


def test_lossless_vault_roundtrip(monkeypatch):
    class Encoder:
        def __init__(self, path, spec):
            pass

        def spans(self, text):
            yield _span(text, "Phil")
            yield _span(text, "Dias")

    monkeypatch.setattr(dn, "_Encoder", Encoder)
    model = dn.DialogueNameResolver(".")
    vault = TokenVault()
    text = "🙂 Phil Dias, keep the rest of this line."
    masked = SemanticTokenizer(vault, [model]).tokenize(text)
    assert "Phil" not in masked and "Dias" not in masked
    assert masked.endswith(", keep the rest of this line.")
    assert TOKEN.sub(lambda m: vault.value_of(m.group()), masked) == text
