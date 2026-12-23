"""Only invented strings. The default tests make no downloads and require no model files."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokens import TOKEN


@pytest.fixture(scope="module", autouse=True)
def dependencies():
    for package in ("numpy", "tokenizers", "onnxruntime"):
        pytest.importorskip(package)


def test_missing_local_files_and_wrong_revision(tmp_path):
    from trusthub.vault._name_models import MODELS, verified_bytes
    from trusthub.vault.offline_names import OfflineNameResolver

    with pytest.raises(VaultResolverError):
        OfflineNameResolver(tmp_path)
    path = tmp_path / MODELS[0].slug / "tokenizer.json"
    path.parent.mkdir()
    path.write_bytes(b"not the pinned data")
    with pytest.raises(VaultResolverError, match="version"):
        verified_bytes(path, MODELS[0].tokenizer_sha256)
    with pytest.raises(VaultResolverError):
        OfflineNameResolver(tmp_path)


def test_no_fallback_or_document_in_inference_errors(monkeypatch, tmp_path):
    from trusthub.vault import offline_names

    class BrokenEncoder:
        def scores(self, text):
            raise RuntimeError(text)

    monkeypatch.setattr(offline_names, "Encoder", lambda *_: BrokenEncoder())
    resolver = offline_names.OfflineNameResolver(tmp_path)
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.something"]) == {}
    assert resolver.find(" 123. !") == []
    assert resolver.find("") == []
    text = "Contact invented person Fiera Morvilla."
    with pytest.raises(VaultResolverError) as error:
        SemanticTokenizer(TokenVault(), [resolver]).tokenize_text(text)
    assert str(error.value) == "Local name detection failed"
    assert text not in repr(error.value)


def test_layout_does_not_continue_past_end_of_table():
    from trusthub.vault._name_spans import _structure

    text = "surname | given | qty\nremvo | auria | 4\n\nbook | foil | 2"
    assert _structure(text, -10) == {text.index("remvo"), text.index("auria")}
    text = "No  Name           Qty\n01  Auria Remvo    4\n02  Verli Nadro    6\n\nTotal"
    assert _structure(text, -10) == {text.index(s) for s in ("Auria", "Remvo", "Verli", "Nadro")}


def test_repeated_speakers_and_ordinary_roles():
    from trusthub.vault._name_spans import _structure

    text = "torlo: hello\nivarri: yes\ntorlo: thanks\nivarri: bye"
    assert _structure(text, -10) == {
        0,
        text.index("ivarri"),
        text.rindex("torlo"),
        text.rindex("ivarri"),
    }
    assert _structure("User: hi\nSupport: yes\nUser: bye\nSupport: ok", -10) == set()


def test_join_initials_without_swallowing_surrounding_words():
    import numpy as np

    from trusthub.vault._name_features import WORD
    from trusthub.vault._name_spans import spans

    text = "New: Dr. Vierra K. O’Dael  Pending"
    words = list(WORD.finditer(text))
    margins = np.asarray([-8, 1, 3, -5, 4, -7], float)
    hits = list(spans(text, words, np.zeros(len(words), bool), margins))
    assert [(text[h.start : h.end], h.kind) for h in hits] == [("Vierra K. O’Dael", "PERSON")]


@pytest.fixture(scope="module")
def offline(dependencies):
    root = os.environ.get("TRUSTHUB_NAME_MODELS")
    if not root:
        pytest.skip("Set TRUSTHUB_NAME_MODELS to run with the six local files")
    from trusthub.vault.offline_names import OfflineNameResolver

    def no_connection(*args, **kwargs):
        pytest.fail("Attempt to connect during local inference")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", no_connection)
        patch.setattr(socket, "getaddrinfo", no_connection)
        yield OfflineNameResolver(Path(root))


def test_unicode_offsets_and_business_names(offline):
    text = "🌿 Checked by Éva Norrill and Rowan Virella."
    assert [(text[h.start : h.end], h.kind) for h in offline.find(text)] == [
        ("Éva Norrill", "PERSON"),
        ("Rowan Virella", "PERSON"),
    ]
    text = "She called Red Lantern Felt LLC yesterday."
    assert [(text[h.start : h.end], h.kind) for h in offline.find(text)] == [
        ("Red Lantern Felt LLC", "ORG")
    ]


@pytest.mark.parametrize(
    "text",
    [
        "The boxes arrived on Monday, please file the receipt.",
        "Your order is ready.\nApproved",
    ],
)
def test_ordinary_prose(offline, text):
    assert offline.find(text) == []


def test_no_list_and_round_trip(offline):
    text = "Report prepared by Jo-Lee Arveth."
    patterns = PatternResolver(strict=True)
    assert "Jo-Lee Arveth" in SemanticTokenizer(TokenVault(), [patterns]).tokenize_text(text)
    vault = TokenVault()
    marked = SemanticTokenizer(vault, [patterns, offline]).tokenize_text(text)
    assert "Jo-Lee" not in marked and "Arveth" not in marked
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), marked) == text


def test_name_across_window_and_at_end(offline):
    start = "Call " * 251 + "by "
    name = "Rowan Virella"
    text = (
        start + name + " today. " + "New request from the client. " * 165 + name + " signed today."
    )
    for model in offline._models:
        # The first occurrence crosses the 254-content-token boundary.
        encode = model.tokenizer.encode
        assert len(encode(start, add_special_tokens=False).ids) < 254
        assert len(encode(start + name, add_special_tokens=False).ids) > 254
        assert model.scores(text)[text.rindex(name) :].max() > 0.5
    covered = [(hit.start, hit.end) for hit in offline.find(text)]
    for pos in (text.index(name), text.rindex(name)):
        assert (pos, pos + len(name)) in covered
