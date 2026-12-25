"""Invented contact names only. No weight download, even in the integration test."""

import os

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    Finding,
    PatternResolver,
    SemanticTokenizer,
    SensitivityResolver,
    TokenVault,
)
from trusthub.vault.offline_names import OfflineNameResolver, _decode, _read_checked, _Word
from trusthub.vault.tokens import TOKEN


@pytest.mark.parametrize("connector", ["at", "At", "AT"])
def test_no_list_needed_and_weak_preposition_kept(monkeypatch, connector):
    text = f"Iona Marchen {connector} Blueberry Whistle"
    words = [
        _Word(0, 4, 0.8, 0),
        _Word(5, 12, 0.9, 0),
        _Word(13, 15, 0.008, 0),
        _Word(16, 25, 0, 0.004),
        _Word(26, 33, 0, 0.006),
    ]
    names = object.__new__(OfflineNameResolver)
    monkeypatch.setattr(names, "_score", lambda _: words)
    assert isinstance(names, SensitivityResolver)
    assert names.classify_fields(["$.owner"]) == {}
    vault = TokenVault()
    output = SemanticTokenizer(vault, [names]).tokenize(text)
    assert TOKEN.sub("_", output) == f"_ {connector} _"
    assert set(vault.known_values()) == {("PERSON", "Iona Marchen"), ("ORG", "Blueberry Whistle")}
    assert TOKEN.sub(lambda m: vault.value_of(m.group()), output) == text


def test_weak_evidence_stops_at_one_neighbour_and_at_a_line_break():
    text = "D. Arlen wrote again\nMarin"
    words = [
        _Word(0, 1, 0.004, 0),
        _Word(3, 8, 0.9, 0),
        _Word(9, 14, 0.0001, 0),
        _Word(15, 20, 0.004, 0),
        _Word(21, 26, 0.9, 0),
    ]
    assert list(_decode(text, words)) == [
        Finding(0, 8, "PERSON", "offline-names"),
        Finding(21, 26, "PERSON", "offline-names"),
    ]
    assert not list(_decode("A B C", [_Word(i, i + 1, 0.003, 0) for i in (0, 2, 4)]))
    weak = [_Word(i, i + 1, 0.003, 0) for i in (2, 4)]
    assert list(_decode("A B C", [_Word(0, 1, 0.7, 0), *weak])) == [
        Finding(0, 3, "PERSON", "offline-names")
    ]


def test_files_checked_before_use(tmp_path):
    path = tmp_path / "tokenizer.json"
    with pytest.raises(VaultResolverError, match="Cannot read"):
        _read_checked(path, "0" * 64)
    path.write_bytes(b"wrong artifact")
    with pytest.raises(VaultResolverError, match="Unexpected content"):
        _read_checked(path, "0" * 64)
    with pytest.raises(ValueError, match="threads"):
        OfflineNameResolver(tmp_path, threads=0)


def test_refuses_inference_errors_without_echoing_text(monkeypatch):
    def fail(text):
        raise RuntimeError(text)

    names = object.__new__(OfflineNameResolver)
    monkeypatch.setattr(names, "_score", fail)
    assert names.find("") == []
    with pytest.raises(VaultResolverError) as error:
        SemanticTokenizer(TokenVault(), [names]).tokenize("Call Iona Marchen")
    assert "Iona" not in str(error.value)


def test_window_offsets_and_wordpieces_without_weights():
    np = pytest.importorskip("numpy")
    from types import SimpleNamespace

    text = "🌲 Zoë Maret-Clare, now in touch with D. Avel."
    # A subword at the end of one window, another score on the
    # overlapping next window, then a name beyond the first window.
    offsets = [[(0, 0), (1, 4), (5, 7)], [(1, 4), (5, 7), (36, 38), (39, 43)]]
    windows = [
        SimpleNamespace(ids=[i] * len(chunk), offsets=chunk) for i, chunk in enumerate(offsets)
    ]
    windows[0].overflowing = [windows[1]]

    def infer(outputs, inputs):
        assert outputs == ["logits"]
        ids = inputs["input_ids"]
        assert np.all(inputs["attention_mask"] == 1)
        scores = np.zeros((*ids.shape, 59), dtype=np.float32)
        scores[:, :, 0] = 20
        if ids[0, 0] == 0:
            scores[0, 1, 41] = 30
        else:
            scores[0, 1:, 42] = 30
        return [scores]

    names = object.__new__(OfflineNameResolver)
    names._tokenizer = SimpleNamespace(encode=lambda _: windows[0])
    names._session = SimpleNamespace(run=infer)
    assert [text[f.start : f.end] for f in names.find(text)] == ["Zoë Maret-Clare", "D. Avel"]

    # Do not silently continue with an invalid prediction.
    names._session = SimpleNamespace(run=lambda *_: [np.full((1, 3, 59), np.nan)])
    with pytest.raises(VaultResolverError):
        names.find(text)


def test_real_cpu_model_when_supplied():
    model = os.environ.get("TRUSTHUB_TEST_NAME_MODEL")
    if not model:
        pytest.skip("Supply the pinned local model to run this test")
    names = OfflineNameResolver(model)
    note = "my name is lucca ferri and i work for Tide Orchard Bakery."
    patterns = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    assert SemanticTokenizer(TokenVault(), [patterns]).tokenize(note) == note
    masked = SemanticTokenizer(TokenVault(), [patterns, names]).tokenize(note)
    assert TOKEN.sub("_", masked) == "my name is _ and i work for _."

    text = "🌲 D. Delamire wants to meet Zoë Vaillancourt tomorrow."
    text += " The sample was returned." * 290
    text += " Ask Livia Paxton at Blueberry Whistle Ltd to call."
    vault = TokenVault()
    output = SemanticTokenizer(vault, [names]).tokenize(text)
    for name in ("Delamire", "Vaillancourt", "Livia", "Paxton", "Blueberry", "Whistle"):
        assert name not in output
    assert TOKEN.sub(lambda m: vault.value_of(m.group()), output) == text
    assert not names.find("The order has shipped. Thank you.")
