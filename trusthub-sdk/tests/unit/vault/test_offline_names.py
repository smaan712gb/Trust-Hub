"""Invented examples. No network, no customer data, no download at test time."""

import os
from importlib import import_module

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault.tokens import TOKEN

np = pytest.importorskip("numpy")
pytest.importorskip("tokenizers")
pytest.importorskip("onnxruntime")
# Skip only absent optional dependencies. A missing or broken resolver is a test failure.
names = import_module("trusthub.vault.offline_names")


def findings(text, scores):
    words = list(names._WORD.finditer(text))
    probs = np.zeros((len(words), 3), dtype=np.float32)
    probs[:, 0] = 1
    for i, word in enumerate(words):
        if word[0] in scores:
            person, org = scores[word[0]]
            probs[i] = [1 - person - org, person, org]
    return [(text[f.start : f.end], f.kind) for f in names._findings(text, words, probs)]


def test_titles_possessives_and_initials():
    assert findings("Dr. E. Durand-Bell’s request", {"Durand-Bell’s": (0.9, 0)}) == [
        ("E. Durand-Bell", "PERSON")
    ]


def test_business_and_person_on_separate_lines():
    text = "Sales: Lumen & Pike\nMaría O’Teal"
    assert findings(
        text, {"Lumen": (0, 0.9), "Pike": (0, 0.8), "María": (0.7, 0), "O’Teal": (0.9, 0)}
    ) == [("Lumen & Pike", "ORG"), ("María O’Teal", "PERSON")]


def test_explicit_name_field_preserves_offsets():
    assert findings("Contact: Hải Đăng Phan\nStatus: pending", {}) == [("Hải Đăng Phan", "PERSON")]
    assert findings("Name: One More hour of work.", {}) == []


def test_only_one_weak_neighbour():
    assert findings(
        "Nela Toven Special", {"Nela": (0.9, 0), "Toven": (0.03, 0), "Special": (0.03, 0)}
    ) == [("Nela Toven", "PERSON")]


def test_ordinary_words_and_codes():
    assert findings("Contact: pending. Route C2027", {"C2027": (0.8, 0)}) == []


def test_never_merge_across_columns_or_newlines():
    assert findings("Alta   Sol\nNoel", {k: (0.9, 0) for k in ("Alta", "Sol", "Noel")}) == [
        ("Alta", "PERSON"),
        ("Sol", "PERSON"),
        ("Noel", "PERSON"),
    ]


def test_pinned_files_are_checked_before_loading(tmp_path):
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    with pytest.raises(VaultResolverError, match="Unexpected"):
        names.OfflineNameResolver(tmp_path)


@pytest.mark.parametrize("defect", ["width", "scale", "nonfinite"])
def test_bad_calibration_rejected_before_inference(monkeypatch, tmp_path, defect):
    monkeypatch.setattr(names, "_Encoder", lambda folder: object())
    width = 512 + 3 * (len(names._shape("x")) + 2)
    mean, scale, weights = np.zeros(width), np.ones(width), np.zeros((width + 1, 2))
    if defect == "width":
        weights = weights[:-1]
    elif defect == "scale":
        scale[0] = 0
    else:
        mean[0] = np.nan
    np.savez(tmp_path / "names.npz", mean=mean, scale=scale, weights=weights)
    with pytest.raises(VaultResolverError, match="Invalid offline name calibration"):
        names.OfflineNameResolver(tmp_path)


def test_encoder_windows_cover_every_word_even_after_shrinking(monkeypatch):
    encoder = object.__new__(names._Encoder)
    monkeypatch.setattr(encoder, "_window", lambda ws: np.zeros((min(25, len(ws)), 512)))
    text = "Okay " * 415
    hits = np.zeros(415)
    for start, window in encoder.windows(list(names._WORD.finditer(text))):
        hits[start : start + len(window)] += 1
    assert hits.min() == 1 and hits.max() > 1


def test_resolver_failure_does_not_include_input():
    class Failing:
        def windows(self, words):
            raise RuntimeError(words[0].string)

    resolver = object.__new__(names.OfflineNameResolver)
    resolver._encoder = Failing()
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.message"]) == {}
    assert not list(resolver.find("   "))
    with pytest.raises(VaultResolverError) as error:
        list(resolver.find("Contact: Niko Vale"))
    assert "Niko" not in str(error.value)


def test_incomplete_windows_fail_closed():
    class Empty:
        def windows(self, words):
            return iter(())

    resolver = object.__new__(names.OfflineNameResolver)
    resolver._encoder = Empty()
    with pytest.raises(VaultResolverError):
        list(resolver.find("Any input"))


@pytest.fixture(scope="module")
def resolver():
    folder = os.environ.get("TRUSTHUB_NAME_MODEL_DIR")
    if not folder:
        pytest.skip("Set TRUSTHUB_NAME_MODEL_DIR to use a local, fitted model")
    return names.OfflineNameResolver(folder)


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Caller: Helene Muirfield. Vendor: Soleno Gateworks Ltd.",
            [("Helene Muirfield", "PERSON"), ("Soleno Gateworks Ltd", "ORG")],
        ),
        (
            "Email from María-Paz Zorilla, attorney at Alder & Mason Law LLP.",
            [("María-Paz Zorilla", "PERSON"), ("Alder & Mason Law LLP", "ORG")],
        ),
        (
            "Supplier: astral pipeworks ltd. Contact: elara vyne",
            [("astral pipeworks ltd", "ORG"), ("elara vyne", "PERSON")],
        ),
        ("The shipment is scheduled for Tuesday. Pack the six blue cartons.", []),
    ],
)
def test_local_model_and_round_trip(resolver, text, expected):
    assert [(text[f.start : f.end], f.kind) for f in resolver.find(text)] == expected
    vault = TokenVault()
    masked = SemanticTokenizer(vault, [resolver]).tokenize(text)
    for name, _ in expected:
        assert name not in masked
    assert TOKEN.sub(lambda m: vault.value_of(m[0]), masked) == text


def test_long_input_final_window(resolver):
    text = "Row: 22\n" * 110 + "\nContact: Rosalia Casterwyn\n"
    assert any(text[f.start : f.end] == "Rosalia Casterwyn" for f in resolver.find(text))


def test_repeated_names_after_unicode_and_crlf(resolver):
    name = "Hải Đăng Phan"
    text = f"📦\r\nContact: {name}\r\nName: {name}\r\n"
    spans = [(f.start, f.end) for f in resolver.find(text) if f.kind == "PERSON"]
    assert spans == [(i, i + len(name)) for i in (text.index(name), text.rindex(name))]
    vault = TokenVault()
    masked = SemanticTokenizer(vault, [resolver]).tokenize(text)
    assert "Hải" not in masked and "Đăng" not in masked and "Phan" not in masked
    assert TOKEN.sub(lambda m: vault.value_of(m[0]), masked) == text
