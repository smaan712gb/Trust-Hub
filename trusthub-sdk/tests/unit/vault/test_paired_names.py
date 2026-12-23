"""Made-up examples for the opt-in, CPU-only name finder."""

import os
from pathlib import Path

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault import paired_names as names
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokens import TOKEN


def simulated(
    monkeypatch: pytest.MonkeyPatch,
    predictions: dict[tuple[str, str], tuple[float, float]],
) -> names.PairedNameResolver:
    """Use independent word votes, without model packages or any names on file."""

    class Tagger:
        def __init__(self, directory: Path, size: str) -> None:
            self.size = size

        def score(self, text: str, words: list[names._Word]) -> list[tuple[float, float]]:
            return [predictions.get((w.text, self.size), (0.0, 0.0)) for w in words]

    monkeypatch.setattr(names, "_Tagger", Tagger)
    return names.PairedNameResolver(Path("."))


def test_name_not_on_file_round_trips_with_original_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = simulated(
        monkeypatch,
        {
            ("Élise", "small"): (0.97, 0.0),
            ("O’Dell-Rosso", "base"): (0.95, 0.0),
            ("Quillmere", "base"): (0.0, 0.98),
            ("Works", "small"): (0.0, 0.9),
        },
    )
    text = "📅 Patient: Élise O’Dell-Rosso\nVendor: Quillmere Works LLC"
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.description"]) == {}
    assert [(text[f.start : f.end], f.kind) for f in resolver.find(text)] == [
        ("Élise O’Dell-Rosso", "PERSON"),
        ("Quillmere Works LLC", "ORG"),
    ]
    vault = TokenVault()
    masked = SemanticTokenizer(vault, [resolver]).tokenize_text(text)
    assert TOKEN.sub("…", masked) == "📅 Patient: …\nVendor: …"
    assert TOKEN.sub(lambda m: vault.value_of(m[0]) or m[0], masked) == text


def test_initials_particles_and_speaker_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = simulated(
        monkeypatch,
        {
            ("Novieri", "small"): (0.9, 0.0),
            ("Maren", "base"): (0.97, 0.0),
            ("Temre", "small"): (0.83, 0.0),
            ("orin", "base"): (0.18, 0.0),
        },
    )
    text = "Signed by V. Novieri and Maren de Temre.\norin: done"
    assert [text[f.start : f.end] for f in resolver.find(text)] == [
        "V. Novieri",
        "Maren de Temre",
        "orin",
    ]


def test_ordinary_text_and_empty_input_do_not_generate_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = simulated(monkeypatch, {("Invoice", "base"): (0.0, 0.3)})
    for t in ("", "  123 ", "Invoice: Order Number\nTotal Units: 3"):
        assert list(resolver.find(t)) == []


def test_missing_or_modified_files_fail_before_inference(tmp_path: Path) -> None:
    with pytest.raises(VaultResolverError):
        names.PairedNameResolver(tmp_path)
    for size in ("base", "small"):
        path = tmp_path / size
        path.mkdir()
        for filename in ("tokenizer.json", "model_quantized.onnx"):
            (path / filename).write_bytes(b"modified")
    with pytest.raises(VaultResolverError, match="checksum"):
        names.PairedNameResolver(tmp_path)


def test_inference_error_stops_tokenization_without_echoing_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken:
        def __init__(self, directory: Path, size: str) -> None:
            self.size = size

        def score(self, text: str, words: list[names._Word]) -> list[tuple[float, float]]:
            if self.size == "base":
                raise RuntimeError(text)
            return [(0.99, 0.0)] * len(words)

    monkeypatch.setattr(names, "_Tagger", Broken)
    vault = TokenVault()
    tokenizer = SemanticTokenizer(vault, [names.PairedNameResolver(Path("."))])
    with pytest.raises(VaultResolverError) as caught:
        tokenizer.tokenize_text("Signed: Tay Rillford")
    assert "Rillford" not in str(caught.value)
    assert caught.value.__context__ is None
    assert not list(vault.known_values())


def test_inverted_name_initial_and_separate_people(monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = simulated(
        monkeypatch,
        {
            ("VARDEN", "small"): (0.95, 0.0),
            ("TAI", "base"): (0.24, 0.0),
            ("J", "small"): (0.87, 0.0),
            ("Mirela’s", "base"): (0.99, 0.0),
            ("Liam", "small"): (0.94, 0.0),
        },
    )
    text = "Name: VARDEN, TAI J.\nMirela’s request and Liam agree."
    assert [text[f.start : f.end] for f in resolver.find(text)] == [
        "VARDEN, TAI J.",
        "Mirela",
        "Liam",
    ]


def test_conjunction_does_not_cross_a_line_or_absorb_a_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resolver = simulated(
        monkeypatch,
        {
            ("Vallent", "base"): (0.0, 0.91),
            ("Ariel", "base"): (0.96, 0.0),
        },
    )
    text = "Vallent and Finch\nSender Ariel\nVallent and\nReceiver\nVallent and Customer"
    assert [text[f.start : f.end] for f in resolver.find(text)] == [
        "Vallent and Finch",
        "Ariel",
        "Vallent",
        "Vallent",
    ]


def test_short_result_cannot_silently_skip_words(monkeypatch: pytest.MonkeyPatch) -> None:
    resolver = simulated(monkeypatch, {})
    monkeypatch.setattr(resolver._taggers[0], "score", lambda *args: [])
    with pytest.raises(VaultResolverError):
        resolver.find("Two Words")


@pytest.mark.skipif(not os.getenv("TINYLENS_DIR"), reason="requires local model files")
def test_real_models_read_past_the_first_window() -> None:
    resolver = names.PairedNameResolver(Path(os.environ["TINYLENS_DIR"]))
    text = " ".join(["The box was delivered."] * 175) + "\nCustomer name: Mirella Varenton."
    masked = SemanticTokenizer(TokenVault(), [resolver]).tokenize_text(text)
    assert "Mirella" not in masked and "Varenton" not in masked
