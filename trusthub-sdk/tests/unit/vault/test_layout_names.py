"""Resolver behavior without downloads. The final integration test is opt-in."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from trusthub.exceptions import VaultResolverError
from trusthub.vault import SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault import layout_names as names


def piece(text: str, seed: str, p: float = 0.91, org: float = 0.01) -> names._Piece:
    a = text.index(seed)
    return names._Piece(a, a + len(seed), p, org)


def spans(text: str, *pieces: names._Piece) -> list[str]:
    out = names._decode(text, list(pieces))
    assert all(0 <= x.start < x.end <= len(text) for x in out)
    assert all(a.end <= b.start for a, b in zip(out, out[1:], strict=False))
    return [text[x.start : x.end] for x in out]


@pytest.mark.parametrize(
    ("value", "seed"),
    [
        ("A. Kevara-Lynn", "evar"),
        ("Jordana I. Sávol", "Sá"),
        ("Emile O’Dorsen", "Dors"),
        ("Sa\u0301via del Monte", "Sa"),
        ("Júliä‑Claire de Klerk", "Claire"),
        ("Marcello Nuñez Jr", "ñez"),
    ],
)
def test_part_of_a_word_supports_the_complete_name(value: str, seed: str) -> None:
    text = "🌿  Client: " + value + " sent a note."
    assert spans(text, piece(text, seed)) == [value]


def test_organization_and_ownership() -> None:
    text = "I called Alderfork & Gold Glass's director."
    out = names._decode(text, [piece(text, "derfo", 0.02, 0.95)])
    assert [(f.kind, text[f.start : f.end]) for f in out] == [("ORG", "Alderfork & Gold Glass")]


def test_two_people_are_not_one_identity() -> None:
    text = "To: Lyssa Vilen and Garen Carnon"
    assert spans(text, piece(text, "Lyssa"), piece(text, "Carnon")) == [
        "Lyssa Vilen",
        "Garen Carnon",
    ]


def test_boundaries_do_not_swallow_fields_or_other_rows() -> None:
    text = "Zelda Orr|West\nDarrin Doe,Open\nKellin group@example.org"
    assert spans(
        text, piece(text, "Orr"), piece(text, "Darrin"), piece(text, "Kellin"), piece(text, "group")
    ) == ["Zelda Orr", "Darrin Doe", "Kellin"]


def test_columns_require_context() -> None:
    text = "  12  Havora Quist    18\n  54  Senior Inspector    20"
    assert spans(text, piece(text, "Ha", 0.012), piece(text, "vora", 0.018)) == ["Havora Quist"]


def test_weak_lowercase_spans_need_local_evidence() -> None:
    text = "greetings. miella, noted. daughter: sylvetta"
    assert spans(text, piece(text, "miella", 0.16), piece(text, "sylvetta", 0.16)) == ["sylvetta"]


def test_empty_and_unrelated_words() -> None:
    for text in (
        "",
        "North District News",
        "14:55 Done",
        "Customer: Due Today",
        "https://example.test/Ryan",
        "Option44",
        "name = ",
    ):
        assert spans(text) == []
    text = "Subject: Week 3\nPlease reply by Monday."
    assert spans(text, piece(text, "Subject"), piece(text, "Monday")) == []


def test_local_contract_and_reversible_repeats(monkeypatch: pytest.MonkeyPatch) -> None:
    class Stub:
        def pieces(self, text: str) -> list[names._Piece]:
            return [piece(text, "Solven")]

    monkeypatch.setattr(names, "_Encoder", lambda folder, threads: Stub())
    detector = names.LayoutNameResolver(".")
    assert isinstance(detector, SensitivityResolver)
    assert detector.classify_fields(["body"]) == {}
    assert list(detector.find("   \n")) == []
    text = "Client: Myra Solven. Remind Myra Solven tomorrow."
    vault = TokenVault()
    safe = SemanticTokenizer(vault, [detector]).tokenize(text)
    assert "Myra" not in safe and "Solven" not in safe
    assert list(vault.known_values()) == [("PERSON", "Myra Solven")]
    assert safe.count(vault.token_for("PERSON", "Myra Solven")) == 2


def test_no_partially_processed_result_on_backend_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class Broken:
        def pieces(self, text: str) -> list[names._Piece]:
            raise RuntimeError("could not read " + text)

    monkeypatch.setattr(names, "_Encoder", lambda folder, threads: Broken())
    detector = names.LayoutNameResolver(".")
    with pytest.raises(VaultResolverError, match="Local name detection failed") as error:
        SemanticTokenizer(TokenVault(), [detector]).tokenize("Vara Corrin")
    assert "Vara" not in str(error.value)


def test_check_local_files_before_importing_backends(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="thread"):
        names.LayoutNameResolver(tmp_path, threads=0)
    with pytest.raises(FileNotFoundError):
        names.LayoutNameResolver(tmp_path)
    (tmp_path / "config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="config.json"):
        names.LayoutNameResolver(tmp_path)


@pytest.mark.skipif(not os.environ.get("TRUSTHUB_NAMES_DIR"), reason="needs pinned local model")
def test_real_cpu_model_across_windows() -> None:
    resolver = names.LayoutNameResolver(os.environ["TRUSTHUB_NAMES_DIR"])
    text = (
        "Contact: Gilda Farrier.\n"
        + ("Please send the details tomorrow. " * 160)
        + "\nClient: Talina Winslow\n"
    )
    vault = TokenVault()
    result = SemanticTokenizer(vault, [resolver]).tokenize(text)
    for word in ("Gilda", "Farrier", "Talina", "Winslow"):
        assert word not in result
    assert "send the details tomorrow" in result
    assert resolver._encoder.session.get_providers() == ["CPUExecutionProvider"]


def test_audit_independent_of_seeing_any_substring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks"))
    from name_coverage import coverage, marked

    vault = TokenVault()
    source = "Kolia Vexford called Kolia Vexford."
    token = vault.token_for("PERSON", "Kolia")
    mask = marked(source, source.replace("Kolia", token), vault)
    result = coverage(source, [{"kind": "PERSON", "value": "Kolia Vexford"}], mask)
    assert result["occurrences"] == 2 and result["complete"] == 0
    assert result["covered_occurrences"] == 0
    result = coverage("alala", [{"kind": "PERSON", "value": "ala"}], bytearray([1, 1, 1, 0, 0]))
    assert result["occurrences"] == 2 and result["covered_occurrences"] == 1
    assert result["complete"] == 0
    with pytest.raises(ValueError, match="round trip"):
        marked("message", "different", vault)
    with pytest.raises(ValueError, match="missing"):
        coverage("ABC", [{"kind": "ORG", "value": "XYZ"}], bytearray(3))
