"""All examples are invented. Run the additional model tests with TRUSTHUB_RECORD_MODELS."""

from __future__ import annotations

import os
import socket
from collections.abc import Iterator
from pathlib import Path

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import Finding, PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault import record_privacy as guard
from trusthub.vault._record_tags import CONTACTS, RECORDS, Files, Span, Tagger
from trusthub.vault.tokens import TOKEN


class Fake:
    def __init__(self, root: Path, files: Files):
        self.contacts = files == CONTACTS

    def spans(self, text: str) -> Iterator[Span]:
        # Stand-in for a model that needs an isolated line.
        if self.contacts and text == "Béla Moraway signed.":
            yield Span(0, 12, "PERSON", 0.98)


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> guard.RecordPrivacyResolver:
    monkeypatch.setattr(guard, "Tagger", Fake)
    return guard.RecordPrivacyResolver(tmp_path)


def protect(resolver: PatternResolver, source: str) -> str:
    vault = TokenVault()
    output = SemanticTokenizer(vault, [resolver]).tokenize(source)
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), output) == source
    return TOKEN.sub(" ", output)


def test_row_view_uses_source_positions(stub: guard.RecordPrivacyResolver) -> None:
    source = "装运 17 📦\r\n\r\nBéla Moraway signed.\r\nEnd"
    found = [f for f in stub.find(source) if f.rule == "record-contact"]
    assert len(found) == 1
    assert source[found[0].start : found[0].end] == "Béla Moraway"
    assert protect(stub, source) == "装运 17 📦\r\n\r\n  signed.\r\nEnd"


def test_field_rules_keep_original_patterns(stub: guard.RecordPrivacyResolver) -> None:
    s = "Warranty claim CT-41-009514 is pending. Contact receipt@example.invalid."
    ordinary = list(PatternResolver().find(s))
    assert ordinary
    assert set(ordinary) <= set(stub.find(s))
    assert protect(stub, s) == "Warranty claim   is pending. Contact  ."
    assert not stub.classify_fields(["$.user"])


@pytest.mark.parametrize("sep", ["\t", "|", ",", ";"])
def test_headings_limit_ids_to_their_own_column(sep: str) -> None:
    header = sep.join(("item", "ssn_last4", "customer id"))
    row = sep.join(("7593", "  7061 ", "QX-0012"))
    s = header + "\r\n" + row + "\r\n\r\n" + row
    findings = list(guard._columns(s))
    assert [(f.kind, s[f.start : f.end]) for f in findings] == [
        ("SSN", "7061"),
        ("CUSTOMERID", "QX-0012"),
    ]
    assert all(f.end <= s.index("\r\n\r\n") for f in findings)


def test_quoted_and_irregular_rows_stop_column_inference() -> None:
    for row in ('"a,b",9356', "extra,9356,a"):
        assert not list(guard._columns(f"item,ssn_last4\n{row}\nnext,9654"))


def test_word_completion_keeps_the_whole_code() -> None:
    s = "Box RX-23-08971 closed."
    ix = s.index("23")
    result = list(guard._complete(s, [Finding(ix, ix + 2, "OTHERID", "example")]))
    assert [s[f.start : f.end] for f in result] == ["RX-23-08971"]


@pytest.mark.parametrize("line", ["", "   ", "\r\n", "The store has 18 mugs and 12 green bowls."])
def test_empty_and_plain(line: str, stub: guard.RecordPrivacyResolver) -> None:
    assert protect(stub, line) == line


@pytest.mark.parametrize("line", ["a" * 32769, "fine\n" * 257], ids=["characters", "rows"])
def test_too_long_aborts_instead_of_truncating(
    line: str, stub: guard.RecordPrivacyResolver
) -> None:
    with pytest.raises(VaultResolverError, match="Split"):
        list(stub.find(line))


def test_broken_model_aborts_without_exposing_input(
    monkeypatch: pytest.MonkeyPatch, stub: guard.RecordPrivacyResolver
) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError("test marker 4729")

    monkeypatch.setattr(Fake, "spans", fail)
    with pytest.raises(VaultResolverError, match="could not process") as exc:
        list(stub.find("private record 4729"))
    assert "4729" not in str(exc.value)


def test_never_accept_out_of_range_offsets(
    monkeypatch: pytest.MonkeyPatch, stub: guard.RecordPrivacyResolver
) -> None:
    monkeypatch.setattr(Fake, "spans", lambda *args: [Span(-1, 18, "PERSON", 1.0)])
    with pytest.raises(VaultResolverError):
        list(stub.find("An ordinary sentence."))


@pytest.mark.parametrize("spec", [RECORDS, CONTACTS])
def test_modified_files_rejected_before_model_load(tmp_path: Path, spec: Files) -> None:
    (tmp_path / spec.directory).mkdir()
    path = tmp_path / spec.directory / "config.json"
    path.write_bytes(b"x" * spec.assets[0][1])
    with pytest.raises(ValueError, match="Unexpected record model file"):
        Tagger(tmp_path, spec)


def test_never_download_on_missing_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: pytest.fail("Network access"))
    with pytest.raises(FileNotFoundError):
        guard.RecordPrivacyResolver(tmp_path)


@pytest.fixture(scope="module")
def model() -> Iterator[guard.RecordPrivacyResolver]:
    directory = os.environ.get("TRUSTHUB_RECORD_MODELS")
    if not directory:
        pytest.skip("provide local record models to run paired inference tests")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(socket.socket, "connect", lambda *a, **kw: pytest.fail("Network access"))
        yield guard.RecordPrivacyResolver(directory)


def test_unlisted_person_and_company(model: guard.RecordPrivacyResolver) -> None:
    text = "Rhea Vaelstrom works at Beaconhill Tools."
    assert protect(PatternResolver(), text) == text
    left = protect(model, text)
    for part in ("Rhea", "Vaelstrom", "Beaconhill", "Tools"):
        assert part not in left
    assert "works at" in left


@pytest.mark.parametrize(
    "prefix,suffix",
    [("", ""), ("Receipt 19\r\n", ""), ("", "\nEnd of record."), ("备忘录 📦\n\n", "\r\nFiled.")],
)
def test_additional_lines_keep_the_name_and_round_trip(
    prefix: str, suffix: str, model: guard.RecordPrivacyResolver
) -> None:
    text = prefix + "Please ask Meris Clovell to check the parcel." + suffix
    visible = protect(model, text)
    assert "Meris" not in visible and "Clovell" not in visible
    assert "check the parcel" in visible


def test_overlapping_windows_reach_a_late_name(model: guard.RecordPrivacyResolver) -> None:
    text = (
        "New stock arrived. " * 125
        + "Call Kira Dovellem for the next shipment. "
        + "Copies filed. " * 65
    )
    visible = protect(model, text)
    assert "Kira" not in visible and "Dovellem" not in visible
    assert "next shipment" in visible


@pytest.mark.parametrize(
    "text",
    [
        "The office is open from Monday to Friday.",
        "The account contains three examples. Click Next Step to continue.",
        "Please download Statement Summary before closing the account.",
        "The client can select Review Payment or Add Card.",
    ],
)
def test_neutral_prose_is_unchanged(text: str, model: guard.RecordPrivacyResolver) -> None:
    assert protect(model, text) == text
