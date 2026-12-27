"""Invented records. The small synthetic frequencies keep tests independent of any data file."""

from __future__ import annotations

import pytest

from trusthub.vault import (
    AMOUNT_PATTERNS,
    DEFAULT_PATTERNS,
    PatternResolver,
    SemanticTokenizer,
    SensitivityResolver,
    TokenVault,
)
from trusthub.vault.record_names import RecordNameResolver
from trusthub.vault.tokens import TOKEN


@pytest.fixture
def detector() -> RecordNameResolver:
    # Absent spellings are rare. "reed" is also an ordinary English word.
    common = "new sales request review schedule soon client calls repeat music closed status"
    return RecordNameResolver(
        {
            **dict.fromkeys(common.split(), -9.0),
            "reed": -11.0,
            "Reed": -11.2,
            "melvra": -16.0,
            "Melvra": -12.0,
            "CSV": -12.0,
            "API": -11.0,
            "PDF": -10.5,
        }
    )


def test_unlisted_names_round_trip(detector: RecordNameResolver) -> None:
    text = "hi this is marvella dornwick from northspire logistics."
    strict = PatternResolver(DEFAULT_PATTERNS + AMOUNT_PATTERNS, strict=True)
    baseline = SemanticTokenizer(TokenVault(), [strict]).tokenize_text(text)
    assert "marvella dornwick" in baseline
    assert "northspire logistics" in baseline

    vault = TokenVault()
    masked = SemanticTokenizer(vault, [strict, detector]).tokenize_text(text)
    assert TOKEN.sub("*", masked) == "hi this is * from *."
    assert set(vault.known_values()) == {
        ("PERSON", "marvella dornwick"),
        ("ORG", "northspire logistics"),
    }
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), masked) == text


@pytest.mark.parametrize(
    ("text", "expected", "kind"),
    [
        ("caller: melvra reed called today.", "melvra reed", "PERSON"),
        ("[08:23] Dovrel: review soon.", "Dovrel", "PERSON"),
        ("Signed: Mirélla Q. d’Arvène’s", "Mirélla Q. d’Arvène", "PERSON"),
        ("Signed by Lovrel V. Hessner-Smytt", "Lovrel V. Hessner-Smytt", "PERSON"),
        ("|FLEVRO^DELLYNN^I|", "FLEVRO^DELLYNN^I", "PERSON"),
        ("|FLEVRO^DELLYNN^V|", "FLEVRO^DELLYNN^V", "PERSON"),
        ("Dr. Soëla van Kroven-Smytt", "Soëla van Kroven-Smytt", "PERSON"),
        ("|HOLLAVEN^QUENWYN^P|", "HOLLAVEN^QUENWYN^P", "PERSON"),
        ("Patient: TRENWELL, VELRIN", "TRENWELL, VELRIN", "PERSON"),
        ("Supplier: Mistweld & Flintmere LLC", "Mistweld & Flintmere LLC", "ORG"),
        ("vendor: Goldfen, Inc.", "Goldfen, Inc", "ORG"),
    ],
)
def test_offsets(detector: RecordNameResolver, text: str, expected: str, kind: str) -> None:
    assert [(text[f.start : f.end], f.kind) for f in detector.find(text)] == [(expected, kind)]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "CSV API PDF",
        "Review the new sales request on Monday.",
        "STATUS: closed\nREQUEST: new",
        '<Data Status="closed"></Data>',
        "client_id = 42",
        "I am here for the new schedule.",
        "This is a new request.",
    ],
)
def test_ordinary_content(detector: RecordNameResolver, text: str) -> None:
    assert list(detector.find(text)) == []


def test_stateless_text_only(detector: RecordNameResolver) -> None:
    assert isinstance(detector, SensitivityResolver)
    assert detector.classify_fields(["$.client.name"]) == {}
    assert list(detector.find("name: Reed"))
    assert list(detector.find("reed music")) == []


def test_empty_table() -> None:
    with pytest.raises(ValueError, match="frequency table"):
        RecordNameResolver({})
