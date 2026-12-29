"""Functional and probabilistic checks for the optional local resolver."""

from __future__ import annotations

import math

import pytest

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.span_lattice import SpanLatticeResolver
from trusthub.vault.span_lattice._segments import MAX_RECORD, _add, marginals, records
from trusthub.vault.tokens import TOKEN


@pytest.fixture
def resolver() -> SpanLatticeResolver:
    return SpanLatticeResolver()


@pytest.mark.parametrize(
    ("text", "kind", "value"),
    [
        ("Please call Rima Vestel tomorrow.", "PERSON", "Rima Vestel"),
        ("Dr. Orinda K. Larth", "PERSON", "Orinda K. Larth"),
        ("Signed by Nela O’Dorin.", "PERSON", "Nela O’Dorin"),
        ("Review by Maëlle Van Ås.", "PERSON", "Maëlle Van Ås"),
        ("Vendor NORA LUNN received a refund.", "PERSON", "NORA LUNN"),
        (
            "the receiving clerk analin vecher says the package was damaged.",
            "PERSON",
            "analin vecher",
        ),
        ("Employer: Briar Point Capital LLC", "ORG", "Briar Point Capital LLC"),
        ("Birth date 1996-04-23", "DATE", "1996-04-23"),
        ("Her salary is $73,000", "AMOUNT", "$73,000"),
    ],
)
def test_offsets(resolver: SpanLatticeResolver, text: str, kind: str, value: str) -> None:
    assert (kind, value) in {(h.kind, text[h.start : h.end]) for h in resolver.find(text)}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "Order status",
        "Payment is due on Monday.",
        "Today only $43.00",
        "The loading area will reopen at noon.",
    ],
)
def test_ordinary_text(resolver: SpanLatticeResolver, text: str) -> None:
    assert not list(resolver.find(text))


def test_offsets_do_not_carry_over(resolver: SpanLatticeResolver) -> None:
    r: SensitivityResolver = resolver
    record = "Please call Rima Vestel tomorrow."
    original = [(h.start, h.end, h.kind) for h in r.find(record)]
    assert original
    prefix = "Today's agenda\nFirst item complete.\r\n"
    suffix = "\u2028Check inventory again."
    text = prefix + record + suffix
    shifted = [
        (h.start - len(prefix), h.end - len(prefix), h.kind)
        for h in r.find(text)
        if h.end > len(prefix) and h.start < len(prefix) + len(record)
    ]
    assert original == shifted
    assert [(h.start, h.end, h.kind) for h in r.find(record)] == original
    assert r.classify_fields(["$.billing"]) == {}


def test_patterns_and_restore(resolver: SpanLatticeResolver) -> None:
    text = "Signed by Nela O’Dorin.\nReply to team@example.org.\nSigned by Nela O’Dorin."
    vault = TokenVault()
    try:
        tokenizer = SemanticTokenizer(vault, [PatternResolver(), resolver])
        clean = tokenizer.tokenize_text(text)
        assert "O’Dorin" not in clean
        assert "team@example.org" not in clean
        assert TOKEN.sub(lambda m: vault.value_of(m[0]) or m[0], clean) == text
        assert tokenizer.tokenize_text(text) == clean
    finally:
        vault.close()


def test_record_boundaries() -> None:
    words = list(records(" ".join(["word"] * (MAX_RECORD * 2 + 1))))
    assert list(map(len, words)) == [MAX_RECORD, MAX_RECORD, 1]
    assert list(records("...")) == []
    assert [len(row) for row in records("Dr. A. Lort filed.\nOffice closed. Later.")] == [4, 2, 1]


def test_posteriors_match_enumeration() -> None:
    # Two single-word arcs with masses (2,3) and (5,7), or one
    # two-word arc with masses (11,13). Background has unit mass.
    a, b, c, d, e, f = map(math.log, (2, 3, 5, 7, 11, 13))
    arcs = [(0, 1, a, b), (1, 2, c, d), (0, 2, e, f)]
    mass, join = marginals(2, arcs)
    z = (1 + 2 + 3) * (1 + 5 + 7) + 11 + 13
    assert mass[0] == pytest.approx([(2 * 13 + 11) / z, (3 * 13 + 13) / z])
    assert mass[1] == pytest.approx([(5 * 6 + 11) / z, (7 * 6 + 13) / z])
    assert join == pytest.approx([0, 24 / z])
    reverse_mass, reverse_join = marginals(2, list(reversed(arcs)))
    for row, expected in zip(reverse_mass, mass, strict=True):
        assert row == pytest.approx(expected)
    assert reverse_join == pytest.approx(join)


def test_empty_paths_and_extreme_scores() -> None:
    assert marginals(0, []) == ([], [])
    assert marginals(1, []) == ([[0.0, 0.0]], [0.0])
    assert _add(-math.inf, -math.inf) == -math.inf
    mass, joins = marginals(2, [(0, 2, 1000.0, -1000.0)])
    assert mass[0] == pytest.approx([1.0, 0.0])
    assert mass[1] == pytest.approx([1.0, 0.0])
    assert joins == pytest.approx([0.0, 1.0])
