"""Synthetic functional checks for the optional contextual resolver."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.resolvers import Finding, SensitivityResolver
from trusthub.vault.tokens import TOKEN

pytest.importorskip("numpy")
pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

import numpy as np  # noqa: E402

from trusthub.vault.span_lattice.context import (  # noqa: E402
    ContextResolver,
    _apply,
    _coefficient,
    _Vote,
)
from trusthub.vault.span_lattice.context._fields import guarded  # noqa: E402
from trusthub.vault.span_lattice.context._models import (  # noqa: E402
    Tagger,
    _check,
    _checked,
)
from trusthub.vault.span_lattice.context._payments import (  # noqa: E402
    MONEY,
    _evidence,
    contexts,
)


@pytest.fixture(scope="module")
def resolver() -> ContextResolver:
    encoder = os.environ.get("TRUST_CONTEXT_ENCODER")
    tagger = os.environ.get("TRUST_CONTEXT_TAGGER")
    if not encoder or not tagger:
        pytest.skip("Pass both offline model directories to run integration tests")
    return ContextResolver(Path(encoder), Path(tagger))


def test_local_bytes(tmp_path: Path) -> None:
    path = tmp_path / "model.bin"
    digest = hashlib.sha256(b"1234").hexdigest()
    with pytest.raises(ValueError):
        _checked(path, 4, digest)
    for data in (b"123", b"12345", b"123X"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            _checked(path, 4, digest)
    path.write_bytes(b"1234")
    assert _checked(path, 4, digest) == b"1234"


def test_malformed_weights_and_outputs() -> None:
    for raw in ([1], [1, float("nan")], [[1], [2]], [1, float("inf")]):
        with pytest.raises(ValueError):
            _coefficient(raw, 2)
    with pytest.raises(ValueError):
        _check(np.zeros((1, 2), dtype=np.float32), (2, 1))
    with pytest.raises(ValueError):
        _check(np.array([np.nan], dtype=np.float32), (1,))


@pytest.mark.parametrize("text", ["a" * 32769, "x " * 2401])
def test_limits_before_inference(text: str) -> None:
    tagger = Tagger.__new__(Tagger)
    with pytest.raises(ValueError):
        tagger.views(text)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Docket QY 4/1394", "QY 4/1394"),
        ("Ref. ATU 93001670 supplied", "ATU 93001670"),
        ("Return it to 52 Nettle Vale Drive today.", "52 Nettle Vale Drive"),
    ],
)
def test_complete_fields(text: str, value: str) -> None:
    assert value in {text[h.start : h.end] for h in guarded(text, [])}


@pytest.mark.parametrize("length", [64, 65, 66, 129, 193, 413])
def test_every_start_visited_once_after_shrinking(length: int) -> None:
    class ShortWindow(Tagger):
        def __init__(self) -> None:
            self.calls = 0

        def _window(self, words, labels):
            self.calls += 1
            if self.calls > max(4, length):
                raise AssertionError("No progress between overlapping windows")
            if len(words) > 64:
                raise OverflowError
            scores = np.zeros((len(words), 12, len(labels)), dtype=np.float32)
            scores[:, 0, 0] = 0.95
            scores[:, 11, 0] = 0.94
            return scores

    text = "z " * length
    short, _ = ShortWindow().views(text)
    for width in (1, 12):
        actual = [m.start for m in short if m.end - m.start == width * 2 - 1]
        assert actual == list(range(0, 2 * (length - width + 1), 2))


def test_optional_vote_cannot_cut_a_span() -> None:
    text = "Avora Vista Fields"
    original = Finding(0, 11, "ORG", "span-lattice")
    part = Finding(6, len(text), "ORG", "sentence-role")
    whole = Finding(0, len(text), "ORG", "sentence-role")
    fixed = Finding(12, len(text), "NUMBER", "fixed")
    current = [original]
    _apply(text, current, [], [_Vote(part, 0.99, 0.99)], 0.55, 0.84)
    assert current == [original]
    _apply(text, current, [fixed], [_Vote(whole, 0.99, 0.99)], 0.55, 0.84)
    assert current == [original]
    _apply(text, current, [], [_Vote(whole, 0.99, 0.99)], 0.55, 0.84)
    assert current == [whole]


def test_clauses_use_actual_price_evidence() -> None:
    text = "Public list price $18.\nConfidential payroll\nBonus $95\nWages $910"
    found = list(MONEY.finditer(text))
    assert [m[0] for m in found] == ["$18", "$95", "$910"]
    assert _evidence(text, *found[0].span()) == (False, True)
    assert all(_evidence(text, *m.span())[0] for m in found[1:])
    left, right = contexts(text, *found[2].span())
    assert "95" not in left and "910" not in left + right


@pytest.mark.parametrize(
    ("text", "hide", "leave"),
    [
        ("A note from Orila Vepp at Winday Studio Ltd.", ("Orila Vepp", "Winday Studio Ltd"), ()),
        (
            "Private payroll\nRefund £11.29\nBonus £67\nWages £920.84",
            ("£11.29", "£67", "£920.84"),
            (),
        ),
        ("The public list price is $14 for all visitors.", (), ("$14",)),
        (
            "From rile@example.test to the clerk at 72 Bracken Vale Road.",
            ("rile@example.test", "72 Bracken Vale Road"),
            (),
        ),
        ("Docket QX 73/5017 was closed. See also QX 73/5017.", ("QX 73/5017",), ()),
    ],
)
def test_round_trip(
    resolver: ContextResolver, text: str, hide: tuple[str, ...], leave: tuple[str, ...]
) -> None:
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["customer.contact"]) == {}
    vault = TokenVault()
    try:
        result = SemanticTokenizer(vault, [PatternResolver(), resolver]).tokenize_text(text)
        visible = TOKEN.sub(" ", result)
        assert all(value not in visible for value in hide)
        assert all(value in visible for value in leave)
        assert TOKEN.sub(lambda m: vault.value_of(m[0]) or m[0], result) == text
        # Verify the full span of every occurrence in the original coordinates.
        cursor = 0
        previous = 0
        covered: set[int] = set()
        for token in TOKEN.finditer(result):
            cursor += token.start() - previous
            end = cursor + len(vault.value_of(token[0]) or "")
            covered.update(range(cursor, end))
            cursor = end
            previous = token.end()
        for value in hide:
            start = text.index(value)
            while start >= 0:
                assert all(start + i in covered for i, c in enumerate(value) if not c.isspace())
                start = text.find(value, start + 1)
    finally:
        vault.close()


def test_no_partial_return_on_oversize(resolver: ContextResolver) -> None:
    vault = TokenVault()
    try:
        with pytest.raises(ValueError):
            SemanticTokenizer(vault, [PatternResolver(), resolver]).tokenize_text("word " * 2401)
    finally:
        vault.close()
