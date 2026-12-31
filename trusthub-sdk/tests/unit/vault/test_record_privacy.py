"""Local redaction invariants. Only invented records, no model downloads."""

from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from typing import Any

import pytest

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.record_privacy import RecordPrivacyResolver, _blocks
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokens import TOKEN


def test_windows_preserve_offsets_and_overlap() -> None:
    text = "\n   ".join(["空", "tau " * 600, "end"])
    blocks = list(_blocks(text))
    assert [len(row) for row in blocks] == [1, 256, 256, 112, 1]
    assert blocks[1][-1].span() == blocks[2][11].span()
    assert all(t.group() == text[t.start() : t.end()] for t in chain.from_iterable(blocks))


@pytest.fixture(scope="module")
def installed() -> None:
    pytest.importorskip("pycrfsuite")
    pytest.importorskip("faker")
    pytest.importorskip("wordfreq")


@pytest.fixture(scope="module")
def resolver(installed: None) -> RecordPrivacyResolver:
    examples: list[dict[str, Any]] = []
    for name in ("Zelda Venn", "Hassan Morly", "Alice Salter", "John Beecher", "Nessa Farland"):
        for stmt in (f"Please call {name} after lunch.", f"The new lead is {name} at reception."):
            examples.append({"text": stmt, "sensitive": [{"value": name, "kind": "PERSON"}]})
    for text in (
        "Please call after lunch.",
        "The new lead is at reception.",
        "The shop closes on Friday.",
        "Boarding starts at noon.",
        "Everything is working.",
        "Recheck the order before lunch.",
        "Please call at reception.",
    ):
        examples.append({"text": text, "sensitive": []})
    return RecordPrivacyResolver.fit(examples)


@pytest.mark.parametrize("name", ["Elara Mosswick", "Clöe McÖrn", "jameer quinn"])
def test_unseen_name_and_offsets(resolver: RecordPrivacyResolver, name: str) -> None:
    plain = f"Please call {name} after lunch."
    assert not list(PatternResolver().find(plain))
    for before, after in (("", ""), ("📬\r\n", ""), ("Boarding starts at noon.\n", "\nThank you.")):
        text = before + plain + after
        spans = {(f.kind, f.start, f.end) for f in resolver.find(text)}
        start = text.index(name)
        assert ("PERSON", start, start + len(name)) in spans
        assert all(0 <= i < j <= len(text) for _, i, j in spans)


def test_sdk_round_trip_with_repeats(resolver: RecordPrivacyResolver) -> None:
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.record"]) == {}
    vault = TokenVault()
    text = "Please call Tova Lerwick after lunch.\nTova Lerwick · demo@example.com"
    try:
        clean = SemanticTokenizer(vault, [PatternResolver(), resolver]).tokenize_text(text)
        assert "Lerwick" not in clean and "demo@example.com" not in clean
        assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), clean) == text
    finally:
        vault.close()


@pytest.mark.parametrize(
    "text",
    [
        "",
        " \r\n\t",
        "Boarding starts at noon.",
        "The shop closes on Friday.",
        "The total is $24 today.",
        "Parking closes at noon.",
        "System rebooted on Tuesday.",
        "v1.2.3 is available.",
    ],
)
def test_ordinary_text(resolver: RecordPrivacyResolver, text: str) -> None:
    assert not list(resolver.find(text))


def test_concurrent_records_do_not_share_sequence(resolver: RecordPrivacyResolver) -> None:
    inputs = [
        "Please call Tova Lerwick after lunch.",
        "Please call after lunch.",
        "The new lead is Nessa Farland at reception.",
    ] * 8

    def score(text: str) -> list[tuple[int, int, str]]:
        return [(r.start, r.end, r.kind) for r in resolver.find(text)]

    expected = [score(text) for text in inputs]
    assert expected[0] and not expected[1]
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(score, inputs)) == expected


def test_empty_and_unmatched_training_labels(installed: None) -> None:
    with pytest.raises(ValueError, match="ordinary and labelled"):
        RecordPrivacyResolver.fit([])
    with pytest.raises(ValueError, match="nonempty training label"):
        RecordPrivacyResolver.fit(
            [{"text": "Example", "sensitive": [{"kind": "PERSON", "value": "X"}]}]
        )
