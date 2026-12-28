"""Exercise the opt-in CPU resolver with invented data."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import KnownValuesResolver, SemanticTokenizer, TokenVault
from trusthub.vault.cpu_names import _WORD, CpuNameResolver, _features
from trusthub.vault.tokens import TOKEN

TEXT = "📄 Contact Drina O’Quill at Maple Echo LLC today."
RECORD = {
    "text": TEXT,
    "sensitive": [
        {"value": "Drina O’Quill", "kind": "PERSON"},
        {"value": "Maple Echo LLC", "kind": "ORG"},
    ],
}


@pytest.fixture(scope="module")
def resolver():
    for package in ("pycrfsuite", "wordfreq", "en_core_web_md"):
        pytest.importorskip(package)

    from benchmarks.cpu_names import train

    # Deliberately overfit a single record to test the integration, not accuracy.
    return CpuNameResolver(train([RECORD] * 8))


@pytest.mark.parametrize("threshold", [0, 1, -0.1, float("nan")])
def test_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        CpuNameResolver(b"", threshold=threshold)


def test_offsets_and_round_trip(resolver):
    assert [(f.kind, TEXT[f.start : f.end]) for f in resolver.find(TEXT)] == [
        ("PERSON", "Drina O’Quill"),
        ("ORG", "Maple Echo LLC"),
    ]
    vault = TokenVault()
    encoded = SemanticTokenizer(vault, [resolver]).tokenize(TEXT)
    assert "Quill" not in encoded and "Maple" not in encoded
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), encoded) == TEXT


def test_empty_and_paths(resolver):
    assert not list(resolver.find(" \n"))
    assert resolver.classify_fields(["$.customer"]) == {}


def test_case_variants_share_vectors_but_keep_shape(resolver):
    text = "maple MAPLE Maple"
    rows = list(_features(text, list(_WORD.finditer(text)), resolver._ranks, resolver._nlp))
    vectors = [{k: v for k, v in row.items() if k.startswith("vec")} for row in rows]
    assert vectors[0] and vectors[0] == vectors[1] == vectors[2]
    assert len({row["form"] for row in rows}) == 3


def test_coverage_does_not_count_partial_replacements(resolver):
    from benchmarks.cpu_names import coverage

    partial = KnownValuesResolver({"PERSON": ["Drina"], "ORG": ["Maple Echo LLC"]})
    assert coverage([RECORD], [partial]) == {"ORG": 1}
    assert coverage([RECORD], [resolver]) == {"PERSON": 1, "ORG": 1}


def test_case_augmentation_preserves_alignment(resolver):
    from benchmarks.cpu_names import examples

    # The second example would expand ß to SS on uppercasing. Reusing the
    # same offsets for it would be unsafe, so only the first gets a copy.
    expanding = {"text": "Straße", "sensitive": [{"kind": "ORG", "value": "Straße"}]}
    rows = list(examples([RECORD, expanding], resolver._ranks, augment=True))
    assert len(rows) == 3
    assert rows[0][1] == rows[1][1]
    assert rows[0][0][1]["form"] != rows[1][0][1]["form"]
    assert rows[2][1] == ["B-ORG"]


def test_repeated_calls_from_threads(resolver):
    expected = list(resolver.find(TEXT))
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda s: list(resolver.find(s)), [TEXT, "", TEXT, TEXT]))
    assert results == [expected, [], expected, expected]


def test_pipeline_error_does_not_echo_input(resolver, monkeypatch):
    def failed_zone():
        raise RuntimeError(TEXT)

    monkeypatch.setattr(resolver._nlp, "memory_zone", failed_zone)
    with pytest.raises(VaultResolverError, match="RuntimeError") as exc:
        list(resolver.find(TEXT))
    assert TEXT not in str(exc.value)
