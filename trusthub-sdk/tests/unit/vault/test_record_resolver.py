import os
from types import SimpleNamespace

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import PatternResolver, SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault.record_resolver import RecordResolver, _records, _Tagger
from trusthub.vault.tokens import TOKEN


def fake(people=lambda _: (), pii=lambda _: ()):
    resolver = object.__new__(RecordResolver)
    resolver._people = SimpleNamespace(predict=people)
    resolver._pii = SimpleNamespace(predict=pii)
    return resolver


def mask(text, resolver):
    vault = TokenVault()
    output = SemanticTokenizer(vault, [PatternResolver(), resolver]).tokenize(text)
    assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), output) == text
    return TOKEN.sub("_", output), set(vault.known_values())


def test_offsets_after_blank_lines_and_initials():
    text = "🌿 D. Gayle arrived.\n\nTwo.  Third?"
    parts = list(_records(text))
    assert [s for i, s in parts] == ["🌿 D. Gayle arrived.", "Two", "Third?"]
    assert all(text[i : i + len(s)] == s for i, s in parts)


def test_both_views_contribute_and_no_value_is_carried_to_the_next_call():
    pytest.importorskip("numpy")
    text = "🌿 Renée-Mai\nMilla arrived"
    calls = []

    def people(s):
        calls.append(s)
        if s == text:
            yield 2, 5, 0, 0.99  # Only a subword, only in the full view.
        if s == "Milla arrived":
            yield 0, 5, 0, 0.99  # Only in the second record.

    resolver = fake(people)
    assert isinstance(resolver, SensitivityResolver)
    assert resolver.classify_fields(["$.sender"]) == {}
    assert mask(text, resolver) == (
        "🌿 _\n_ arrived",
        {("PERSON", "Renée-Mai"), ("PERSON", "Milla")},
    )
    assert calls == [text, "🌿 Renée-Mai", "Milla arrived"]
    calls.clear()
    assert resolver.find("Milla") == []
    assert calls == ["Milla"]


@pytest.mark.parametrize("connector", ["at", "At", "AT"])
def test_preposition_is_not_part_of_employer(connector):
    pytest.importorskip("numpy")
    note = f"Rena {connector} Moraine"
    # The organization tag extends backwards over a preposition.
    resolver = fake(lambda _: [(0, 4, 0, 0.99)], lambda _: [(5, 7, 7, 0.99), (8, 15, 7, 0.99)])
    assert mask(note, resolver) == (f"_ {connector} _", {("PERSON", "Rena"), ("ORG", "Moraine")})


def test_amounts_are_contextual_and_case_references_have_boundaries():
    pytest.importorskip("numpy")
    resolver = fake()
    assert not resolver.find("The shelf price is $450")
    assert not resolver.find("itemAB-21-38148z")
    text = "Claimant seeks $450 for AB-21-38148"
    assert [text[f.start : f.end] for f in resolver.find(text)] == ["$450", "AB-21-38148"]


def test_identifier_rows_below_a_header_and_ordinary_dates():
    pytest.importorskip("numpy")
    resolver = fake()
    text = "Customer | value\n272691 | 2027-04-25"
    assert [text[f.start : f.end] for f in resolver.find(text)] == ["272691"]
    assert not resolver.find("Batch | value\n272691 | 2027-04-25")


def test_refuse_unverified_artifacts(tmp_path):
    with pytest.raises(ValueError, match="threads"):
        RecordResolver(tmp_path, threads=0)
    with pytest.raises(VaultResolverError, match="Missing"):
        RecordResolver(tmp_path)
    (tmp_path / "hm").mkdir()
    (tmp_path / "hm" / "tokenizer.json").write_bytes(b"other")
    with pytest.raises(VaultResolverError, match="Unexpected"):
        RecordResolver(tmp_path)


def test_model_failure_never_returns_partial_findings_or_the_input():
    pytest.importorskip("numpy")

    def broken(text):
        raise RuntimeError(text)

    resolver = fake(lambda _: [(0, 4, 0, 0.99)], broken)
    assert resolver.find("") == []
    with pytest.raises(VaultResolverError) as failure:
        mask("Rena Moss", resolver)
    assert "Rena" not in str(failure.value)


def test_overflow_and_invalid_graph_output():
    np = pytest.importorskip("numpy")
    second = SimpleNamespace(ids=[1, 1], offsets=[(0, 0), (7, 11)])
    first = SimpleNamespace(ids=[0, 0], offsets=[(1, 6), (0, 0)], overflowing=[second])
    tagger = object.__new__(_Tagger)
    tagger.labels = 27
    tagger.tokenizer = SimpleNamespace(encode=lambda _: first)

    def infer(_, inputs):
        ids = inputs["input_ids"]
        assert np.all(inputs["attention_mask"] == 1)
        logits = np.zeros((*ids.shape, 27))
        # B-ORG and I-ORG together outrank a single B-PERSON.
        logits[:, :, 15:17] = 10
        logits[:, :, 1] = 10.1
        return [logits]

    tagger.session = SimpleNamespace(run=infer)
    assert [(a, b, i) for a, b, i, p in tagger.predict(" Mavis Plum")] == [(1, 6, 7), (7, 11, 7)]
    for bad in [np.full((1, 2, 27), np.nan), np.zeros((1, 2, 2))]:
        tagger.session = SimpleNamespace(run=lambda *_, result=bad: [result])
        with pytest.raises(ValueError, match="output"):
            list(tagger.predict(" Mavis Plum"))


def test_local_models_when_supplied():
    path = os.environ.get("TRUSTHUB_TEST_RECORD_MODELS")
    if not path:
        pytest.skip("Supply the two verified local models to run this test")
    resolver = RecordResolver(path)
    note = "Kindly call Aveline Marris at Summer Pine Studios."
    assert SemanticTokenizer(TokenVault(), [PatternResolver()]).tokenize(note) == note
    for prefix, suffix in [
        ("", ""),
        ("The temporary folders are ready.\n", ""),
        ("", "\nThe report is ready."),
        ("The sample was returned. " * 140, ""),
    ]:
        out, known = mask(prefix + note + suffix, resolver)
        assert "Kindly call _ at _." in out
        assert ("PERSON", "Aveline Marris") in known
        assert ("ORG", "Summer Pine Studios") in known
    assert mask("🌸\nZoë Harper at Ternfield Partners\nInvoice approved.", resolver)[0] == (
        "🌸\n_ at _\nInvoice approved."
    )
    assert not resolver.find("The order has shipped. Thank you.")
