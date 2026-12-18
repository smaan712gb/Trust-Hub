"""Invented documents. Only the optional last test needs an actual model."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import (
    Finding,
    LocalTaggerResolver,
    PatternResolver,
    SemanticTokenizer,
    SensitivityResolver,
    TokenVault,
)
from trusthub.vault import entity_tagger as tagger
from trusthub.vault.tokens import TOKEN


class Stub(LocalTaggerResolver):
    """Report one labelled piece of a word in every window where it occurs."""

    def __init__(self, value="Oriole", label="B-PERSON"):
        self.calls = []
        self.value = value
        self.label = label

    def _windows(self, block):
        self.calls.append(block)
        start = block.find(self.value)
        if start != -1:
            yield [(start, start + len(self.value), self.label)]


def visible(text, resolver):
    vault = TokenVault()
    clean = SemanticTokenizer(vault, [PatternResolver(), resolver]).tokenize_text(text)
    assert TOKEN.sub(lambda m: vault.value_of(m.group()), clean) == text
    return TOKEN.sub(" ", clean)


def test_separate_contexts_repeat_detection_and_original_positions():
    text = "🎒 A note.\r\n \r\nBook Oriole Quill.\n\nTwo seats for Oriole Quill."
    resolver = Stub("riol")
    assert isinstance(resolver, SensitivityResolver)
    hits = list(resolver.find(text))
    assert resolver.calls == ["🎒 A note.", "Book Oriole Quill.", "Two seats for Oriole Quill."]
    assert [(text[f.start : f.end], f.kind) for f in hits] == [("Oriole Quill", "PERSON")] * 2
    assert "Quill" not in visible(text, resolver)


@pytest.mark.parametrize("blank", ["", " ", "\r\n\r\n", "\n \t\n", "\n" * 8000])
def test_blank_blocks_skip_inference(blank):
    resolver = Stub()
    assert not list(resolver.find(blank))
    assert not resolver.calls


def test_long_input_overlaps_and_reaches_last_paragraph():
    text = "z " * 2047 + "Oriole Quill. " + "y " * 4000 + "\n\nOriole Quill."
    resolver = Stub()
    assert "Oriole" not in visible(text, resolver)
    assert max(map(len, resolver.calls)) <= 4096
    assert resolver.calls[-1] == "Oriole Quill."


@pytest.mark.parametrize(
    ("text", "piece", "label", "value"),
    [
        ("Keep Alva\u0301, please.", "lv", "I-PERSON", "Alva\u0301"),
        ("🎧 À Zoë, merci.", "o", "B-PERSON", "Zoë"),
        ("Here is 東川. OK", "川", "B-PERSON", "東川"),
        ("From Elm & Marsh Ltd, today.", " Elm", "B-ORGANIZATION", "Elm & Marsh Ltd"),
        ("Oriole and Falcon.", "Oriole", "B-PERSON", "Oriole"),
        ("Oriole Date: Monday", "Oriole", "B-PERSON", "Oriole"),
        ("Oriole\nHeading", "Oriole", "B-PERSON", "Oriole"),
    ],
)
def test_tag_boundaries(text, piece, label, value):
    hits = list(Stub(piece, label).find(text))
    assert [text[f.start : f.end] for f in hits] == [value]


def test_bio_spans_and_special_tokens():
    text = "Fenn Pike, Lumi"
    tokens = [
        (0, 0, "O"),
        (0, 4, "B-PERSON"),
        (5, 9, "I-PERSON"),
        (9, 10, "O"),
        (11, 15, "B-PERSON"),
        (0, 0, "O"),
    ]
    assert [text[f.start : f.end] for f in tagger._entities(text, tokens)] == ["Fenn Pike", "Lumi"]


def test_locality_only_in_an_address():
    text = "Oak Bay. 99 Leaf Street, Hawthorn 80215"
    tokens = [
        (0, 7, "B-LOCATION"),
        (9, 23, "B-STREET_ADDRESS"),
        (25, 33, "B-LOCATION"),
        (34, 39, "B-POSTCODE"),
    ]
    assert [text[f.start : f.end] for f in tagger._entities(text, tokens)] == [
        "99 Leaf Street",
        "Hawthorn",
        "80215",
    ]


@pytest.mark.parametrize(
    ("text", "piece", "label"),
    [
        ("The rate is 42.", "42", "B-PERSON"),
        ("There. And here.", ".", "I-PERSON"),
        ("Meet in Mossbank.", "Mossbank", "B-LOCATION"),
        ("Return by 2026-03-08.", "2026-03-08", "B-DATE"),
        ("Ticket 2026 at $12.30", "Ticket", "O"),
        ("Volume 1234567. Price $99.", "Price", "O"),
    ],
)
def test_no_standalone_dates_places_or_unrelated_numbers(text, piece, label):
    assert not list(Stub(piece, label).find(text))


def test_keep_existing_pattern_matches_and_contextual_references():
    text = "Oriole, contact abc@example.org for account 65298. Price $42."
    clean = visible(text, Stub())
    assert "abc" not in clean and "Oriole" not in clean and "65298" not in clean
    assert "Price $42" in clean
    assert "$42" not in visible("Bonus for Oriole is $42.", Stub())


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_pasted_table_quotes_and_reset(delimiter):
    sep = delimiter
    name = f'"Dune{sep} ""Lark"""'
    text = f"Memo\nfull_name{sep}size\r\n{name}{sep}large\r\n\r\nApple{sep}medium"
    clean = visible(text, Stub())
    assert "Dune" not in clean and "Lark" not in clean
    assert "large" in clean and "Apple" in clean
    assert "Apple" in visible(f'full_name{sep}size\n"Broken{sep}small\nApple{sep}red', Stub())


def test_unlabelled_numeric_date_in_identity_record_only():
    class Record(Stub):
        def _windows(self, block):
            if block.startswith("Fenn"):
                yield [(0, 4, "B-PERSON"), (6, 14, "B-PASSPORT")]

    text = "Fenn, ZY700013, 03/09/1984\n\nDepart on 10/03/2029"
    clean = visible(text, Record())
    assert "1984" not in clean and "2029" in clean


def test_activity_dates_and_times_are_not_unlabelled_identity_fields():
    class Record(Stub):
        def _windows(self, block):
            yield [(0, 4, "B-PERSON"), (6, 14, "B-PASSPORT")]

    record = "Fenn, ZY700013, 03/09/1984\nMeeting on 28/02/2028 at 17:45."
    clean = visible(record, Record())
    assert "1984" not in clean
    assert "28/02/2028 at 17:45" in clean
    assert "2024-06-11T12:15:27" in visible("Oriole logged 2024-06-11T12:15:27", Stub())


def test_short_fields_keep_their_labels_and_hide_the_value():
    text = "SSN_4: 9835. Taxes and VAT codes\nDE 482 555 391\n"
    clean = visible(text, Stub())
    assert "SSN_4" in clean and "9835" not in clean and "DE" not in clean
    assert "IT" in visible("IT 00998877", Stub())


@pytest.mark.parametrize("detail", ["exp 06/28 15:10", "expiry 08/29", "CVV 2013"])
def test_card_details_still_hidden(detail):
    clean = visible("Oriole, card " + detail, Stub())
    assert detail.split()[1] not in clean


@pytest.mark.parametrize("postal", ["MT 59001", "WI 53333-4201", "BC V8W 2A4"])
def test_address_unit_and_postal_area(postal):
    record = f"Deliver to Suite 14B, 8 Ash Road, {postal} today."
    hits = list(Stub("8 Ash Road", "B-STREET_ADDRESS").find(record))
    assert record[hits[0].start : hits[0].end] == f"Suite 14B, 8 Ash Road, {postal}"
    assert not list(Stub().find("Suite 14B, MT 59001"))


@pytest.mark.parametrize(
    "table",
    [
        "staff_no | shift\n---------+-------\nQ17      | evening",
        "| emp id | shift |\n| :--- | ---: |\n| Q17 | evening |",
        "staffNumber;shift\nQ17;evening",
    ],
)
def test_pasted_identifiers_keep_column_positions(table):
    clean = visible(table + "\n\nQ17A | daytime", Stub())
    assert "Q17" not in clean.split("\n\n")[0]
    assert "evening" in clean and "Q17A" in clean


def test_unbalanced_pipe_header_skipped():
    assert not list(Stub().find('staff_id | "section\nA15 | East'))


def test_field_protocol():
    assert Stub().classify_fields(["$.customer.firstName", "$.status"]) == {
        "$.customer.firstName": "PERSON"
    }


def test_invalid_offsets_fail_closed():
    class Broken(Stub):
        def _windows(self, block):
            yield [(0, len(block) + 1, "B-PERSON")]

    # The span would fit in the document but refers outside its input block.
    with pytest.raises(VaultResolverError):
        visible("One\n\nTwo", Broken())


def test_resolver_error_does_not_repeat_input_or_leave_partial_result():
    class Broken(Stub):
        def _windows(self, block):
            yield [(0, 4, "B-PERSON")]
            raise RuntimeError(block)

    vault = TokenVault()
    with pytest.raises(VaultResolverError) as caught:
        SemanticTokenizer(vault, [Broken()]).tokenize_text("Fenn private phrase")
    assert "private phrase" not in str(caught.value)
    assert caught.value.__suppress_context__
    assert not vault.known_values()


def test_no_optional_packages_required_for_normal_vault(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(VaultResolverError, match="entity-tagger"):
        LocalTaggerResolver(tmp_path)
    assert "example.org" not in SemanticTokenizer(TokenVault()).tokenize_text("abc@example.org")


def test_file_verification_rejects_mismatched_bytes(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"expected").hexdigest()
    monkeypatch.setattr(tagger, "_FILES", {"config.json": digest})
    config = tmp_path / "config.json"
    config.write_bytes(b"expected")
    tagger._verify(tmp_path)
    config.write_bytes(b"wrong")
    with pytest.raises(VaultResolverError):
        tagger._verify(tmp_path)


@pytest.mark.parametrize("output", ["ok", "nan", "wrong shape"])
def test_overflow_windows_and_validation(output):
    np = pytest.importorskip("numpy")
    calls = []

    def score(names, inputs):
        assert names is None and set(inputs) == {"input_ids", "attention_mask"}
        calls.append(inputs["input_ids"].tolist())
        if output == "nan":
            return [np.full((1, 1, 2), np.nan)]
        if output == "wrong shape":
            return [np.zeros((1, 1, 3))]
        return [np.array([[[1.0, 0.9]]])]

    second = SimpleNamespace(ids=[5], attention_mask=[1], offsets=[(7, 11)])
    first = SimpleNamespace(ids=[4], attention_mask=[1], offsets=[(0, 4)], overflowing=[second])
    resolver = LocalTaggerResolver.__new__(LocalTaggerResolver)
    resolver._np = np
    resolver._tokenizer = SimpleNamespace(encode=lambda block: first)
    resolver._session = SimpleNamespace(run=score)
    resolver._tags = ("O", "B-PERSON")
    resolver._bias = np.array([0.0, 0.2])
    if output == "ok":
        assert visible("Lumi / Fenn", resolver).strip() == "/"
        assert calls == [[[4]], [[5]]]
    else:
        with pytest.raises(VaultResolverError):
            visible("Lumi / Fenn", resolver)


def test_benchmark_counts_same_value_retained(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "benchmarks"))
    import fool_the_detector as bench

    class Switch(Stub):
        name = "test"

        def find(self, text):
            value = "Oriole" if text.startswith("Oriole") else "Quill"
            start = text.index(value)
            yield Finding(start, start + len(value), "PERSON", "test")

    source, dest = tmp_path / "input.json", tmp_path / "output.json"
    labels = [{"value": "Oriole"}, {"value": "Quill"}]
    source.write_text(json.dumps([{"text": "Oriole or Quill", "sensitive": labels}]))
    monkeypatch.setattr(bench, "LocalTaggerResolver", Switch)
    monkeypatch.setattr(bench, "ATTACKS", {"none": "{text}", "preface": "Memo. {text}"})
    monkeypatch.setattr(
        sys, "argv", ["bench", str(source), "--tagger-dir", ".", "--out", str(dest)]
    )
    bench.main()
    scores = json.loads(dest.read_text())
    assert scores["hidden"] == {"none": 1, "preface": 1}
    assert scores["retained"] == {"none": 1, "preface": 0}
    assert scores["hidden_needlessly"] == {"none": 0, "preface": 0}


@pytest.mark.skipif("TRUSTHUB_TAGGER_DIR" not in os.environ, reason="optional local weights")
def test_real_model_on_cpu():
    resolver = LocalTaggerResolver(os.environ["TRUSTHUB_TAGGER_DIR"])
    note = "Please ask Alina Quill to join the meeting."
    for text in [note, "A separate note.\n\n" + note, "green " * 350 + note]:
        clean = visible(text, resolver)
        assert "Alina" not in clean and "Quill" not in clean
        assert "meeting" in clean
