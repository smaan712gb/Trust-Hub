"""Device-free decoder tests plus an optional, fully local model smoke test."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import SemanticTokenizer, SensitivityResolver, TokenVault
from trusthub.vault.sequence_names import (
    _WORD,
    SequenceNameResolver,
    _decode,
    _features,
    _spans,
)
from trusthub.vault.tokens import TOKEN


def _forced(text, scores):
    words = list(_WORD.finditer(text))
    rows = [[str(i)] for i in range(len(words))]
    weights = {
        str(i): [10.0 if k == desired else 0.0 for k in range(5)]
        for i, desired in enumerate(scores)
    }
    path = _decode(words, rows, weights, [[0.0] * 5 for _ in range(5)])
    return [(f.kind, text[f.start : f.end]) for f in _spans(words, path)]


def test_boundaries_and_source_offsets():
    text = "🔖 Léonie O’Dell’s note to Bo & Bell."
    assert _forced(text, [0, 1, 2, 0, 0, 0, 0, 3, 4, 4, 4]) == [
        ("PERSON", "Léonie O’Dell"),
        ("ORG", "Bo & Bell"),
    ]
    assert _forced("A. Chen, Imani Reed", [1, 2, 2, 2, 1, 2]) == [
        ("PERSON", "A. Chen"),
        ("PERSON", "Imani Reed"),
    ]


@pytest.mark.parametrize("separator", ["\n", "\r\n", "\t"])
def test_records_do_not_merge(separator):
    assert _forced(f"Ivana{separator}Marko", [1, 2]) == [("PERSON", "Ivana"), ("PERSON", "Marko")]


def test_no_orphan_inside_or_punctuation_only_names():
    assert _forced("! 400 | ...", [2, 3, 4, 4, 4, 4]) == []
    assert _forced("Rina", [2]) == [("PERSON", "Rina")]


def test_identity_is_absent_from_features():
    def cues(text):
        return _features(text, list(_WORD.finditer(text)), [(5.0, -1.0)] * 2)

    assert cues("Lorena Elms") == cues("Karim Lin")
    assert "Lorena" not in repr(cues("Lorena Elms"))


def test_asset_pin_checked_before_inference(tmp_path):
    from trusthub.vault.sequence_names import _read

    (tmp_path / "config.json").write_bytes(b"{}")
    with pytest.raises(VaultResolverError, match="Unexpected local"):
        _read(tmp_path, "config.json")


def test_invalid_calibration(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"version": 1, "edges": [], "weights": {}}))
    with patch("trusthub.vault.sequence_names._Encoder"), pytest.raises(VaultResolverError):
        SequenceNameResolver(tmp_path, path)


def test_fails_closed_without_echoing_input(tmp_path):
    model = tmp_path / "test.json"
    model.write_text(
        json.dumps(
            {"version": 1, "edges": [[0] * 5 for _ in range(5)], "weights": {"test": [0] * 5}}
        )
    )
    with patch("trusthub.vault.sequence_names._Encoder") as backend:
        backend.return_value.margins.side_effect = RuntimeError("input: private placeholder")
        resolver = SequenceNameResolver(tmp_path, model)
        assert isinstance(resolver, SensitivityResolver)
        assert resolver.classify_fields(["$.staff"]) == {}
        assert not list(resolver.find(" \t"))
        backend.return_value.margins.assert_not_called()
        with pytest.raises(VaultResolverError) as err:
            SemanticTokenizer(TokenVault(), [resolver]).tokenize("private placeholder")
        assert "private" not in str(err.value)


def test_optional_offline_model_round_trip():
    root = os.getenv("SEQUENCE_NAMES_DIR")
    if not root:
        pytest.skip("Set SEQUENCE_NAMES_DIR to the local assets and calibration directory")
    folder = Path(root)
    with patch("socket.socket.connect", side_effect=AssertionError("unexpected network")):
        resolver = SequenceNameResolver(folder, folder / "calibration.json")
        assert list(resolver.find("No deliveries are scheduled for this Monday.")) == []
        prefix = "Keep this note. " * 160
        text = prefix + "Case assigned to Tamika Fuller with Alderling Fabrication LLC."
        hits = list(resolver.find(text))
        assert {(f.kind, text[f.start : f.end]) for f in hits} >= {
            ("PERSON", "Tamika Fuller"),
            ("ORG", "Alderling Fabrication LLC"),
        }
        vault = TokenVault()
        tokenizer = SemanticTokenizer(vault, [resolver])
        clean = tokenizer.tokenize(text)
        assert "Tamika" not in clean and "Alderling" not in clean
        assert TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), clean) == text
