"""Local name boundaries and integrity, without downloading any model."""

import json
from pathlib import Path

import pytest

from trusthub.vault.mentions import MentionResolver, _groups, _words


def test_linked_name_extends_in_both_directions():
    # Only the middle word has strong independent evidence.
    text = "From Nía O’Laren-Wu Jr. today"
    words = _words(text)
    assert [text[a:b] for a, b in words] == ["From", "Nía", "O’Laren-Wu", "Jr", "today"]
    ((i, j),) = _groups([False, False, True, False, False], [False, True, True, False])
    assert text[words[i][0] : words[j - 1][1]] == "Nía O’Laren-Wu Jr"


def test_unlinked_neighbors_stay_separate():
    assert list(_groups([True, True, False, False], [False, False, True])) == [(0, 1), (1, 2)]
    assert list(_groups([True], [])) == [(0, 1)]
    assert list(_groups([], [])) == []
    with pytest.raises(ValueError, match="boundary counts"):
        list(_groups([True, True], []))


def test_wrong_model_data_is_rejected_locally(tmp_path):
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="tokenizer.json"):
        MentionResolver(tmp_path)


def test_classifier_has_one_weight_per_feature():
    import trusthub.vault.mentions as module

    weights = json.loads(Path(module.__file__).with_name("mentions.json").read_bytes())
    assert set(weights) == {"member", "join"}
    assert len(weights["member"]) == 112
    assert len(weights["join"]) == 71
