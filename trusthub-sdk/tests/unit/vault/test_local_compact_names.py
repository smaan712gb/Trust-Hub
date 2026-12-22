"""Contract tests for the opt-in compact local resolver."""

from threading import Lock
from types import SimpleNamespace

import pytest

from trusthub.exceptions import VaultResolverError
from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault import local_compact_names as module


def stub(monkeypatch, chunks, spans):
    class Engine:
        def infer(self, text):
            return chunks

    resolver = module.LocalCompactNameResolver.__new__(module.LocalCompactNameResolver)
    resolver._engine = Engine()
    resolver._lock = Lock()
    monkeypatch.setattr(module, "consensus", lambda text, rows, config: spans)
    return resolver


def test_missing_model_fails_closed(tmp_path):
    with pytest.raises(VaultResolverError, match="Could not load local compact detector"):
        module.LocalCompactNameResolver(tmp_path)


@pytest.mark.parametrize("threads", [0, 9, True, 2.0])
def test_invalid_threads(tmp_path, threads):
    with pytest.raises(ValueError, match="threads"):
        module.LocalCompactNameResolver(tmp_path, threads=threads)


def test_digests_are_checked(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(module, "ARTIFACT_HASHES", {"test": hashlib.sha256(b"ok").hexdigest()})
    (tmp_path / "test").write_bytes(b"ok")
    module._verify_artifact(tmp_path)
    (tmp_path / "test").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        module._verify_artifact(tmp_path)


def test_default_artifact_profile_preserves_reference_hashes():
    assert module._artifact_hashes(None) is module.ARTIFACT_HASHES


def test_explicit_artifact_profile_uses_its_own_digests(tmp_path, monkeypatch):
    import hashlib

    expected = hashlib.sha256(b"candidate").hexdigest()
    monkeypatch.setattr(module, "ARTIFACT_PROFILES", {"test-profile": {"config.json": expected}})
    (tmp_path / "config.json").write_bytes(b"candidate")

    module._verify_artifact(tmp_path, module._artifact_hashes("test-profile"))
    (tmp_path / "config.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        module._verify_artifact(tmp_path, module._artifact_hashes("test-profile"))


def test_unknown_artifact_profile_fails_closed(tmp_path):
    with pytest.raises(ValueError, match="Unknown local model artifact profile"):
        module.LocalCompactNameResolver(tmp_path, artifact_profile="unknown-profile")


def test_findings_are_deduplicated_and_roundtrip(monkeypatch):
    resolver = stub(monkeypatch, [[], []], [(0, 8, "PERSON")])
    text = "Ada Vale arrived."
    findings = resolver.find(text)
    assert [(f.start, f.end, f.kind) for f in findings] == [(0, 8, "PERSON")]
    vault = TokenVault()
    output = SemanticTokenizer(vault, [resolver]).tokenize(text)
    assert "Ada Vale" not in output
    assert any(value == "Ada Vale" for _, value in vault.known_values())
    assert resolver.classify_fields(["$.name"]) == {}


class StaticFindings:
    def __init__(self, findings):
        self.findings = findings

    def find(self, _text):
        return list(self.findings)

    def classify_fields(self, _paths):
        return {}


def token_mask(text, output, vault):
    from trusthub.vault.tokens import TOKEN

    mask = bytearray(len(text))
    source_pos = output_pos = 0
    for match in TOKEN.finditer(output):
        literal = output[output_pos : match.start()]
        assert text[source_pos : source_pos + len(literal)] == literal
        source_pos += len(literal)
        value = vault.value_of(match.group())
        if value is None:
            value = match.group()
        else:
            mask[source_pos : source_pos + len(value)] = b"\1" * len(value)
        assert text[source_pos : source_pos + len(value)] == value
        source_pos += len(value)
        output_pos = match.end()
    assert text[source_pos:] == output[output_pos:]
    return mask


def test_reference_preserving_union_keeps_reference_and_pattern_masks():
    text = "ABCDEFGHIJKLMN"
    reference = StaticFindings([module.Finding(0, 4, "ORG", "reference")])
    candidate = StaticFindings([
        module.Finding(2, 6, "PERSON", "candidate-overlap"),
        module.Finding(6, 10, "PERSON", "candidate-addition"),
    ])
    patterns = StaticFindings([module.Finding(10, 14, "EMAIL", "pattern")])
    union = module.ReferencePreservingNameUnionResolver(reference, candidate, patterns)

    reference_vault = TokenVault()
    reference_output = SemanticTokenizer(reference_vault, [patterns, reference]).tokenize(text)
    union_vault = TokenVault()
    union_output = SemanticTokenizer(union_vault, [patterns, union]).tokenize(text)
    reference_mask = token_mask(text, reference_output, reference_vault)
    union_mask = token_mask(text, union_output, union_vault)

    assert all(not protected or union_mask[i] for i, protected in enumerate(reference_mask))
    assert all(union_mask[i] for i in range(6, 10))
    assert [(f.start, f.end, f.kind) for f in union.find(text)] == [
        (0, 4, "ORG"),
        (6, 10, "PERSON"),
    ]


def test_invalid_span_is_not_returned(monkeypatch):
    resolver = stub(monkeypatch, [[]], [(0, 2, "PERSON"), (4, 100, "ORG")])
    with pytest.raises(VaultResolverError, match="Local compact detection failed"):
        resolver.find("ab cd")


def test_empty_text(monkeypatch):
    resolver = stub(monkeypatch, [], [])
    assert resolver.find("") == []


def test_long_unicode_window_is_split_to_the_model_token_budget():
    np = pytest.importorskip("numpy")

    class DenseTokenizer:
        def encode(self, text, add_special_tokens=True):
            offsets = [(i, i + 1) for i in range(len(text))]
            ids = list(range(len(offsets)))
            special = [0] * len(offsets)
            word_ids = [0] * len(offsets)
            if add_special_tokens:
                ids = [101, *ids, 102]
                offsets = [(0, 0), *offsets, (0, 0)]
                special = [1, *special, 1]
                word_ids = [None, *word_ids, None]
            return SimpleNamespace(
                ids=ids,
                offsets=offsets,
                special_tokens_mask=special,
                word_ids=word_ids,
                attention_mask=[1] * len(ids),
                type_ids=[0] * len(ids),
            )

    class Session:
        def __init__(self):
            self.sequence_lengths = []

        def run(self, _outputs, feed):
            length = feed["input_ids"].shape[1]
            self.sequence_lengths.append(length)
            return [np.zeros((1, length, 5), dtype=np.float32)]

    engine = module._Engine.__new__(module._Engine)
    engine.tok = DenseTokenizer()
    engine.limit = 8
    engine.labels = dict(enumerate(module.LABELS))
    engine.ids = [1, 2, 3, 4]
    engine.other = [0]
    engine.inputs = {"input_ids", "attention_mask", "token_type_ids"}
    engine.sess = Session()
    text = "🙂e\u0301" + "x" * 16

    chunks = engine.infer(text)

    assert len(engine.sess.sequence_lengths) > 1
    assert max(engine.sess.sequence_lengths) <= engine.limit
    covered = {i for rows in chunks for start, end, *_ in rows for i in range(start, end)}
    assert set(range(len(text))) <= covered
    assert all(text[start:end] for rows in chunks for start, end, *_ in rows)


def test_failure_does_not_leak_text(monkeypatch):
    resolver = stub(monkeypatch, [[]], [])

    def fail(text, rows, config):
        raise RuntimeError(text)

    monkeypatch.setattr(module, "consensus", fail)
    with pytest.raises(VaultResolverError) as error:
        resolver.find("synthetic secret")
    assert "synthetic secret" not in str(error.value)
    assert error.value.__suppress_context__
