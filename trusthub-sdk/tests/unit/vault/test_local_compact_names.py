"""Contract tests for the opt-in compact local resolver."""

from threading import Lock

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


def test_invalid_span_is_not_returned(monkeypatch):
    resolver = stub(monkeypatch, [[]], [(0, 2, "PERSON"), (4, 100, "ORG")])
    with pytest.raises(VaultResolverError, match="Local compact detection failed"):
        resolver.find("ab cd")


def test_empty_text(monkeypatch):
    resolver = stub(monkeypatch, [], [])
    assert resolver.find("") == []


def test_failure_does_not_leak_text(monkeypatch):
    resolver = stub(monkeypatch, [[]], [])

    def fail(text, rows, config):
        raise RuntimeError(text)

    monkeypatch.setattr(module, "consensus", fail)
    with pytest.raises(VaultResolverError) as error:
        resolver.find("synthetic secret")
    assert "synthetic secret" not in str(error.value)
    assert error.value.__suppress_context__
