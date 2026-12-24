"""Offline checks for the optional resolver. Run with the pinned local artifacts."""

from __future__ import annotations

import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from trusthub.exceptions import VaultResolverError
from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokens import TOKEN

from ..sensitive_values import EVERYTHING
from .decoder import align, decode, words
from .models import _checked
from .resolver import PairedNameResolver


class NameTests(unittest.TestCase):
    models: Path
    resolver: PairedNameResolver

    @classmethod
    def setUpClass(cls):
        cls.resolver = PairedNameResolver(cls.models)

    def test_strict_alone_misses_person_and_company(self):
        raw = "Melina Corbett renewed the plan for Timbertrail Kitchens on Monday."
        strict = PatternResolver(EVERYTHING, strict=True)
        basic = SemanticTokenizer(TokenVault(), [strict]).tokenize(raw)
        self.assertIn("Melina Corbett", basic)
        self.assertIn("Timbertrail Kitchens", basic)
        vault = TokenVault()
        hidden = SemanticTokenizer(vault, [strict, self.resolver]).tokenize(raw)
        for word in ("Melina", "Corbett", "Timbertrail", "Kitchens"):
            self.assertNotIn(word, hidden)
        self.assertEqual(TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), hidden), raw)

    def test_utf8_positions_and_kinds(self):
        text = "🎂 Ana-María Dallaire called from Cinder Valley Signs."
        got = [(v.kind, text[v.start : v.end]) for v in self.resolver.find(text)]
        self.assertEqual(got, [("PERSON", "Ana-María Dallaire"), ("ORG", "Cinder Valley Signs")])

    def test_chat(self):
        text = "rachel: can you check the van?\nemir: yes\nrachel: okay"
        got = [text[v.start : v.end] for v in self.resolver.find(text)]
        self.assertEqual(got, ["rachel", "emir", "rachel"])

    def test_after_first_window(self):
        text = (
            "The parcel is ready for collection. " * 48
            + "Call Emmett Laroche at Coastwind Appliances."
        )
        got = [text[v.start : v.end] for v in self.resolver.find(text)]
        self.assertIn("Emmett Laroche", got)
        self.assertIn("Coastwind Appliances", got)

    def test_empty_and_plain(self):
        self.assertIsInstance(self.resolver, SensitivityResolver)
        self.assertEqual(self.resolver.classify_fields(["$.name"]), {})
        for text in ["", " \n ", "-/.", "It is raining. The window is open."]:
            self.assertEqual(self.resolver.find(text), [])

    def test_runtime_failure(self):
        with (
            patch.object(self.resolver._models, "pieces", side_effect=ValueError("not public")),
            self.assertRaises(VaultResolverError) as err,
        ):
            self.resolver.find("Keep this private")
        self.assertNotIn("not public", str(err.exception))
        self.assertNotIn("private", str(err.exception))

    def test_oversized_is_refused(self):
        with self.assertRaises(VaultResolverError):
            self.resolver.find("z" * 16385)

    def test_artifact_tampering(self):
        with tempfile.TemporaryDirectory() as root:
            bad = Path(root) / "tokenizer.json"
            bad.write_bytes(b"{}")
            with self.assertRaises(VaultResolverError):
                _checked(bad, "0" * 64)

    def test_aligned_probability(self):
        # The second word includes only one character of the third token.
        rows = align(
            [(0, 2), (3, 6)],
            [
                (0, 2, 0.75, 0, 0, 0, 0, 0, 0, 0, 5),
                (2, 5, 0.25, 0, 0, 0, 0, 0, 0, 0, 6),
                (5, 7, 1, 0, 0, 0, 0, 0, 0, 0, 7),
            ],
        )
        self.assertAlmostEqual(rows[1][0], 0.5)

    def test_no_bridge_across_lines(self):
        text = "Rana Lee\nBrio Mills"
        self.assertEqual(
            decode(text, words(text), [2] * 4, [1] * 4, 0), [(0, 8, "PERSON"), (9, 19, "PERSON")]
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    NameTests.models = parser.parse_args().models
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(NameTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.testsRun or not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
