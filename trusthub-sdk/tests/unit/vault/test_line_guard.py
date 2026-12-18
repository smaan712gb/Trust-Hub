"""Artificial records only. No model, service or customer data."""

from __future__ import annotations

import unittest

from trusthub.vault import PatternResolver, SemanticTokenizer, TokenVault
from trusthub.vault.line_guard import LineGuard
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokens import TOKEN

_EXAMPLES = [
    ("Meet Daro Aban at noon.", [("Daro Aban", "PERSON")]),
    ("We met with Sorel Etano today.", [("Sorel Etano", "PERSON")]),
    ("Guest: rolan tenzi", [("rolan tenzi", "PERSON")]),
    ("Please send the report tomorrow.", []),
    ("The meeting is at 09:30.", []),
    ("Spoke to Hula Viris.", [("Hula Viris", "PERSON")]),
    ("Hi Vesta, I will attend.", [("Vesta", "PERSON")]),
    ("The morning delivery is ready.", []),
]
_NOTE = "We met with Sari Kelta today."


class TestLineGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.guard = LineGuard(_EXAMPLES)

    def test_adds_coverage_to_patterns(self) -> None:
        base = [PatternResolver()]
        self.assertEqual(SemanticTokenizer(TokenVault(), base).tokenize_text(_NOTE), _NOTE)
        vault = TokenVault()
        clean = SemanticTokenizer(vault, [*base, self.guard]).tokenize_text(_NOTE)
        self.assertNotIn("Sari", clean)
        self.assertNotIn("Kelta", clean)
        self.assertEqual(TOKEN.sub("...", clean), "We met with ... today.")
        self.assertEqual(TOKEN.sub(lambda m: vault.value_of(m[0]) or m[0], clean), _NOTE)

    def test_adjacent_lines_cannot_change_findings_on_this_line(self) -> None:
        expected = [(f.start, f.end, f.kind) for f in self.guard.find(_NOTE)]
        self.assertTrue(expected)
        for sep in ("\n", "\r", "\r\n", "\u2028", "\u2029"):
            prefix = "🗂 Cover sheet" + sep
            a = len(prefix)
            b = a + len(_NOTE)
            text = prefix + _NOTE + sep + "Summary for tomorrow."
            actual = [(f.start - a, f.end - a, f.kind) for f in self.guard.find(text)
                      if f.start < b and a < f.end]
            self.assertEqual(actual, expected)

    def test_repeated_identical_lines(self) -> None:
        line = "Guest: pola tinis"
        text = "\n".join([line] * 3)
        found = [text[f.start:f.end] for f in self.guard.find(text)]
        self.assertEqual(found, ["pola tinis"] * 3)

    def test_ordinary_text_and_time(self) -> None:
        self.assertEqual(list(self.guard.find("The meeting is at 10:30.")), [])
        self.assertEqual(list(self.guard.find("Please send the report tomorrow.")), [])

    def test_empty_input(self) -> None:
        self.assertEqual(list(self.guard.find("")), [])
        self.assertEqual(list(self.guard.find("\n\t  \r\n")), [])

    def test_can_share_a_resolver_without_online_learning(self) -> None:
        before = list(self.guard.find(_NOTE))
        list(self.guard.find("New document with many unrelated fields. " * 100))
        self.assertEqual(before, list(self.guard.find(_NOTE)))
        self.assertEqual(before, list(LineGuard(_EXAMPLES).find(_NOTE)))

    def test_number_classifier_and_offset(self) -> None:
        guard = LineGuard([
            *_EXAMPLES,
            ("Invoice dated 02/02/2023.", []),
            ("Member 77660524", [("77660524", "OTHERID")]),
            ("Member 71663277", [("71663277", "OTHERID")]),
        ])
        text = "🌱\r\nMember 77001234"
        numbers = [text[f.start:f.end] for f in guard.find(text) if f.kind == "NUMBER"]
        self.assertEqual(numbers, ["77001234"])

    def test_no_structured_positives(self) -> None:
        guard = LineGuard([*_EXAMPLES, ("Order ZT-001422", [])])
        self.assertFalse(any(f.kind == "NUMBER" for f in guard.find("Member 78007735")))

    def test_protocol(self) -> None:
        self.assertIsInstance(self.guard, SensitivityResolver)
        self.assertEqual(self.guard.classify_fields(["$.row.title"]), {})

    def test_rejects_no_examples(self) -> None:
        with self.assertRaises(ValueError):
            LineGuard([])

    def test_rejects_empty_label(self) -> None:
        with self.assertRaises(ValueError):
            LineGuard([("The meeting is at noon.", [("", "PERSON")])])

    def test_no_name_labels(self) -> None:
        with self.assertRaises(ValueError):
            LineGuard([("No names here.", [])])


if __name__ == "__main__":
    unittest.main()
