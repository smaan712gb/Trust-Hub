"""Small artificial weights isolate alignment and boundary behavior from training."""

from __future__ import annotations

import unittest

from trusthub.vault.context_names import ContextNameResolver
from trusthub.vault.resolvers import SensitivityResolver


class TestContextNames(unittest.TestCase):
    def setUp(self) -> None:
        self.recognizer = ContextNameResolver(
            frozenset(),
            {
                "bias": (1, 0, 0),
                "s=Title": (0, 4, 0),
                "s=UP": (0, 4, 0),
                "s=Mixed": (0, 4, 0),
                "r=business": (0, 0, 9),
            },
            bias=0,
        )

    def spans(self, text: str) -> list[tuple[str, str]]:
        return [(text[x.start:x.end], x.kind) for x in self.recognizer.find(text)]

    def test_no_customer_list_or_field_classifications(self) -> None:
        self.assertIsInstance(self.recognizer, SensitivityResolver)
        self.assertEqual(dict(self.recognizer.classify_fields(["$.person"])), {})
        self.assertEqual(self.spans(""), [])
        self.assertEqual(self.spans("4.03, 19:30 - later."), [])

    def test_casefold_keeps_unicode_offsets(self) -> None:
        self.assertEqual(self.spans("straße 🪁 Ida Ruiz\nZoë Baird."),
                         [("Ida Ruiz", "PERSON"), ("Zoë Baird", "PERSON")])

    def test_initial_and_hyphen_stay_with_surname(self) -> None:
        self.assertEqual(self.spans("sent by Q. LÓPEZ-FROST; done."),
                         [("Q. LÓPEZ-FROST", "PERSON")])

    def test_separate_rows_do_not_merge(self) -> None:
        self.assertEqual(self.spans("Ivy Lake\nNorth Vale"),
                         [("Ivy Lake", "PERSON"), ("North Vale", "PERSON")])

    def test_diacritics_and_possessive_suffix(self) -> None:
        self.assertEqual(self.spans("for Élodie Adams’s review"),
                         [("Élodie Adams", "PERSON")])

    def test_company_designator_needs_a_name(self) -> None:
        self.assertEqual(self.spans("LLC"), [])
        self.assertEqual(self.spans("Mellowfern Repair LLC"), [("Mellowfern Repair LLC", "ORG")])

    def test_column_label_reaches_lowercase_names_and_not_adjacent_ids(self) -> None:
        text = "name|employer|account_id\nsilvi nairo|fogwick motoring|90012\n"
        self.assertEqual(self.spans(text), [("silvi nairo", "PERSON"), ("fogwick motoring", "ORG")])

    def test_combining_accent_does_not_move_next_match(self) -> None:
        text = "🌿 for A\u0301lia Wren, settled."
        self.assertEqual(self.spans(text), [("A\u0301lia Wren", "PERSON")])

    def test_does_not_cross_an_empty_table_cell(self) -> None:
        self.assertEqual(self.spans("Ivy\t\tRowan"), [("Ivy", "PERSON"), ("Rowan", "PERSON")])
