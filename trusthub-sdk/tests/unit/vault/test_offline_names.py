"""Synthetic regressions, runnable using unittest and the installed Trust Hub SDK."""
import unittest
from unittest.mock import patch

from trusthub.vault import SemanticTokenizer, TokenVault
from trusthub.vault.offline_names import OfflineNamesResolver
from trusthub.vault.resolvers import SensitivityResolver
from trusthub.vault.tokens import TOKEN


class LocalNameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = OfflineNamesResolver()

    def test_contract(self) -> None:
        self.assertIsInstance(self.detector, SensitivityResolver)
        self.assertEqual(self.detector.classify_fields(["$.id"]), {})
        for text in ("", "   ", "\n;;;:!!"):
            self.assertEqual(list(self.detector.find(text)), [])

    def test_mixed_entities(self) -> None:
        text = "Please call Elodie Varnell at Juniper Rail Logistics today."
        result = [(text[f.start:f.end], f.kind) for f in self.detector.find(text)]
        self.assertEqual(result, [("Elodie Varnell", "PERSON"), ("Juniper Rail Logistics", "ORG")])

    def test_unicode_offsets(self) -> None:
        text = "Signed: Hénri Marek-Jones\nPhone: 000"
        self.assertEqual([text[f.start:f.end] for f in self.detector.find(text)],
                         ["Hénri Marek-Jones"])

    def test_no_external_service(self) -> None:
        with patch("socket.socket", side_effect=AssertionError("network access")):
            result = list(self.detector.find("Dr. Odile Renshaw signed the request."))
        self.assertTrue(result)

    def test_independent_requests(self) -> None:
        text = "To: Akira Nozawa\nFrom: Deanna Stonehouse\nPayment due in May."
        first = list(self.detector.find(text))
        self.assertTrue(all("\n" not in text[f.start:f.end] for f in first))
        self.assertEqual([text[f.start:f.end] for f in first], ["Akira Nozawa", "Deanna Stonehouse"])
        self.assertEqual(list(self.detector.find("The invoice is due next week.")), [])
        self.assertEqual(first, list(self.detector.find(text)))

    def test_restore(self) -> None:
        raw = "Mrs Laurel Evans called the office."
        vault = TokenVault()
        coded = SemanticTokenizer(vault, [self.detector]).tokenize(raw)
        self.assertNotIn("Laurel", coded)
        self.assertNotIn("Evans", coded)
        self.assertEqual(TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), coded), raw)

    def test_bounded_span(self) -> None:
        raw = " ".join(["Lorna Faircloud"] * 300)
        pieces = list(self.detector.find(raw))
        self.assertTrue(pieces)
        self.assertTrue(all(0 <= p.start < p.end <= len(raw) for p in pieces))
        self.assertTrue(all(len(raw[p.start:p.end].split()) <= 10 for p in pieces))
        self.assertTrue(all(a.end <= b.start for a,b in zip(pieces,pieces[1:])))


if __name__ == "__main__":
    unittest.main()
