"""Offline name detection on invented examples."""

import unittest

from trusthub.vault.fast_names import FastNameResolver
from trusthub.vault.resolvers import PatternResolver, SensitivityResolver
from trusthub.vault.tokenizer import SemanticTokenizer
from trusthub.vault.tokens import TOKEN, TokenVault


class TestFastNameResolver(unittest.TestCase):
    def setUp(self) -> None:
        self.resolver = FastNameResolver()

    def spans(self, text: str) -> list[tuple[str, str]]:
        return [(f.kind, text[f.start:f.end]) for f in self.resolver.find(text)]

    def test_protocol_and_empty_input(self) -> None:
        self.assertIsInstance(self.resolver, SensitivityResolver)
        self.assertEqual(self.resolver.classify_fields(["$.user", "$.office"]), {})
        self.assertEqual(self.spans(""), [])
        self.assertEqual(self.spans("  \r\n\t—"), [])

    def test_adds_coverage_to_patterns(self) -> None:
        name = "Orla Velladine"
        text = f"I met {name} on Monday."
        baseline = SemanticTokenizer(TokenVault(), [PatternResolver()]).tokenize_text(text)
        self.assertIn(name, baseline)
        self.assertEqual(self.spans(text), [("PERSON", name)])

    def test_offsets_survive_unicode_and_crlf(self) -> None:
        text = "☕\r\nPatient: Zora O’Kenth-Mara\r\nClient: Åse Ørn-Lund\n"
        self.assertEqual(self.spans(text), [
            ("PERSON", "Zora O’Kenth-Mara"), ("PERSON", "Åse Ørn-Lund")
        ])

    def test_particles_initials_and_newline(self) -> None:
        text = "Dr. Ana D. van der Zeel\nS. Quimby called."
        self.assertEqual(self.spans(text), [
            ("PERSON", "Ana D. van der Zeel"), ("PERSON", "S. Quimby")
        ])

    def test_surname_first_and_separate_companies(self) -> None:
        text = 'Name: "Tembor, Mia"\nFern & Cliff LLP\nAlder Wind S.r.l.'
        self.assertEqual(self.spans(text), [
            ("PERSON", "Tembor, Mia"), ("ORG", "Fern & Cliff LLP"), ("ORG", "Alder Wind S.r.l.")
        ])

    def test_lowercase_introduction(self) -> None:
        self.assertEqual(self.spans("this is tessa marchwood from moonstone labs."), [
            ("PERSON", "tessa marchwood"), ("ORG", "moonstone labs")
        ])

    def test_chat_turn(self) -> None:
        self.assertEqual(self.spans("[09:05] Ivo: I will attend."), [("PERSON", "Ivo")])

    def test_two_people(self) -> None:
        self.assertEqual(self.spans("Ena Vint and Cali Duval agreed."), [
            ("PERSON", "Ena Vint"), ("PERSON", "Cali Duval")
        ])

    def test_delimited_fields(self) -> None:
        self.assertEqual(self.spans("82|JAVRO|CLYNE|17"), [
            ("PERSON", "JAVRO"), ("PERSON", "CLYNE")
        ])
        self.assertEqual(self.spans("ID|VOLLER^MILA^Z|"), [("PERSON", "VOLLER^MILA^Z")])

    def test_leave_routine_language_visible(self) -> None:
        for text in (
            "We have confirmed your booking.",
            "The meeting is on Friday, January 9.",
            "Please review the invoice and call me tomorrow.",
            "Hi, I am ready to go.",
            "Sender: noreply@example.invalid",
            "Approval Status\nPayment Terms and Conditions",
            "The patient is responding well to treatment.",
            "AB1234 091 7 88",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.spans(text), [])

    def test_no_memory_across_documents(self) -> None:
        self.assertTrue(self.spans("Dr. Rovel called."))
        self.assertEqual(self.spans("the rovel was blue."), [])

    def test_tokenizer_round_trip(self) -> None:
        text = "Mila K. von Rosen from Violet Orchard LLC signed.\r\nMila called."
        vault = TokenVault()
        tokenizer = SemanticTokenizer(vault, [PatternResolver(), self.resolver])
        result = tokenizer.tokenize_text(text)
        for part in ("Mila", "Rosen", "Violet", "Orchard"):
            self.assertNotIn(part, result)
        self.assertIn(" signed.\r\n", result)
        self.assertEqual(TOKEN.sub(lambda m: vault.value_of(m.group()) or m.group(), result), text)


if __name__ == "__main__":
    unittest.main()
