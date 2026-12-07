"""A letter that asks for documents: the documents it lists do not say what the letter is."""

import unittest

from document_assistant.business_classifier import classify_text, without_listed_documents
from document_assistant.business_documents import OTHER, TAX_OFFICE

# A tax adviser asks for documents; the list names a credit note, a lease, and invoices.
ADVISER_LETTER = """Unterlagen für die Anfrage des Finanzamts und die EÜR 2026
Sehr geehrte Frau Weber,
das Finanzamt hat mit Schreiben vom 10.11.2026 Unterlagen angefordert (Frist 11.12.2026).
senden Sie uns bitte bis zum 07.12.2026 folgende Unterlagen:
Checkliste
1
Kontoauszüge Geschäftskonto Oktober und November 2026
2
Gutschrift des Stoffkontors zur Rechnung SK-26-3317
3
Gewerbemietvertrag und Gewerbeummeldung
Bitte ergänzen Sie
Kassenbestand am 30.11.2026:
Steuerberatung Clara Beispiel
Kanzleiweg 6 · 00761 Musterbach"""
# The tax office itself asks for documents: its name heads the letter.
TAX_OFFICE_LETTER = """Einkommensteuer 2025 – Anforderung von Unterlagen
Sehr geehrte Frau Weber,
zur Bearbeitung Ihrer Einkommensteuererklärung 2025 benötigen wir noch Unterlagen.
Bitte reichen Sie ein
1
Mietvertrag über die Gewerberäume Gartenstraße 23
2
Rechnungen zu den Arbeitsgeräten 2025
Frist
Bitte einreichen bis: 11.12.2026
Finanzamt Musterbach
Am Finanzpark 4 · 00762 Musterbach"""


class ListedDocumentsTests(unittest.TestCase):
    def test_the_listed_documents_are_left_out_and_the_letter_around_them_is_kept(self) -> None:
        kept = without_listed_documents(ADVISER_LETTER)

        self.assertNotIn("Gutschrift", kept)
        self.assertNotIn("Gewerbemietvertrag", kept)
        self.assertIn("folgende Unterlagen", kept)
        self.assertIn("Bitte ergänzen Sie", kept)
        self.assertIn("Steuerberatung Clara Beispiel", kept)

    def test_a_tax_advisers_request_is_no_credit_note_and_no_letter_of_the_tax_office(self) -> None:
        self.assertEqual(classify_text(ADVISER_LETTER, "Steuerberatung_Unterlagenanforderung.pdf").category, OTHER)

    def test_the_tax_offices_own_request_stays_a_letter_of_the_tax_office(self) -> None:
        self.assertEqual(classify_text(TAX_OFFICE_LETTER, "Anforderung_Unterlagen.pdf").category, TAX_OFFICE)

    def test_a_list_without_an_end_is_cut_off_after_its_longest_length(self) -> None:
        text = "\n".join(["folgende Unterlagen:", *(f"Rechnung {number}" for number in range(60)), "Ende"])

        kept = without_listed_documents(text).splitlines()

        self.assertEqual(kept[0], "folgende Unterlagen:")
        self.assertIn("Ende", kept)
        self.assertLess(len(kept), 25)


if __name__ == "__main__":
    unittest.main()
