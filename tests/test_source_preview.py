"""The sources of an answer: parsed, matched to the answer, and highlighted."""

import unittest

import pymupdf

from document_assistant.pdf_reader import render_pdf_pages
from document_assistant.source_preview import (
    Excerpt,
    answer_lines,
    cited_excerpts,
    parse_excerpt,
)


def _letter(*lines: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    for number, line in enumerate(lines):
        page.insert_text((72, 72 + 20 * number), line)
    return document.tobytes()


class ParseExcerptTests(unittest.TestCase):
    def test_a_library_excerpt_names_its_document_and_page(self) -> None:
        excerpt = parse_excerpt(
            "Document: Strom (2026).pdf (category Energy, saved 2026-11-24)\n"
            "[Page 2]\nZahlbar bis 15.11.2026\n"
        )

        self.assertEqual(excerpt.document, "Strom (2026).pdf")
        self.assertEqual(excerpt.page, 2)
        self.assertEqual(excerpt.text, "Zahlbar bis 15.11.2026")
        self.assertEqual(len(excerpt.header), 2)

    def test_an_excerpt_of_the_open_document_has_no_document_name(self) -> None:
        excerpt = parse_excerpt("[Page 1]\nKündigungsfrist drei Monate")

        self.assertIsNone(excerpt.document)
        self.assertEqual(excerpt.page, 1)


class CitedExcerptsTests(unittest.TestCase):
    EXCERPTS = (
        Excerpt([], "Zahlbar bis 15.11.2026", "strom.pdf", 1),
        Excerpt([], "Nachzahlung: 86,40 EUR", "strom.pdf", 1),
        Excerpt([], "Kündigungsfrist drei Monate", "miete.pdf", 2),
        Excerpt([], "A passage of the open document", None, 1),
    )

    def test_the_pages_the_answer_names_are_linked_once(self) -> None:
        (cited,) = cited_excerpts(self.EXCERPTS, "Pay 86,40 EUR [Strom.pdf, page 1].")

        self.assertEqual((cited.document, cited.page), ("strom.pdf", 1))
        self.assertEqual(cited.text, "Zahlbar bis 15.11.2026\nNachzahlung: 86,40 EUR")

    def test_without_a_named_document_all_saved_pages_are_linked(self) -> None:
        cited = cited_excerpts(self.EXCERPTS, "You have two letters.")

        self.assertEqual(
            [(excerpt.document, excerpt.page) for excerpt in cited],
            [("strom.pdf", 1), ("miete.pdf", 2)],
        )


class AnswerLinesTests(unittest.TestCase):
    PASSAGE = (
        "Stadtwerke Beispiel\n"
        "Nachzahlung: 86,40 EUR\n"
        "Zahlbar bis 15.11.2026\n"
        "Vielen Dank für Ihr Vertrauen"
    )

    def test_lines_with_the_answers_amounts_and_dates_are_chosen(self) -> None:
        lines = answer_lines(
            self.PASSAGE, "You have to pay 86.40 EUR by 15.11.2026 [Page 1]."
        )

        self.assertEqual(lines, ["Nachzahlung: 86,40 EUR", "Zahlbar bis 15.11.2026"])

    def test_a_value_on_its_own_line_brings_its_label(self) -> None:
        passage = "Grundpreis\n120,00 €\nRechnungsbetrag (brutto)\n1.336,00 €"

        lines = answer_lines(passage, "The bill is 1,336.00 EUR.")

        self.assertEqual(lines, ["Rechnungsbetrag (brutto)", "1.336,00 €"])

    def test_without_a_matching_line_the_whole_passage_is_chosen(self) -> None:
        lines = answer_lines(self.PASSAGE, "The letter is from your energy supplier.")

        self.assertEqual(len(lines), 4)


class HighlightTests(unittest.TestCase):
    def test_text_found_on_the_page_is_highlighted(self) -> None:
        letter = _letter("Nachzahlung: 86,40 EUR", "Zahlbar bis 15.11.2026")

        plain = render_pdf_pages(letter)
        marked = render_pdf_pages(letter, highlights={1: ["Zahlbar bis 15.11.2026"]})

        self.assertEqual(plain.marked, 0)
        self.assertEqual(marked.marked, 1)
        self.assertNotEqual(plain.images, marked.images)

    def test_an_amount_is_not_highlighted_inside_a_larger_amount(self) -> None:
        letter = _letter("Nettokaltmiete 1.250,00 EUR")

        rendered = render_pdf_pages(letter, highlights={1: ["250,00 EUR"]})

        self.assertEqual(rendered.marked, 0)

    def test_an_amount_is_highlighted_only_where_it_stands_alone(self) -> None:
        letter = _letter("Nettokaltmiete 1.250,00 EUR", "Vorauszahlung 250,00 EUR")

        rendered = render_pdf_pages(letter, highlights={1: ["250,00 EUR"]})

        # Found twice as characters, but only once as whole words.
        self.assertEqual(rendered.marked, 1)

    def test_text_not_on_the_page_is_not_highlighted(self) -> None:
        letter = _letter("Nachzahlung: 86,40 EUR")

        rendered = render_pdf_pages(letter, highlights={1: ["Kündigung"], 5: ["x"]})

        self.assertEqual(rendered.marked, 0)
        self.assertEqual(rendered.page_count, 1)


if __name__ == "__main__":
    unittest.main()
