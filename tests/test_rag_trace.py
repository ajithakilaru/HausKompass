import unittest

import numpy as np

from document_assistant.answer_checks import lacks_citation
from document_assistant.document_embeddings import DocumentIndex
from document_assistant.rag_trace import document_trace, library_trace, passage_label


class RetrievalTraceTests(unittest.TestCase):
    def test_document_trace_ranks_passages_and_marks_the_ones_sent(self) -> None:
        index = DocumentIndex(
            chunks=["[Page 1]\na", "[Page 1]\nb", "[Page 2]\nc"],
            vectors=np.array([[1, 0], [0, 1], [0.8, 0.6]], dtype=np.float32),
        )

        trace = document_trace(
            index, np.array([1, 0], dtype=np.float32), "masked", "test-model", 2
        )

        self.assertEqual(trace.dimensions, 2)
        self.assertEqual(trace.searched, "3 passages of this document")
        self.assertEqual(
            [(p.label, round(p.similarity, 2), p.sent_to_model) for p in trace.passages],
            [
                ("#1 Page 1", 1.0, True),
                ("#2 Page 2", 0.8, True),
                ("#3 Page 1", 0.0, False),
            ],
        )

    def test_library_trace_names_the_document_of_each_passage(self) -> None:
        results = [
            {
                "document": "kfz.pdf",
                "passages": ["[Page 2]\nPrämie"],
                "passage_similarity": [0.4],
            },
            {
                "document": "strom.pdf",
                "passages": ["[Page 1]\nStrom"],
                "passage_similarity": [0.7],
            },
        ]

        trace = library_trace(results, np.zeros(5), "masked", "test-model", 7)

        self.assertEqual(
            [passage.label for passage in trace.passages],
            ["#1 strom.pdf · Page 1", "#2 kfz.pdf · Page 2"],
        )
        self.assertTrue(all(passage.sent_to_model for passage in trace.passages))
        self.assertIn("7 saved documents", trace.searched)

    def test_passage_without_page_label(self) -> None:
        self.assertEqual(passage_label("plain text"), "Excerpt")


class CitationCheckTests(unittest.TestCase):
    def test_facts_without_a_source_are_reported(self) -> None:
        self.assertTrue(lacks_citation("Pay 768,00 EUR by 15.11.2026.", []))

    def test_page_section_sign_or_document_name_counts_as_citation(self) -> None:
        self.assertFalse(lacks_citation("Pay 768,00 EUR (Page 1).", []))
        self.assertFalse(lacks_citation("Within one month (§ 40 VVG), by 20.11.2026.", []))
        self.assertFalse(
            lacks_citation(
                "kfz.pdf asks for 768,00 EUR.", ["Document: kfz.pdf (category x)"]
            )
        )

    def test_answers_without_dates_or_amounts_need_no_citation(self) -> None:
        self.assertFalse(lacks_citation("I could not find this letter.", []))


class CiteSourcesTests(unittest.TestCase):
    LIBRARY = (
        (
            "Document: SYNTHETISCH_10-stromabrechnung.pdf (category Stromabrechnung, saved 2026-10-29)\n"
            "[Page 1]\nNachzahlung 184,60 EUR. Bitte überweisen Sie bis zum 15.11.2026."
        ),
    )
    UPLOAD = ("[Page 1]\nNachzahlung 184,60 EUR.\n[Page 2]\nBitte überweisen bis 15.11.2026.",)

    def test_a_figure_from_a_saved_letter_gets_its_document_and_page(self) -> None:
        from document_assistant.answer_checks import cite_sources

        text, missing = cite_sources("You have to pay 184.60 EUR by 15.11.2026.", self.LIBRARY, [])

        self.assertEqual(
            text, "You have to pay 184.60 EUR by 15.11.2026.\n\n[SYNTHETISCH_10-stromabrechnung.pdf, Page 1]"
        )
        self.assertFalse(missing)

    def test_a_figure_from_an_uploaded_letter_gets_the_page_it_is_on(self) -> None:
        from document_assistant.answer_checks import cite_sources

        text, missing = cite_sources("You have to pay 184,60 EUR by 15.11.2026.", self.UPLOAD, [])

        # In the order of the answer: the amount is on page 1, the date on page 2.
        self.assertTrue(text.endswith("\n\n[Page 1] [Page 2]"))
        self.assertFalse(missing)

    def test_a_figure_from_a_tool_needs_no_page(self) -> None:
        from document_assistant.answer_checks import cite_sources

        result = '{"expression": "(92-82)*12", "result": 120, "rounded_to_cents": 120}'

        self.assertEqual(
            cite_sources("That is 120 EUR more per year.", [], [result]),
            ("That is 120 EUR more per year.", False),
        )

    def test_an_amount_from_nowhere_keeps_the_warning(self) -> None:
        from document_assistant.answer_checks import cite_sources

        self.assertEqual(
            cite_sources("You have to pay 999 EUR.", self.LIBRARY, []),
            ("You have to pay 999 EUR.", True),
        )

    def test_the_date_a_letter_was_saved_is_not_a_date_in_the_letter(self) -> None:
        from document_assistant.answer_checks import cite_sources

        # 29.10.2026 is only in the header the app writes, not in the letter.
        text, _ = cite_sources("If it arrived on 29.10.2026, cancel by 29.11.2026.", self.LIBRARY, [])

        self.assertNotIn("SYNTHETISCH_10-stromabrechnung.pdf", text)

    def test_an_answer_that_cites_is_left_as_it_is(self) -> None:
        from document_assistant.answer_checks import cite_sources

        for answer in ("Pay 184,60 EUR [Page 1].", "Within one month (§ 355 AO).", "Hello."):
            with self.subTest(answer):
                self.assertEqual(cite_sources(answer, self.LIBRARY, []), (answer, False))


if __name__ == "__main__":
    unittest.main()
