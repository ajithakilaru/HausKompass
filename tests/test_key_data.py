"""The Key data page groups the saved documents by the person they are about."""

import tempfile
import unittest

import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest

from document_assistant.document_extraction import Amount, build_extraction_model
from document_assistant.key_data_ui import document_row, group_by_person, person_key


def _insurance(name, address=None, number=None, personal_id=None, tax_id=None):
    return build_extraction_model("insurance")(
        document_type="insurance",
        reference_number=number,
        recipient_name=name,
        recipient_address=address,
        tax_id=tax_id,
        personal_id_number=personal_id,
        insurance_type="Liability insurance (Haftpflichtversicherung)",
        premium=Amount(amount="86,40 EUR", billing_period="yearly", page=1),
        coverage_amount=None,
        deductible=None,
        requested_documents=[],
        due_dates=[],
        summary="",
        required_action="No action required",
        source_evidence=[],
    )


class GroupByPersonTests(unittest.TestCase):
    def test_titles_and_word_order_do_not_make_a_different_person(self) -> None:
        self.assertEqual(person_key("Frau Laura Beispiel"), person_key("Beispiel, Laura"))
        self.assertEqual(person_key("Herrn Dr. Max Muster"), person_key("max  muster"))
        self.assertNotEqual(person_key("Laura Beispiel"), person_key("Max Beispiel"))

    def test_documents_are_grouped_by_person_and_sorted_by_name(self) -> None:
        people = group_by_person(
            [
                ("kfz.pdf", _insurance("Herr Max Muster", "Weg 1, 10115 Berlin", "K-1")),
                (
                    "haftpflicht.pdf",
                    _insurance(
                        "Frau Laura Beispiel",
                        "Blumenweg 17, 74072 Heilbronn",
                        "H-1",
                        personal_id="12 345678 B 901",
                    ),
                ),
                (
                    "hausrat.pdf",
                    _insurance(
                        "Beispiel, Laura",
                        "Blumenweg 17,  74072 heilbronn",
                        "H-2",
                        tax_id="12 345 678 901",
                    ),
                ),
                ("unbekannt.pdf", _insurance(None)),
            ]
        )

        self.assertEqual([person.name for person in people], ["Laura Beispiel", "Max Muster", None])
        laura = people[0]
        self.assertEqual(
            [filename for filename, _ in laura.documents],
            ["haftpflicht.pdf", "hausrat.pdf"],
        )
        # The same address written twice is listed once.
        self.assertEqual(laura.addresses, ["Blumenweg 17, 74072 Heilbronn"])
        self.assertEqual(laura.tax_ids, ["12 345 678 901"])
        self.assertEqual(laura.personal_id_numbers, ["12 345678 B 901"])

    def test_a_row_shows_what_the_document_is_its_number_and_amounts(self) -> None:
        row = document_row("kfz.pdf", _insurance("Max Muster", number="K-1"))

        self.assertEqual(
            row,
            {
                "Document": "kfz.pdf",
                "Document type": "Insurance",
                "Details": "Liability insurance (Haftpflichtversicherung)",
                "Insurance or reference number": "K-1",
                "Amounts": "Premium: 86,40 EUR (yearly) · page 1",
            },
        )


def _key_data_page(directory: str, with_documents: bool) -> None:
    import json
    from pathlib import Path
    from unittest import mock

    import streamlit as st
    from test_key_data import _insurance

    from document_assistant import document_store
    from document_assistant.document_store import save_document, set_user_id_provider
    from document_assistant.key_data_ui import render_key_data_page

    with mock.patch.object(document_store, "USERS_DIRECTORY", Path(directory) / "users"):
        set_user_id_provider(lambda: "issuer|test")
        try:
            if with_documents and not st.session_state.get("seeded"):
                st.session_state.seeded = True
                documents = {
                    "laura.pdf": _insurance(
                        "Frau Laura Beispiel",
                        "Blumenweg 17, 74072 Heilbronn",
                        "H-1",
                        personal_id="12 345678 B 901",
                    ),
                    "max.pdf": _insurance("Herr Max Muster", None, "K-1"),
                }
                for filename, extraction in documents.items():
                    save_document(
                        filename,
                        filename,
                        "Insurance",
                        "Summary",
                        b"%PDF-1",
                        extraction_json=extraction.model_dump_json(),
                    )
                # Saved by an earlier version, without the person fields.
                older = _insurance(None, None, "ALT-1").model_dump()
                for name in ("recipient_name", "recipient_address", "tax_id", "personal_id_number"):
                    del older[name]
                save_document(
                    "alt.pdf",
                    "alt.pdf",
                    "Insurance",
                    "Summary",
                    b"%PDF-1",
                    extraction_json=json.dumps(older),
                )
            render_key_data_page(None)
        finally:
            set_user_id_provider(None)


@slow
class KeyDataPageTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def _page(self, with_documents: bool) -> AppTest:
        app = AppTest.from_function(_key_data_page, args=(self.directory, with_documents), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_an_empty_library_says_where_key_data_comes_from(self) -> None:
        app = self._page(False)

        self.assertIn("No saved documents yet", app.info[0].value)
        self.assertEqual(len(app.dataframe), 0)

    def test_each_person_gets_a_table_of_their_documents(self) -> None:
        app = self._page(True)

        self.assertEqual(
            [header.value for header in app.subheader],
            ["Laura Beispiel", "Max Muster", "Name not stated"],
        )
        tables = [table.value for table in app.dataframe]
        self.assertEqual(
            [list(table["Document"]) for table in tables],
            [["laura.pdf"], ["max.pdf"], ["alt.pdf"]],
        )
        self.assertEqual(list(tables[0]["Insurance or reference number"]), ["H-1"])
        values = [element.value for element in app.markdown]
        self.assertIn("**Blumenweg 17, 74072 Heilbronn**", values)
        self.assertIn("**12 345678 B 901**", values)
        # The older document is counted; without an API key it cannot be read again.
        self.assertIn("1 saved document(s) were saved before", app.info[0].value)
        self.assertEqual(len(app.button), 0)


if __name__ == "__main__":
    unittest.main()
