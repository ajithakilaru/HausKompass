"""The form assistant names a form's fields and fills them in locally."""

import unittest
from datetime import date

import database_key  # noqa: F401  (a key for the temporary test databases)
import pymupdf
from streamlit.testing.v1 import AppTest

from document_assistant.form_filling import (
    FormField,
    FormFields,
    KnownValue,
    PdfField,
    fill_in_sheet,
    fill_pdf_form,
    known_values,
    pdf_form_fields,
    read_form_fields,
    split_address,
    split_name,
)

TODAY = date(2026, 11, 20)


def _form_pdf() -> bytes:
    """A one-page PDF with two fillable text fields."""
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 60), "Antrag\nName:\nSteuernummer:")
    for number, name in enumerate(["name", "steuernummer"]):
        widget = pymupdf.Widget()
        widget.field_name = name
        widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        widget.rect = pymupdf.Rect(150, 70 + 30 * number, 400, 90 + 30 * number)
        page.add_widget(widget)
    return document.tobytes()


def _official_form_pdf() -> bytes:
    """A form with a number split over two boxes, a checkbox, and a button."""
    document = pymupdf.open()
    page = document.new_page()
    widgets = [
        ("id.part1", pymupdf.PDF_WIDGET_TYPE_TEXT, "Tax number 1", 2),
        ("id.part2", pymupdf.PDF_WIDGET_TYPE_TEXT, "Tax number 2", 3),
        ("surname", pymupdf.PDF_WIDGET_TYPE_TEXT, "Surname", 0),
        ("married", pymupdf.PDF_WIDGET_TYPE_CHECKBOX, "married", 0),
        ("print", pymupdf.PDF_WIDGET_TYPE_BUTTON, "Print", 0),
    ]
    for number, (name, kind, label, length) in enumerate(widgets):
        widget = pymupdf.Widget()
        widget.field_name = name
        widget.field_label = label
        widget.field_type = kind
        widget.text_maxlen = length
        widget.rect = pymupdf.Rect(150, 70 + 30 * number, 300, 90 + 30 * number)
        page.add_widget(widget)
    return document.tobytes()


def _field(field_id, label, category, about="applicant") -> FormField:
    return FormField(
        field_id=field_id,
        label=label,
        translation=label,
        explanation="",
        about=about,
        category=category,
    )


def _pdf_field(field_id, name, label="", kind="text", page=1) -> PdfField:
    return PdfField(field_id, kind, page, label, ((name, 0),))


class _FakeModel:
    """Returns a prepared list of fields and records what it was sent."""

    def __init__(self, form: FormFields) -> None:
        self.form = form
        self.messages = None
        self.requests = 0

    def with_structured_output(self, schema, **_):
        return self

    def invoke(self, messages):
        self.messages = messages
        self.requests += 1
        return self.form


class SplitTests(unittest.TestCase):
    def test_names_are_split_into_first_and_last_name(self) -> None:
        self.assertEqual(split_name("Laura Beispiel"), ("Laura", "Beispiel"))
        self.assertEqual(split_name("Beispiel, Laura Marie"), ("Laura Marie", "Beispiel"))
        self.assertEqual(split_name("Berger"), ("", "Berger"))

    def test_german_addresses_are_split_into_their_parts(self) -> None:
        self.assertEqual(
            split_address("Blumenweg 17, 74072 Heilbronn"),
            ("Blumenweg 17", "74072", "Heilbronn"),
        )
        self.assertEqual(
            split_address("Lindenstraße 18 74235 Erlenbach am Main"),
            ("Lindenstraße 18", "74235", "Erlenbach am Main"),
        )
        self.assertIsNone(split_address("Postfach 12"))


class KnownValuesTests(unittest.TestCase):
    def test_values_are_offered_by_field_category(self) -> None:
        values = known_values(
            "Laura Beispiel",
            ["Blumenweg 17, 74072 Heilbronn"],
            ["12 345 678 901"],
            [],
            [("LW-481902", "strom.pdf"), ("H-1", "hausrat.pdf")],
            TODAY,
        )

        self.assertEqual(values["first_name"], [KnownValue("Laura")])
        self.assertEqual(values["last_name"], [KnownValue("Beispiel")])
        self.assertEqual(values["postal_code"], [KnownValue("74072")])
        self.assertEqual(values["city"], [KnownValue("Heilbronn")])
        self.assertEqual(values["tax_id"], [KnownValue("12 345 678 901")])
        self.assertEqual(values["todays_date"], [KnownValue("20.11.2026")])
        # Contract numbers say which saved document they come from.
        self.assertEqual(
            values["insurance_or_contract_number"],
            [KnownValue("LW-481902", "strom.pdf"), KnownValue("H-1", "hausrat.pdf")],
        )
        # Nothing is offered for what the saved documents do not state.
        self.assertNotIn("personal_id_number", values)
        self.assertNotIn("other", values)

    def test_without_a_person_only_the_date_is_known(self) -> None:
        self.assertEqual(list(known_values(None, [], [], [], [], TODAY)), ["todays_date"])


class PdfFormTests(unittest.TestCase):
    def test_text_fields_are_found_and_filled_in(self) -> None:
        pdf = _form_pdf()
        fields = pdf_form_fields(pdf)
        self.assertEqual(
            [(field.field_id, field.kind, field.page, field.name) for field in fields],
            [("f1", "text", 1, "name"), ("f2", "text", 1, "steuernummer")],
        )

        filled = fill_pdf_form(pdf, fields, {"f1": "Laura Beispiel", "f2": ""})

        with pymupdf.open(stream=filled, filetype="pdf") as document:
            values = {
                widget.field_name: widget.field_value
                for widget in document[0].widgets()
            }
        self.assertEqual(values, {"name": "Laura Beispiel", "steuernummer": ""})

    def test_split_boxes_are_one_field_and_checkboxes_can_be_ticked(self) -> None:
        pdf = _official_form_pdf()
        fields = pdf_form_fields(pdf)

        # The two boxes of the tax number are one field; the button is left out.
        self.assertEqual(
            [(field.kind, field.label, field.parts) for field in fields],
            [
                ("text", "Tax number", (("id.part1", 2), ("id.part2", 3))),
                ("text", "Surname", (("surname", 0),)),
                ("checkbox", "married", (("married", 0),)),
            ],
        )

        filled = fill_pdf_form(
            pdf, fields, {"f1": "12 345", "f2": "Beispiel", "f3": True}
        )

        with pymupdf.open(stream=filled, filetype="pdf") as document:
            values = {
                widget.field_name: widget.field_value
                for widget in document[0].widgets()
            }
        self.assertEqual(values["id.part1"], "12")
        self.assertEqual(values["id.part2"], "345")
        self.assertEqual(values["surname"], "Beispiel")
        self.assertNotIn(values["married"], ("", "Off", False))

    def test_a_pdf_without_fields_or_a_broken_file_has_no_fields(self) -> None:
        document = pymupdf.open()
        document.new_page()
        self.assertEqual(pdf_form_fields(document.tobytes()), [])
        self.assertEqual(pdf_form_fields(b"not a pdf"), [])


class ReadFormFieldsTests(unittest.TestCase):
    def test_every_pdf_field_is_listed_and_invented_ones_are_dropped(self) -> None:
        model = _FakeModel(
            FormFields(
                form_title="Application",
                fields=[
                    _field("f1", "Name", "full_name"),
                    _field("invented", "Hobby", "other"),
                ],
            )
        )

        form = read_form_fields(
            model,
            "[Page 1]\nAntrag",
            [_pdf_field("f1", "name"), _pdf_field("f2", "steuernummer")],
            "en",
        )

        # The field the model left out is still listed, under its PDF name.
        self.assertEqual(
            [(field.field_id, field.label, field.category) for field in form.fields],
            [("f1", "Name", "full_name"), ("f2", "steuernummer", "other")],
        )
        # The model is told about the fields and never a value.
        self.assertIn(
            "PDF fields:\nf1 | 1 | text | name | \nf2 | 1 | text | steuernummer | ",
            model.messages[1].content,
        )
        self.assertIn("never propose values", model.messages[0].content)

    def test_the_rows_of_a_table_are_named_once(self) -> None:
        model = _FakeModel(
            FormFields(form_title="Application", fields=[_field("f1", "Child", "other")])
        )
        rows = [
            _pdf_field(f"f{row}", f"table.row{row}.cell1", "Name of the child")
            for row in range(1, 41)
        ]

        form = read_form_fields(model, "[Page 1] Antrag", rows, "en")

        self.assertEqual(model.requests, 1)
        self.assertEqual(model.messages[1].content.count("Name of the child"), 1)
        self.assertEqual([field.field_id for field in form.fields][-1], "f40")
        self.assertEqual({field.label for field in form.fields}, {"Child"})

    def test_surname_and_first_name_fields_get_their_part_of_the_name(self) -> None:
        # The model called both fields a full name.
        model = _FakeModel(
            FormFields(
                form_title="Application",
                fields=[
                    _field(None, "Surname", "full_name"),
                    _field(None, "Vorname", "full_name"),
                    _field(None, "Surname, first name", "last_name"),
                    _field(None, "Name", "full_name"),
                ],
            )
        )

        form = read_form_fields(model, "[Page 1] Antrag", [], "en")

        self.assertEqual(
            [field.category for field in form.fields],
            ["last_name", "first_name", "full_name", "full_name"],
        )

    def test_fields_about_another_person_are_never_prefilled(self) -> None:
        model = _FakeModel(
            FormFields(
                form_title="Application",
                fields=[
                    # The model says whom the field is about ...
                    _field("f1", "Surname", "last_name", about="someone_else"),
                    # ... and if it does not, the label or the PDF name does.
                    _field("f2", "First name of the child", "first_name"),
                    _field("f3", "Tax ID", "tax_id"),
                    _field("f4", "Tax ID", "tax_id"),
                    _field("f5", "married", "full_name"),
                ],
            )
        )

        form = read_form_fields(
            model,
            "[Page 1] Antrag",
            [
                _pdf_field("f1", "q2.surname", "Surname"),
                _pdf_field("f2", "table.cell", "First name of the child"),
                _pdf_field("f3", "form.Steuer-ID-Partner", "Tax ID"),
                _pdf_field("f4", "form.Steuer-ID-Antragsteller", "Tax ID"),
                _pdf_field("f5", "form.verheiratet", "married", kind="checkbox"),
            ],
            "en",
        )

        self.assertEqual(
            [field.category for field in form.fields],
            ["other", "other", "other", "tax_id", "other"],
        )

    def test_a_form_without_pdf_fields_gets_no_field_ids(self) -> None:
        model = _FakeModel(
            FormFields(
                form_title="Application",
                fields=[_field("guessed", "Name", "full_name")],
            )
        )

        form = read_form_fields(model, "[Page 1]\nAntrag", [], "en")

        self.assertEqual([field.field_id for field in form.fields], [None])

    def test_bank_and_birth_fields_are_never_prefilled(self) -> None:
        # The model filed an IBAN under contract numbers; the app corrects it.
        model = _FakeModel(
            FormFields(
                form_title="Application",
                fields=[
                    _field(None, "IBAN für die Erstattung", "insurance_or_contract_number"),
                    _field(None, "Geburtsdatum", "todays_date"),
                    _field(None, "Kundennummer", "insurance_or_contract_number"),
                ],
            )
        )

        form = read_form_fields(model, "[Page 1] Antrag", [], "en")

        self.assertEqual(
            [field.category for field in form.fields],
            ["other", "other", "insurance_or_contract_number"],
        )

    def test_the_schema_is_strict_compatible(self) -> None:
        for schema in (FormFields.model_json_schema()["$defs"]["FormField"], FormFields.model_json_schema()):
            self.assertEqual(sorted(schema["required"]), sorted(schema["properties"]))


class FillInSheetTests(unittest.TestCase):
    def test_empty_fields_get_a_line_to_write_on(self) -> None:
        sheet = fill_in_sheet("Antrag", [("Name", "Laura Beispiel"), ("IBAN", "")])

        self.assertIn("Name: Laura Beispiel", sheet)
        self.assertIn("IBAN: ______________", sheet)


def _form_section(directory: str) -> None:
    """Render the fields of a form for an account with one saved document."""
    from pathlib import Path
    from unittest import mock

    import streamlit as st
    from test_form_filling import _form_pdf

    from document_assistant import document_store
    from document_assistant.document_extraction import build_extraction_model
    from document_assistant.document_store import save_document, set_user_id_provider
    from document_assistant.form_filling import (
        FormField,
        FormFields,
        pdf_form_fields,
    )
    from document_assistant.form_ui import _render_form

    def field(field_id, label, category):
        return FormField(
            field_id=field_id, label=label, translation="Translated " + label,
            explanation="Help", about="applicant", category=category,
        )

    with mock.patch.object(document_store, "USERS_DIRECTORY", Path(directory) / "users"):
        set_user_id_provider(lambda: "issuer|test")
        try:
            if not st.session_state.get("seeded"):
                st.session_state.seeded = True
                extraction = build_extraction_model("other")(
                    document_type="other",
                    reference_number="LW-481902",
                    recipient_name="Frau Laura Beispiel",
                    recipient_address="Blumenweg 17, 74072 Heilbronn",
                    tax_id="12 345 678 901",
                    personal_id_number=None,
                    amount_to_pay=None,
                    due_dates=[],
                    summary="",
                    required_action="No action required",
                    source_evidence=[],
                )
                save_document(
                    "doc", "strom.pdf", "Energy", "Summary", b"%PDF-1",
                    extraction_json=extraction.model_dump_json(),
                )
            _render_form(
                FormFields(
                    form_title="Antrag",
                    fields=[
                        field("f1", "Name", "full_name"),
                        field("f2", "Steuernummer", "tax_id"),
                        field(None, "IBAN", "other"),
                        field(None, "Kundennummer", "insurance_or_contract_number"),
                    ],
                ),
                _form_pdf(),
                "antrag.pdf",
                "f" * 64,
                pdf_form_fields(_form_pdf()),
            )
        finally:
            set_user_id_provider(None)


def _empty_form_page() -> None:
    from document_assistant.form_ui import render_form_page

    render_form_page(None, None, "test-model")


class FormPageTests(unittest.TestCase):
    def test_fields_are_prefilled_from_the_saved_documents(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            app = AppTest.from_function(
                _form_section, args=(directory,), default_timeout=30
            ).run()

            self.assertEqual(len(app.exception), 0, app.exception)
            self.assertEqual(app.selectbox[0].value.name, "Laura Beispiel")
            self.assertEqual(
                [(field.label, field.value) for field in app.text_input],
                [
                    ("Name · Translated Name", "Laura Beispiel"),
                    ("Steuernummer · Translated Steuernummer", "12 345 678 901"),
                    ("IBAN · Translated IBAN", ""),
                    ("Kundennummer · Translated Kundennummer", "LW-481902"),
                ],
            )
            captions = [caption.value for caption in app.caption]
            self.assertIn("From your saved document strom.pdf", captions)
            self.assertTrue(any(c.startswith("3 of 4 fields") for c in captions))
            # The values as text, and the filled-in PDF.
            self.assertEqual(len(app.get("download_button")), 2)

    def test_the_page_needs_an_api_key(self) -> None:
        app = AppTest.from_function(_empty_form_page, default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertIn("OpenRouter API key", app.info[0].value)


if __name__ == "__main__":
    unittest.main()
