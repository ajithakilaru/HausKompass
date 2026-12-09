"""A business form as a filled-in PDF: a flat blank form with lines to write on, a fillable one, or the app's own."""

import unittest

import pymupdf

from document_assistant.business_form_pdf import (
    FILLABLE,
    FLAT,
    fields_found,
    fill_blank_form,
    form_blanks,
    form_pdf,
    place_values,
    template_kind,
)
from document_assistant.business_form_specs import CLAIM, GEWA2, SUPPLIER, FormSpec
from document_assistant.business_forms import PREFILLED, FieldState, FormNotReady

LINE = "_" * 31
# A customer's form, as such forms are printed: a label, and a line after it.
SUPPLIER_FORM = [
    ("Stammdatenblatt für neue Lieferanten", ""),
    ("Firmenname:", LINE),
    ("Inhaber/in:", LINE),
    ("Straße und Hausnummer (Betrieb):", LINE),
    ("PLZ und Ort:", LINE),
    ("Telefon / E-Mail:", LINE),
    ("Steuernummer:", LINE),
    ("Kreditinstitut:", LINE),
    ("Kontoinhaber/in:", LINE),
    ("IBAN:", LINE),
    ("Ort, Datum:", LINE),
    ("Unterschrift:", LINE),
]
VALUES = {
    "legal_name": "Anna Weber",
    "trading_name": "Muster Kreativstudio",
    "legal_form": "Einzelunternehmen",
    "street": "Gartenstraße 23",
    "postal_code": "00761",
    "city": "Musterbach",
    "tax_number": "12/345/67890",
    "iban": "DE89 3704 0044 0532 0130 00",
    "account_holder": "Anna Weber",
    "email": "anna@kreativstudio.example",
    "phone": "030 1234567",
    "signed_on": "07.12.2026",
    "policy_number": "BHV-2024-7781",
    "policyholder": "Muster Kreativstudio",
}


def _flat_form(rows: list[tuple[str, str]]) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    for number, (label, line) in enumerate(rows):
        page.insert_text((70, 100 + 15 * number), label, fontsize=10)
        if line:
            page.insert_text((264, 100 + 15 * number), line, fontsize=10)
    return document.tobytes()


def _states(form: FormSpec) -> list[FieldState]:
    return [FieldState(spec, PREFILLED, VALUES.get(spec.key, "")) for spec in form.fields if not spec.shown_if]


def _text(pdf_bytes: bytes) -> str:
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        return " ".join(" ".join(page.get_text().split()) for page in document)


class FlatFormTests(unittest.TestCase):
    def test_each_line_is_found_with_the_label_printed_before_it(self) -> None:
        blanks = form_blanks(_flat_form(SUPPLIER_FORM))

        self.assertEqual(
            [blank.label for blank in blanks],
            [label.lower().rstrip(":") for label, line in SUPPLIER_FORM if line],
        )
        # Written from the start of the line, within the page.
        self.assertTrue(all(260 < blank.rect[0] < blank.rect[2] < 595 for blank in blanks))

    def test_a_label_printed_on_two_lines_is_read_whole_and_its_number_left_out(self) -> None:
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((70, 100), "13 Zahl der Beschäftigten (Vollzeit /", fontsize=10)
        page.insert_text((264, 100), LINE, fontsize=10)
        page.insert_text((70, 111.5), "Teilzeit):", fontsize=10)

        blanks = form_blanks(document.tobytes())

        self.assertEqual([blank.label for blank in blanks], ["zahl der beschäftigten (vollzeit / teilzeit)"])

    def test_a_line_whose_label_names_several_fields_gets_all_their_values(self) -> None:
        states = _states(SUPPLIER)

        placed = {
            blank.label: [state.spec.key for state in here]
            for blank, here in place_values(states, form_blanks(_flat_form(SUPPLIER_FORM)))
        }

        self.assertEqual(placed["plz und ort"], ["postal_code", "city"])
        self.assertEqual(placed["telefon / e-mail"], ["email", "phone"])
        # The town went on the first line that asks for it; the date of signing goes with "Ort, Datum".
        self.assertEqual(placed["ort, datum"], ["signed_on"])
        self.assertNotIn("kreditinstitut", placed)
        self.assertNotIn("unterschrift", placed)

    def test_the_values_are_written_in_a_copy_and_the_uploaded_form_stays_as_it_was(self) -> None:
        template = _flat_form(SUPPLIER_FORM)
        before = bytes(template)

        filled = fill_blank_form(template, SUPPLIER, _states(SUPPLIER), reviewed=True)

        self.assertEqual(template, before)
        text = _text(filled.pdf_bytes)
        for value in (
            "Muster Kreativstudio",
            "Gartenstraße 23",
            "00761 Musterbach",
            "anna@kreativstudio.example / 030 1234567",
            "DE89 3704 0044 0532 0130 00",
            "07.12.2026",
        ):
            self.assertIn(value, text)
        self.assertNotIn("Muster Kreativstudio", _text(template))
        # The legal form has no line in this form: it is named, so it is not lost.
        self.assertEqual(filled.not_found, ["Legal form"])
        self.assertEqual(template_kind(template), FLAT)

    def test_an_address_asked_for_as_a_whole_gets_street_postal_code_and_town(self) -> None:
        template = _flat_form([("Versicherungsnummer:", LINE), ("Name / Firma:", LINE), ("Anschrift (Betrieb):", LINE)])

        filled = fill_blank_form(template, CLAIM, _states(CLAIM), reviewed=True)

        text = _text(filled.pdf_bytes)
        self.assertIn("BHV-2024-7781", text)
        self.assertIn("Gartenstraße 23, 00761 Musterbach", text)

    def test_a_pdf_with_no_place_for_any_value_is_told_apart(self) -> None:
        template = _flat_form([("Ein Brief ohne Felder", ""), ("Mit freundlichen Grüßen", "")])

        self.assertEqual(fields_found(template, SUPPLIER, _states(SUPPLIER)), 0)
        self.assertEqual(fields_found(_flat_form(SUPPLIER_FORM), SUPPLIER, _states(SUPPLIER)), 11)

    def test_nothing_is_filled_in_before_the_form_is_reviewed(self) -> None:
        with self.assertRaises(FormNotReady):
            fill_blank_form(_flat_form(SUPPLIER_FORM), SUPPLIER, _states(SUPPLIER), reviewed=False)
        with self.assertRaises(FormNotReady):
            form_pdf(SUPPLIER, _states(SUPPLIER), reviewed=False)


class FillableFormTests(unittest.TestCase):
    def test_a_pdf_with_fillable_fields_gets_the_values_in_its_fields(self) -> None:
        document = pymupdf.open()
        page = document.new_page()
        for number, label in enumerate(["4 Name", "5 Vornamen"]):
            widget = pymupdf.Widget()
            widget.field_name = f"f{number}"
            widget.field_label = label
            widget.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
            widget.rect = pymupdf.Rect(100, 100 + 30 * number, 300, 120 + 30 * number)
            page.add_widget(widget)
        template = document.tobytes()
        states = [
            FieldState(spec, PREFILLED, {"last_name": "Weber", "first_names": "Anna"}.get(spec.key, "x"))
            for spec in GEWA2.fields
            if spec.key in ("last_name", "first_names")
        ]

        filled = fill_blank_form(template, GEWA2, states, reviewed=True)

        self.assertEqual(template_kind(template), FILLABLE)
        self.assertEqual(fields_found(template, GEWA2, states), 2)
        with pymupdf.open(stream=filled.pdf_bytes, filetype="pdf") as copy:
            values = {widget.field_name: widget.field_value for widget in copy[0].widgets()}
        self.assertEqual(values, {"f0": "Weber", "f1": "Anna"})


class MadeByTheAppTests(unittest.TestCase):
    def test_the_app_makes_a_pdf_of_the_reviewed_form_with_its_values_and_their_sources(self) -> None:
        text = _text(form_pdf(SUPPLIER, _states(SUPPLIER), reviewed=True))

        self.assertIn("Supplier onboarding form", text)
        self.assertIn("Tax number (Steuernummer): 12/345/67890", text)
        self.assertIn("Von HausKompass vorbereitet, nicht übermittelt.", text)
        self.assertIn("Quellen / Sources", text)


if __name__ == "__main__":
    unittest.main()
