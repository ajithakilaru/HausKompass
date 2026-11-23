import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
from pydantic import ValidationError

from document_assistant.document_extraction import (
    CALCULATED_DATE_NOTE,
    DOCUMENT_TYPES,
    PERSON_FIELDS,
    Amount,
    DocumentExtraction,
    DueDate,
    build_extraction_model,
    load_extraction,
    saved_before_key_data,
    unmask_extraction,
    verify_extraction,
)
from document_assistant.document_store import (
    get_document,
    save_document,
    update_document_extraction,
)
from document_assistant.pii_masking import PiiMasker

LETTER = (
    "[Page 1]\nAn: Familie Berger\nVersicherungsnummer: MS-HR-2026-1042\n"
    "Der neue Jahresbeitrag von 124,80 EUR wird am\n05.01.2027 per "
    "SEPA-Lastschrift eingezogen."
)


def _extraction(*quotes: str) -> DocumentExtraction:
    schema = build_extraction_model("insurance")
    evidence_model = schema.model_fields["source_evidence"].annotation.__args__[0]
    return schema(
        document_type="insurance",
        reference_number="MS-HR-2026-1042",
        recipient_name="Familie [NAME_1]",
        recipient_address=None,
        tax_id=None,
        personal_id_number=None,
        insurance_type="Household contents insurance (Hausratversicherung)",
        premium=Amount(amount="124,80 EUR", billing_period="yearly", page=1),
        coverage_amount="75.000,00 EUR",
        deductible=None,
        requested_documents=[],
        due_dates=[
            DueDate(date="2027-01-05", description="Premium collected", page=1)
        ],
        summary="Premium increase for Familie [NAME_1].",
        required_action="No action required",
        source_evidence=[
            evidence_model(supports="premium", quote=quote, page=1) for quote in quotes
        ],
    )


class DynamicSchemaTests(unittest.TestCase):
    def test_each_document_type_gets_its_own_fields(self) -> None:
        insurance = build_extraction_model("insurance").model_fields
        utility = build_extraction_model("utility").model_fields

        self.assertIn("premium", insurance)
        self.assertNotIn("premium", utility)
        self.assertIn("balance", utility)
        for fields in (insurance, utility):
            self.assertIn("reference_number", fields)
            self.assertIn("source_evidence", fields)

    def test_schema_is_built_once_per_document_type(self) -> None:
        self.assertIs(build_extraction_model("tax"), build_extraction_model("tax"))

    def test_every_schema_is_strict_compatible(self) -> None:
        # Strict structured output needs every property to be required.
        for document_type in DOCUMENT_TYPES:
            schema = build_extraction_model(document_type).model_json_schema()
            self.assertEqual(
                sorted(schema["required"]), sorted(schema["properties"]), document_type
            )

    def test_evidence_only_accepts_fields_of_the_schema(self) -> None:
        extraction = _extraction("Versicherungsnummer: MS-HR-2026-1042")
        data = extraction.model_dump() | {"document_type": "utility"}
        data["source_evidence"][0]["supports"] = "premium"
        with self.assertRaises(ValidationError):
            build_extraction_model("utility").model_validate(data)


class KeyDataTests(unittest.TestCase):
    def test_every_document_type_has_the_person_fields(self) -> None:
        for document_type in DOCUMENT_TYPES:
            fields = build_extraction_model(document_type).model_fields
            for name in PERSON_FIELDS:
                self.assertIn(name, fields, document_type)

    def test_documents_saved_before_the_key_data_still_load(self) -> None:
        saved = _extraction().model_dump()
        for name in PERSON_FIELDS:
            del saved[name]

        extraction = load_extraction(json.dumps(saved))

        self.assertIsNone(extraction.recipient_name)
        self.assertEqual(extraction.reference_number, "MS-HR-2026-1042")

    def test_older_saved_details_are_recognized_and_can_be_replaced(self) -> None:
        saved = _extraction().model_dump()
        for name in PERSON_FIELDS:
            del saved[name]
        self.assertTrue(saved_before_key_data(json.dumps(saved)))
        self.assertFalse(saved_before_key_data(_extraction().model_dump_json()))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "documents.db"
            save_document(
                "doc", "brief.pdf", "Insurance", "Summary", b"%PDF-1", path,
                extraction_json=json.dumps(saved),
            )
            self.assertTrue(
                update_document_extraction("doc", _extraction().model_dump_json(), path)
            )
            self.assertFalse(update_document_extraction("missing", "{}", path))
            stored = load_extraction(get_document("doc", path).extraction_json)
        self.assertEqual(stored.recipient_name, "Familie [NAME_1]")

    def test_the_name_is_restored_on_this_device_only(self) -> None:
        masker = PiiMasker()
        masker.mask(LETTER)

        extraction = unmask_extraction(_extraction(), masker)

        self.assertEqual(_extraction().recipient_name, "Familie [NAME_1]")
        self.assertEqual(extraction.recipient_name, "Familie Berger")


class VerifyExtractionTests(unittest.TestCase):
    def test_written_due_date_is_left_unchanged(self) -> None:
        extraction, _ = verify_extraction(_extraction(), LETTER)
        self.assertEqual(extraction.due_dates[0].description, "Premium collected")

    def test_calculated_due_date_is_marked(self) -> None:
        extraction = _extraction().model_copy(
            update={
                "due_dates": [
                    DueDate(date="2026-11-29", description="Last day to cancel", page=1)
                ]
            }
        )
        checked, _ = verify_extraction(extraction, LETTER)
        self.assertEqual(
            checked.due_dates[0].description, "Last day to cancel" + CALCULATED_DATE_NOTE
        )


    def test_quotes_found_in_the_document_are_kept(self) -> None:
        # Line breaks and spacing in the document differ from the quote.
        quote = "Jahresbeitrag von 124,80 EUR wird am 05.01.2027"
        extraction, removed = verify_extraction(_extraction(quote), LETTER)

        self.assertEqual(removed, 0)
        self.assertEqual(extraction.source_evidence[0].quote, quote)

    def test_invented_quotes_are_removed(self) -> None:
        extraction, removed = verify_extraction(
            _extraction("Versicherungsnummer: MS-HR-2026-1042", "Beitrag: 99 EUR", " "),
            LETTER,
        )

        self.assertEqual(removed, 2)
        self.assertEqual(
            [evidence.quote for evidence in extraction.source_evidence],
            ["Versicherungsnummer: MS-HR-2026-1042"],
        )


class UnmaskExtractionTests(unittest.TestCase):
    def test_placeholders_are_restored(self) -> None:
        masker = PiiMasker()
        masked_letter = masker.mask(LETTER)
        extraction = unmask_extraction(
            _extraction("An: Familie [NAME_1]"), masker
        )

        self.assertIn("Familie [NAME_1]", masked_letter)
        self.assertEqual(extraction.summary, "Premium increase for Familie Berger.")
        self.assertEqual(extraction.source_evidence[0].quote, "An: Familie Berger")


class ExtractionStorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "documents.db"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_extraction_is_saved_with_the_document(self) -> None:
        extraction = _extraction("Versicherungsnummer: MS-HR-2026-1042")
        save_document(
            document_id="doc",
            filename="doc.pdf",
            category="Insurance",
            summary="",
            pdf_bytes=b"%PDF",
            extraction_json=extraction.model_dump_json(),
            database_path=self.database_path,
        )

        stored = get_document("doc", self.database_path)
        self.assertEqual(load_extraction(stored.extraction_json), extraction)

    def test_extraction_saved_with_the_static_schema_still_loads(self) -> None:
        static_json = json.dumps(
            {
                "insurance_type": None,
                "contract_number": "ST-206-1188",
                "premium": {"amount": "184,60 EUR", "billing_period": None, "page": 1},
                "due_dates": [],
                "summary": "Electricity bill.",
                "required_action": "No action required",
                "source_evidence": [
                    {"supports": "contract_number", "quote": "ST-206-1188", "page": 1},
                    {"supports": "premium", "quote": "184,60 EUR", "page": 1},
                ],
            }
        )

        extraction = load_extraction(static_json)

        self.assertEqual(extraction.document_type, "other")
        self.assertEqual(extraction.reference_number, "ST-206-1188")
        self.assertEqual(
            [evidence.supports for evidence in extraction.source_evidence],
            ["reference_number"],
        )

    def test_database_without_extraction_column_is_upgraded(self) -> None:
        with sqlite3.connect(self.database_path) as connection:
            connection.execute(
                "CREATE TABLE documents (document_id TEXT PRIMARY KEY, "
                "filename TEXT NOT NULL, category TEXT NOT NULL, summary TEXT "
                "NOT NULL, saved_at TEXT NOT NULL, pdf_bytes BLOB NOT NULL)"
            )
            connection.execute(
                "INSERT INTO documents VALUES ('old', 'old.pdf', 'Tax', '', "
                "'2026-01-01', x'00')"
            )
        connection.close()

        stored = get_document("old", self.database_path)
        self.assertIsNone(stored.extraction_json)


if __name__ == "__main__":
    unittest.main()
