import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
from streamlit.testing.v1 import AppTest
from test_document_search import RecordingEmbeddings, _pdf

from document_assistant.chat_tools import CurrentDocument, build_chat_tools
from document_assistant.document_extraction import (
    Amount,
    DueDate,
    build_extraction_model,
)
from document_assistant.document_store import save_document
from document_assistant.insurance_review import (
    COMPARISON_PLATFORMS,
    cover_type_of,
    review_insurance,
)
from document_assistant.knowledge_base import load_knowledge_sections
from document_assistant.pii_masking import PiiMasker

TODAY = date(2026, 11, 12)


def _insurance(
    insurance_type: str,
    reference_number: str | None = None,
    *due_dates: DueDate,
    premium: str | None = "124,80 EUR",
):
    schema = build_extraction_model("insurance")
    return schema(
        document_type="insurance",
        reference_number=reference_number,
        recipient_name=None,
        recipient_address=None,
        tax_id=None,
        personal_id_number=None,
        insurance_type=insurance_type,
        premium=Amount(amount=premium, billing_period="yearly", page=1)
        if premium
        else None,
        coverage_amount="75.000,00 EUR",
        deductible=None,
        requested_documents=[],
        due_dates=list(due_dates),
        summary="",
        required_action="No action required",
        source_evidence=[],
    )


class CoverTypeTests(unittest.TestCase):
    def test_extracted_insurance_types_are_recognised(self) -> None:
        cases = {
            "Car insurance (Kfz-Versicherung)": "car",
            "Motor liability insurance (Kfz-Haftpflicht)": "car",
            "Personal liability insurance (Privathaftpflichtversicherung)": "personal_liability",
            "Household contents insurance (Hausratversicherung)": "household_contents",
            "Legal expenses insurance (Rechtsschutzversicherung)": "legal_expenses",
            "Term life insurance (Risikolebensversicherung)": "life",
            "Long-term care insurance (Pflegeversicherung)": "health",
            "Occupational disability insurance (Berufsunfähigkeitsversicherung)": "occupational_disability",
        }
        for insurance_type, key in cases.items():
            with self.subTest(insurance_type):
                self.assertEqual(cover_type_of(insurance_type).key, key)

    def test_unknown_types_have_no_cover(self) -> None:
        self.assertIsNone(cover_type_of("Pet insurance (Tierversicherung)"))
        self.assertIsNone(cover_type_of(None))


class ReviewInsuranceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "documents.db"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _save(self, document_id: str, filename: str, extraction) -> None:
        save_document(
            document_id,
            filename,
            "Insurance",
            "",
            _pdf("Versicherung"),
            self.database_path,
            extraction_json=extraction.model_dump_json(),
        )

    def test_policies_gaps_and_deadlines(self) -> None:
        self._save(
            "kfz",
            "kfz.pdf",
            _insurance(
                "Car insurance (Kfz-Versicherung)",
                "KFZ-1",
                DueDate(date="2026-11-30", description="Last day to cancel", page=1),
                DueDate(date="2027-01-01", description="Premium collected", page=1),
                DueDate(date="2026-10-01", description="Last day to cancel", page=1),
            ),
        )

        review = review_insurance(TODAY, None, self.database_path)

        [policy] = review["policies"]
        self.assertEqual(policy["cover"], "Car insurance (Kfz-Versicherung)")
        self.assertEqual(policy["premium"], "124,80 EUR")
        # Past deadlines are left out.
        self.assertEqual(
            [deadline["date"] for deadline in policy["upcoming_deadlines"]],
            ["2026-11-30", "2027-01-01"],
        )
        self.assertEqual(
            [item["date"] for item in review["cancellation_deadlines_soon"]],
            ["2026-11-30"],
        )
        missing = {item["cover"] for item in review["no_letter_found"]}
        self.assertIn("Personal liability insurance (Privathaftpflicht)", missing)
        self.assertIn("Health insurance (Krankenversicherung)", missing)
        self.assertNotIn("Car insurance (Kfz-Versicherung)", missing)
        # Optional cover is never listed as missing.
        self.assertNotIn("Term life insurance (Risikolebensversicherung)", missing)
        self.assertNotIn("_reference", policy)

    def test_two_reference_numbers_for_one_cover_may_be_double_cover(self) -> None:
        liability = "Personal liability insurance (Privathaftpflicht)"
        self._save("a", "haftpflicht_a.pdf", _insurance(liability, "PH-100"))
        self._save("b", "haftpflicht_a_2025.pdf", _insurance(liability, "PH 100"))
        self.assertEqual(
            review_insurance(TODAY, None, self.database_path)["possible_double_cover"],
            [],
        )

        self._save("c", "haftpflicht_b.pdf", _insurance(liability, "XY-9"))
        [double] = review_insurance(TODAY, None, self.database_path)[
            "possible_double_cover"
        ]
        self.assertEqual(double["policies"], 2)
        self.assertEqual(len(double["documents"]), 3)

    def test_the_unsaved_current_letter_is_included(self) -> None:
        current = ("new", "hausrat.pdf", _insurance("Hausratversicherung"))
        [policy] = review_insurance(TODAY, current, self.database_path)["policies"]
        self.assertEqual(policy["document"], "hausrat.pdf")
        self.assertEqual(policy["saved_on"], "not saved")

    def test_comparison_help_names_platforms_but_no_insurers(self) -> None:
        review = review_insurance(TODAY, None, self.database_path)

        names = [platform["name"] for platform in review["comparison_platforms"]]
        self.assertIn("Check24", names)
        self.assertIn("Verbraucherzentrale", names)
        for platform in review["comparison_platforms"]:
            self.assertTrue(platform["url"].startswith("https://"))
        self.assertTrue(review["comparison_checklist"])
        self.assertIn("does not recommend insurers", review["notice"])


class ReviewToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "documents.db"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_letter_details_are_masked_and_platform_names_are_kept(self) -> None:
        extraction = _insurance(
            "Hausratversicherung",
            None,
            DueDate(
                date="2026-12-01",
                description="Call Frau Laura Beispiel to cancel",
                page=1,
            ),
        )
        tools = build_chat_tools(
            RecordingEmbeddings(),
            "test-model",
            PiiMasker(),
            CurrentDocument("new", "hausrat.pdf", extraction),
            TODAY,
            self.database_path,
        )
        review_tool = {chat_tool.name: chat_tool for chat_tool in tools}[
            "review_my_insurance"
        ]

        result = review_tool.invoke({})

        self.assertNotIn("Laura", result)
        review = json.loads(result)
        self.assertEqual(
            [platform["name"] for platform in review["comparison_platforms"]],
            [platform.name for platform in COMPARISON_PLATFORMS],
        )
        [policy] = review["policies"]
        # Fixed cover names are not mistaken for names.
        self.assertEqual(
            policy["cover"], "Household contents insurance (Hausratversicherung)"
        )


def _review_view_app(result: str) -> None:
    from document_assistant.tool_visuals import tool_result_view

    tool_result_view("review_my_insurance", {}, result)()


class ReviewViewTests(unittest.TestCase):
    def test_the_review_shows_policies_gaps_and_platform_links(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            review = review_insurance(
                TODAY,
                (
                    "new",
                    "kfz.pdf",
                    _insurance(
                        "Kfz-Versicherung",
                        None,
                        DueDate(date="2026-11-30", description="Last day to cancel", page=1),
                    ),
                ),
                Path(directory) / "documents.db",
            )

        app = AppTest.from_function(
            _review_view_app, args=(json.dumps(review),), default_timeout=30
        ).run()

        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.dataframe), 1)
        markdown = "\n".join(element.value for element in app.markdown)
        self.assertIn("[Check24](https://www.check24.de/versicherungen/)", markdown)
        self.assertIn("Personal liability insurance (Privathaftpflicht) (recommended)", markdown)
        self.assertIn("30.11.2026 (in 18 days) – Last day to cancel, kfz.pdf", markdown)


class InsuranceNotesTests(unittest.TestCase):
    def test_choosing_insurance_notes_are_shipped(self) -> None:
        titles = {
            section.title
            for section in load_knowledge_sections()
            if section.topic == "Choosing insurance (Versicherungsbedarf)"
        }
        self.assertIn("Comparison platforms and independent advice (Vergleichsportale)", titles)
        self.assertIn("Switching insurance without a gap in cover", titles)
        self.assertIn("Mandatory insurance in Germany (Pflichtversicherung)", titles)


if __name__ == "__main__":
    unittest.main()
