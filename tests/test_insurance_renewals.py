import tempfile
import unittest
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
from speed import slow
from streamlit.testing.v1 import AppTest
from test_document_search import _pdf
from test_insurance_review import _insurance

from document_assistant.document_extraction import DueDate
from document_assistant.document_store import save_document
from document_assistant.insurance_renewals import upcoming_renewals

TODAY = date(2026, 12, 1)


def _renewals_page() -> None:
    from datetime import date
    from unittest import mock

    from document_assistant import insurance_renewals_ui
    from document_assistant.insurance_renewals import Renewal

    renewals = [
        Renewal(
            "kfz",
            "kfz.pdf",
            2,
            "Car insurance (Kfz-Versicherung)",
            "Last day to cancel",
            date(2027, 2, 15),
            date(2024, 2, 15),
        ),
        Renewal("hausrat", "hausrat.pdf", None, "", "Contract renews", date(2027, 1, 1)),
        # 90 days and more away: not listed.
        Renewal("haftpflicht", "haftpflicht.pdf", 1, "", "Contract renews", date(2027, 3, 1)),
        Renewal("rechtsschutz", "rechtsschutz.pdf", 1, "", "Contract renews", date(2027, 9, 30)),
    ]
    with mock.patch.object(insurance_renewals_ui, "upcoming_renewals", lambda today: renewals):
        insurance_renewals_ui.render_insurance_renewals(date(2026, 12, 1))


def _empty_renewals_page() -> None:
    from unittest import mock

    from document_assistant import insurance_renewals_ui

    with mock.patch.object(insurance_renewals_ui, "upcoming_renewals", lambda today: []):
        insurance_renewals_ui.render_insurance_renewals()


class UpcomingRenewalTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"

    def _save(self, document_id: str, filename: str, extraction) -> None:
        save_document(
            document_id,
            filename,
            "Insurance",
            "",
            _pdf(filename),
            self.database_path,
            extraction_json=extraction.model_dump_json(),
        )

    def test_a_date_ahead_is_kept_and_a_past_one_moves_to_its_next_year(self) -> None:
        self._save(
            "kfz",
            "kfz.pdf",
            _insurance(
                "Car insurance (Kfz-Versicherung)",
                "KFZ-1",
                DueDate(date="2024-09-30", description="Last day to cancel", page=2),
                DueDate(date="2024-12-31", description="End of the insurance period", page=2),
            ),
        )
        self._save(
            "hausrat",
            "hausrat.pdf",
            _insurance(
                "Household contents insurance (Hausratversicherung)",
                "HR-7",
                DueDate(date="2027-03-31", description="Cancellation must be received", page=1),
            ),
        )

        renewals = upcoming_renewals(TODAY, self.database_path)

        self.assertEqual(
            [(r.filename, r.due_date, r.letter_shows, r.page) for r in renewals],
            [
                ("hausrat.pdf", date(2027, 3, 31), None, 1),
                ("kfz.pdf", date(2027, 9, 30), date(2024, 9, 30), 2),
                # One cycle: the period ends after the deadline to cancel.
                ("kfz.pdf", date(2027, 12, 31), date(2024, 12, 31), 2),
            ],
        )
        self.assertEqual(renewals[0].days_until(TODAY), 120)
        self.assertEqual(renewals[1].insurance_type, "Car insurance (Kfz-Versicherung)")

    def test_only_yearly_dates_of_insurance_letters_count(self) -> None:
        self._save(
            "kfz",
            "kfz.pdf",
            _insurance(
                "Car insurance (Kfz-Versicherung)",
                "KFZ-1",
                DueDate(date="2027-01-15", description="Premium collected by direct debit", page=1),
                DueDate(date="2027-01-31", description="Cancel because of the price increase", page=1),
                DueDate(date="not a date", description="Last day to cancel", page=1),
            ),
        )

        self.assertEqual(upcoming_renewals(TODAY, self.database_path), [])

    def test_two_letters_of_one_policy_give_one_line_from_the_newer_letter(self) -> None:
        for document_id, written in (("old", "2024-09-30"), ("new", "2026-09-30")):
            self._save(
                document_id,
                f"{document_id}.pdf",
                _insurance(
                    "Car insurance (Kfz-Versicherung)",
                    "KFZ 1" if document_id == "old" else "KFZ-1",
                    DueDate(date=written, description="Last day to cancel", page=1),
                ),
            )
        # Another policy with the same date stays a line of its own.
        self._save(
            "other",
            "other.pdf",
            _insurance(
                "Legal expenses insurance (Rechtsschutzversicherung)",
                "RS-9",
                DueDate(date="2027-09-30", description="Last day to cancel", page=1),
            ),
        )

        renewals = upcoming_renewals(TODAY, self.database_path)

        self.assertEqual(
            [(r.filename, r.due_date) for r in renewals],
            [("new.pdf", date(2027, 9, 30)), ("other.pdf", date(2027, 9, 30))],
        )

    def test_without_insurance_letters_there_is_nothing(self) -> None:
        self.assertEqual(upcoming_renewals(TODAY, self.database_path), [])


@slow
class RenewalListTests(unittest.TestCase):
    def test_each_date_under_90_days_is_shown_with_its_letter(self) -> None:
        app = AppTest.from_function(_renewals_page, default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(app.subheader[0].value, "Insurance to renew")
        self.assertIn("in the next 90 days", app.caption[0].value)
        lines = [element.value for element in app.markdown]
        self.assertEqual(len(lines), 2)
        self.assertIn("**15.02.2027** (due in 76 days)", lines[0])
        self.assertIn("Car insurance (Kfz-Versicherung): Last day to cancel", lines[0])
        self.assertIn("the letter shows 15.02.2024", lines[0])
        self.assertNotIn("the letter shows", lines[1])
        self.assertEqual(
            [button.label for button in app.button],
            ["Source: kfz.pdf, page 2", "Source: hausrat.pdf"],
        )

    def test_nothing_is_shown_without_renewals(self) -> None:
        app = AppTest.from_function(_empty_renewals_page, default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual(len(app.subheader), 0)


if __name__ == "__main__":
    unittest.main()
