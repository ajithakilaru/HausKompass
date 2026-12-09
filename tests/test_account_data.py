"""Downloading all of an account's data, and deleting the account."""

import io
import json
import tempfile
import unittest
import zipfile
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)
import numpy as np
from speed import slow
from streamlit.testing.v1 import AppTest

from document_assistant import document_store
from document_assistant.account_data import (
    AccountDeletionError,
    account_summary,
    carried_over_requests,
    delete_account,
    export_account,
)
from document_assistant.calendar_store import NewCalendarEvent, add_calendar_events
from document_assistant.conversation_store import save_conversation
from document_assistant.document_store import (
    save_document,
    save_document_embeddings,
    set_user_id_provider,
    user_database_path,
)
from document_assistant.memory_store import add_memory
from document_assistant.tax_store import (
    ACCEPTED,
    NewTaxClaim,
    list_tax_claims,
    save_tax_scan,
    set_tax_claim_status,
)
from document_assistant.usage_limit import record_requests, requests_today

USER = "issuer|test"
OTHER_USER = "issuer|other"


def _claim(description: str, year: int | None, amount: float) -> NewTaxClaim:
    return NewTaxClaim(
        document_id="doc-1",
        filename="handwerker.pdf",
        category="household_services",
        description=description,
        amount=amount,
        labour_cost=80.0,
        tax_year=year,
        year_source="invoice date",
        page=1,
        quote=f"{description}: {amount:.2f} EUR",
    )


class _AccountTestCase(unittest.TestCase):
    """A signed-in test account in a temporary folder, never the real data."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.users = Path(directory.name) / "users"
        patcher = mock.patch.object(document_store, "USERS_DIRECTORY", self.users)
        patcher.start()
        self.addCleanup(patcher.stop)
        set_user_id_provider(lambda: USER)
        self.addCleanup(set_user_id_provider, None)
        self.folder = user_database_path(USER).parent

    def _seed(self) -> None:
        save_document(
            "doc-1",
            "strom.pdf",
            "Energy",
            "An electricity bill.",
            b"%PDF-1 strom",
            extraction_json=json.dumps({"reference_number": "LW-481902"}),
        )
        save_document_embeddings("doc-1", "test-model", np.array([[0.1, 0.2]]))
        add_calendar_events(
            [NewCalendarEvent("doc-1", "strom.pdf", date(2026, 11, 15), "Pay the electricity bill", 1, 3)]
        )
        save_conversation(
            "conversation-1",
            "library",
            "All saved documents",
            [
                {"role": "user", "content": "When do I have to pay?"},
                {"role": "assistant", "content": "By 15.11.2026 [Page 1]."},
            ],
        )
        save_tax_scan(
            "doc-1",
            "handwerker.pdf",
            [_claim("Repair of the heating", 2026, 120.0), _claim("Undated work", None, 95.0)],
            [],
            0,
        )
        for claim in list_tax_claims():
            if claim.tax_year == 2026:
                set_tax_claim_status(claim.claim_id, ACCEPTED)
        add_memory("I live in Berlin.")
        record_requests("chat", 3)


class ExportTests(_AccountTestCase):
    def test_export_holds_every_kind_of_data_in_readable_files(self) -> None:
        self._seed()

        archive = zipfile.ZipFile(io.BytesIO(export_account()))
        names = archive.namelist()

        self.assertIn("README.txt", names)
        self.assertEqual(archive.read("documents/strom.pdf"), b"%PDF-1 strom")
        details = json.loads(archive.read("documents/strom.details.json"))
        self.assertEqual(details["details"], {"reference_number": "LW-481902"})
        self.assertEqual(details["summary"], "An electricity bill.")
        conversations = [name for name in names if name.startswith("conversations/")]
        self.assertEqual(len(conversations), 2)
        markdown = archive.read(next(name for name in conversations if name.endswith(".md")))
        self.assertIn("When do I have to pay?", markdown.decode("utf-8"))
        self.assertIn("Pay the electricity bill", archive.read("calendar.ics").decode("utf-8"))
        tax = archive.read("tax-deductions-2026.csv").decode("utf-8-sig")
        self.assertIn("Repair of the heating", tax)
        self.assertNotIn("Undated work", tax)
        self.assertEqual(archive.read("memories.txt").decode("utf-8"), "- I live in Berlin.\n")
        # Every table, with the undated item too, but not the search index.
        claims = json.loads(archive.read("database/tax_claims.json"))
        self.assertEqual(len(claims), 2)
        documents = json.loads(archive.read("database/documents.json"))
        self.assertEqual(documents[0]["pdf_bytes"], "see the file in documents/")
        self.assertIn("database/ai_usage.json", names)
        self.assertNotIn("database/document_chunks.json", names)

    def test_two_letters_with_the_same_name_are_both_kept(self) -> None:
        save_document("doc-1", "brief.pdf", "Other", "First", b"%PDF-1 a")
        save_document("doc-2", "brief.pdf", "Other", "Second", b"%PDF-1 b")

        archive = zipfile.ZipFile(io.BytesIO(export_account()))

        pdfs = sorted(name for name in archive.namelist() if name.endswith(".pdf"))
        self.assertEqual(len(pdfs), 2)
        self.assertEqual({archive.read(name) for name in pdfs}, {b"%PDF-1 a", b"%PDF-1 b"})

    def test_summary_counts_what_the_account_holds(self) -> None:
        self._seed()

        summary = account_summary()

        self.assertEqual(
            (
                summary.documents,
                summary.conversations,
                summary.deadlines,
                summary.tax_items,
                summary.memories,
            ),
            (1, 1, 1, 2, 1),
        )


class DeleteTests(_AccountTestCase):
    def test_delete_removes_the_account_folder_and_nothing_else(self) -> None:
        self._seed()
        set_user_id_provider(lambda: OTHER_USER)
        save_document("doc-9", "other.pdf", "Other", "Someone else's", b"%PDF-1 x")
        other_folder = user_database_path(OTHER_USER).parent
        set_user_id_provider(lambda: USER)

        delete_account(confirmed_by_user=True)

        self.assertFalse(self.folder.exists())
        self.assertTrue((other_folder / "documents.db").exists())

    def test_deleting_does_not_reset_todays_ai_requests(self) -> None:
        self._seed()
        today = date.today()

        delete_account(today=today, confirmed_by_user=True)

        # A new, empty account under the same sign-in still has today's count.
        self.assertEqual(requests_today(), 3)
        self.assertEqual(carried_over_requests(self.folder.name, today + timedelta(days=1)), 0)

    def test_only_an_accounts_own_folder_can_be_deleted(self) -> None:
        outside = self.users.parent / "elsewhere"
        save_document("doc-1", "x.pdf", "Other", "Summary", b"%PDF-1", outside / "documents.db")

        with self.assertRaises(AccountDeletionError):
            delete_account(outside / "documents.db", confirmed_by_user=True)
        with self.assertRaises(AccountDeletionError):
            delete_account(self.users / "documents.db", confirmed_by_user=True)

        self.assertTrue((outside / "documents.db").exists())

    def test_deleting_an_account_without_data_does_nothing(self) -> None:
        delete_account(confirmed_by_user=True)

        self.assertFalse(self.folder.exists())


def _your_data_page() -> None:
    import streamlit as st

    from document_assistant.your_data_ui import (
        ACCOUNT_DELETED_KEY,
        render_account_deleted,
        render_your_data_page,
    )

    # As in the app: after a deletion the page does not open the account again.
    deleted = st.session_state.get(ACCOUNT_DELETED_KEY, False)
    if render_account_deleted() or deleted:
        st.stop()
    render_your_data_page()


def _your_data_page_without_deletion() -> None:
    from document_assistant.your_data_ui import render_your_data_page

    render_your_data_page("To delete your whole account, open Your data in your Personal workspace.")


def _shared_demo_page() -> None:
    from document_assistant.your_data_ui import render_your_data_page

    render_your_data_page(shared=True)


@slow
class YourDataPageTests(_AccountTestCase):
    def _page(self) -> AppTest:
        app = AppTest.from_function(_your_data_page, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_page_shows_the_counts_and_offers_the_download(self) -> None:
        self._seed()

        app = self._page()

        text = " ".join(element.value for element in app.markdown)
        self.assertIn("1 saved document(s)", text)
        self.assertIn("2 tax item(s)", text)
        self.assertEqual(len(app.get("download_button")), 1)

    def test_where_the_account_cannot_be_deleted_the_page_says_why_and_offers_no_button(self) -> None:
        self._seed()
        app = AppTest.from_function(_your_data_page_without_deletion, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, app.exception)

        self.assertEqual([button.label for button in app.button], [])
        self.assertEqual(len(app.checkbox), 0)
        self.assertIn("Personal workspace", " ".join(caption.value for caption in app.caption))
        # The download is still there.
        self.assertEqual(len(app.get("download_button")), 1)

    def test_the_shared_demo_offers_neither_the_download_nor_a_deletion(self) -> None:
        self._seed()
        app = AppTest.from_function(_shared_demo_page, default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, app.exception)

        self.assertEqual(len(app.get("download_button")), 0)
        self.assertEqual([button.label for button in app.button], [])
        self.assertIn("everyone shares", app.info[0].value)
        # What the account holds is still shown.
        self.assertIn("1 saved document(s)", " ".join(element.value for element in app.markdown))

    def test_delete_needs_the_confirmation(self) -> None:
        self._seed()
        app = self._page()
        button = next(button for button in app.button if button.label == "Delete my account")
        # A browser cannot click it until the box is ticked.
        self.assertTrue(button.disabled)

        app.checkbox[0].check().run()
        next(button for button in app.button if button.label == "Delete my account").click().run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertFalse(self.folder.exists())
        self.assertIn("were deleted", app.success[0].value)
        self.assertEqual(len(app.button), 0)
        self.assertNotIn("confirm_account_deletion", app.session_state)


if __name__ == "__main__":
    unittest.main()
