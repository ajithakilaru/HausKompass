"""The pages without a test file of their own render and show their data."""

import tempfile
import unittest

import database_key  # noqa: F401  (a key for the temporary test databases)
import developer_mode
from streamlit.testing.v1 import AppTest


def _account_page(directory: str, page: str) -> None:
    """Render one page for a test account whose data is in directory."""
    from datetime import date, timedelta
    from pathlib import Path
    from unittest import mock

    import streamlit as st

    from document_assistant import document_store
    from document_assistant.calendar_store import NewCalendarEvent, add_calendar_events
    from document_assistant.calendar_ui import render_calendar_page
    from document_assistant.chat_tools import ToolCallRecord
    from document_assistant.conversation_store import save_conversation
    from document_assistant.conversations_ui import render_conversations_page
    from document_assistant.document_library_ui import render_document_library
    from document_assistant.document_store import save_document, set_user_id_provider

    with mock.patch.object(document_store, "USERS_DIRECTORY", Path(directory) / "users"):
        set_user_id_provider(lambda: "issuer|test")
        try:
            if not st.session_state.get("seeded"):
                st.session_state.seeded = True
                import pymupdf

                letter = pymupdf.open()
                letter.new_page().insert_text((72, 72), "Zahlbar bis 15.11.2026")
                save_document("doc-1", "strom.pdf", "Energy", "Summary", letter.tobytes())
                add_calendar_events(
                    [
                        NewCalendarEvent(
                            "doc-1",
                            "strom.pdf",
                            date.today() + timedelta(days=3),
                            "Pay the electricity bill",
                            1,
                            3,
                        )
                    ]
                )
                save_conversation(
                    "conversation-1",
                    "library",
                    "All saved documents",
                    [
                        {"role": "user", "content": "When do I have to pay?"},
                        {
                            "role": "assistant",
                            "content": "By 15.11.2026 [Page 1].",
                            "tool_calls": [
                                ToolCallRecord("list_due_dates", {}, "No due dates.")
                            ],
                            "sources": ["[Page 1]\nZahlbar bis 15.11.2026"],
                        },
                    ],
                )
            if page == "calendar":
                render_calendar_page()
            elif page == "answer":
                from document_assistant.chat_message_ui import render_message
                from document_assistant.pii_masking import PiiMasker

                render_message(
                    {
                        "role": "assistant",
                        "content": "Pay the bill by 15.11.2026 [strom.pdf, page 1].",
                        "sources": [
                            (
                                "Document: strom.pdf (category Energy, saved 2026-11-24)\n"
                                "[Page 1]\nZahlbar bis 15.11.2026"
                            ),
                            "[Page 2]\nA passage of a letter that is not saved",
                        ],
                    },
                    PiiMasker(),
                    key="answer",
                )
            elif page == "conversations":
                render_conversations_page()
            else:
                render_document_library(None, "test-model")
        finally:
            set_user_id_provider(None)


def _details_page(key_data_card: bool = False) -> None:
    from document_assistant.document_extraction import (
        Amount,
        DueDate,
        build_extraction_model,
    )
    from document_assistant.extraction_ui import (
        render_document_details,
        render_key_data,
    )

    extraction = build_extraction_model("other")(
        document_type="other",
        reference_number="LW-481902",
        recipient_name="Laura Beispiel",
        recipient_address="Musterweg 4, 10115 Berlin",
        tax_id=None,
        personal_id_number=None,
        amount_to_pay=Amount(amount="86,40 EUR", billing_period=None, page=1),
        due_dates=[DueDate(date="2026-11-15", description="Pay the bill", page=1)],
        summary="An electricity bill.",
        required_action="Transfer the amount",
        source_evidence=[],
    )
    if key_data_card:
        render_key_data(extraction)
    render_document_details(extraction, include_key_data=not key_data_card)


def _knowledge_page() -> None:
    from document_assistant.knowledge_ui import render_knowledge_page

    render_knowledge_page()


class AccountPageTests(unittest.TestCase):
    def setUp(self) -> None:
        developer_mode.switch_on(self)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def _page(self, page: str) -> AppTest:
        app = AppTest.from_function(
            _account_page, args=(self.directory, page), default_timeout=30
        ).run()
        self.assertEqual(len(app.exception), 0, app.exception)
        return app

    def test_calendar_page_lists_open_deadlines_with_their_actions(self) -> None:
        app = self._page("calendar")

        text = " ".join(element.value for element in app.markdown)
        self.assertIn("Pay the electricity bill", text)
        self.assertIn("reminder 3 day(s) before", text)
        self.assertEqual(
            [button.label for button in app.button],
            ["◀", "▶", "Source: strom.pdf, page 1", "Done", "Remove"],
        )
        # The deadline is three days away, so its reminder is already shown.
        self.assertEqual([header.value for header in app.subheader], ["Open deadlines"])
        self.assertEqual(len(app.get("download_button")), 1)

    def test_the_source_of_a_deadline_opens_the_document(self) -> None:
        app = self._page("calendar")

        app.button(key="event_source_1").click().run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual([header.value for header in app.subheader][-1], "strom.pdf")
        self.assertIn(
            "The deadline “Pay the electricity bill” is on page 1.",
            [caption.value for caption in app.caption],
        )
        # The one page of the letter, marked as the deadline's page.
        (page,) = app.get("image")
        self.assertEqual(page.captions, ["▶ page 1"])
        self.assertIsNotNone(app.get("download_button"))

    def test_a_source_of_an_answer_opens_the_document_with_the_answer_marked(self) -> None:
        app = self._page("answer")

        # The cited letter is linked right below the answer, without its
        # passage; only the passage of a letter that is not saved is text.
        self.assertEqual([button.key for button in app.button], ["answer_cited_0"])
        self.assertEqual(app.button[0].label, "Source: strom.pdf, page 1")
        self.assertEqual([expander.label for expander in app.expander], ["Sources (1)"])
        self.assertIn("[Page 2]", [caption.value for caption in app.caption])
        self.assertNotIn("Zahlbar bis 15.11.2026", [text.value for text in app.text])
        app.button(key="answer_cited_0").click().run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertEqual([header.value for header in app.subheader][-1], "strom.pdf")
        self.assertIn(
            "The passage is on page 1; the lines the answer is based on are highlighted.",
            [caption.value for caption in app.caption],
        )
        (page,) = app.get("image")
        self.assertEqual(page.captions, ["▶ page 1"])
        # The line was found on the page, so no notice that it was not.
        self.assertEqual(len(app.info), 0)

    def test_the_month_grid_shows_only_the_description(self) -> None:
        from datetime import date

        from document_assistant.calendar_store import CalendarEvent
        from document_assistant.calendar_ui import _month_grid

        event = CalendarEvent(
            event_id=1,
            document_id="doc-1",
            filename="strom <2026>.pdf",
            due_date=date(2026, 11, 15),
            title="Pay the electricity bill",
            page=1,
            remind_days_before=3,
            done=False,
        )
        grid = _month_grid(2026, 11, [event])

        # The deadline on the 15th and its reminder on the 12th.
        self.assertEqual(grid.count("Pay the electricity bill</div>"), 2)
        self.assertIn(">⏰ Pay the electricity bill</div>", grid)
        self.assertNotIn("strom", grid)

    def test_conversations_page_shows_a_saved_conversation_and_deletes_it(self) -> None:
        app = self._page("conversations")

        text = " ".join(element.value for element in app.markdown)
        self.assertIn("When do I have to pay?", text)
        self.assertIn("By 15.11.2026 [Page 1].", text)
        self.assertEqual(
            [expander.label for expander in app.expander],
            ["Tool calls: Listed due dates", "Sources (1)"],
        )
        # The history is read-only: it offers no calendar or chat actions.
        self.assertEqual([button.label for button in app.button], ["Yes, delete it"])
        app.button[0].click().run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertIn("No conversations yet", app.info[0].value)

    def test_library_lists_saved_documents_by_category(self) -> None:
        app = self._page("library")

        category, document = app.sidebar.selectbox
        self.assertEqual(category.options, ["All categories", "Energy"])
        self.assertEqual(document.value, "doc-1")


class StaticPageTests(unittest.TestCase):
    def test_document_details_show_fields_and_due_dates(self) -> None:
        app = AppTest.from_function(_details_page, default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        text = " ".join(element.value for element in app.markdown)
        self.assertIn("LW-481902", text)
        self.assertIn("15.11.2026", text)
        self.assertIn("Pay the bill", text)
        self.assertIn("Transfer the amount", text)
        # Without the key data card, the table holds the key data too.
        self.assertIn("Laura Beispiel", text)
        self.assertIn("86,40 EUR", text)

    def test_key_data_card_shows_stated_values_and_names_the_missing_ones(self) -> None:
        app = AppTest.from_function(
            _details_page, args=(True,), default_timeout=30
        ).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        captions = [caption.value for caption in app.caption]
        for label in ("Name", "Address", "Reference number", "Amount to pay"):
            self.assertIn(label, captions)
        values = [element.value for element in app.markdown]
        self.assertIn("**Laura Beispiel**", values)
        self.assertIn("**Musterweg 4, 10115 Berlin**", values)
        self.assertIn("**86,40 EUR · page 1**", values)
        self.assertIn(
            "Not stated in this document: Tax ID, Personal identification number",
            captions,
        )
        # The table below the card does not repeat the key data.
        table = next(value for value in values if value.startswith("| Field"))
        self.assertNotIn("Laura Beispiel", table)
        self.assertNotIn("LW-481902", table)
        self.assertIn("Transfer the amount", table)

    def test_reference_notes_page_lists_the_shipped_notes(self) -> None:
        app = AppTest.from_function(_knowledge_page, default_timeout=30).run()

        self.assertEqual(len(app.exception), 0, app.exception)
        self.assertGreaterEqual(len(app.subheader), 5)
        self.assertGreaterEqual(len(app.expander), 10)


if __name__ == "__main__":
    unittest.main()
