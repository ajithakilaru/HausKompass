import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
import pymupdf
from streamlit.testing.v1 import AppTest

from document_assistant.chat_tools import ToolCallRecord
from document_assistant.conversation_store import (
    EXPORT_FORMATS,
    conversation_csv,
    conversation_json,
    conversation_markdown,
    conversation_pdf,
    conversation_title,
    delete_conversation,
    get_conversation,
    list_conversations,
    save_conversation,
)
from document_assistant.rag_trace import RetrievalTrace, RetrievedPassage

MESSAGES = [
    {"role": "user", "content": "Until when can I cancel?"},
    {
        "role": "assistant",
        "content": "Until 29.11.2026 (Page 1).",
        "tool_calls": [
            ToolCallRecord(
                "calculate_date",
                {"start_date": "2026-10-29", "amount": 1, "unit": "months"},
                '{"result_date": "2026-11-29"}',
            )
        ],
        "sources": ["[Page 1]\nZugang am 29.10.2026"],
        "unverified_dates": [],
        "missing_citation": False,
        "model": "anthropic/claude-haiku-5.5",
        "removed_instructions": 1,
        "retrieval": RetrievalTrace(
            "Until when can I cancel?",
            "test-model",
            3,
            "1 passages of this document",
            [RetrievedPassage("#1 Page 1", 0.5, True)],
        ),
    },
]


class ConversationStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "documents.db"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_messages_round_trip_with_tool_calls_and_trace(self) -> None:
        save_conversation("c1", "document", "brief.pdf", MESSAGES, self.database_path)

        conversation = get_conversation("c1", self.database_path)

        self.assertEqual(conversation.title, "Until when can I cancel?")
        self.assertEqual(conversation.messages, MESSAGES)

    def test_saving_again_updates_the_conversation(self) -> None:
        save_conversation("c1", "document", "brief.pdf", MESSAGES[:1], self.database_path)
        first = get_conversation("c1", self.database_path)
        save_conversation("c1", "document", "brief.pdf", MESSAGES, self.database_path)

        [conversation] = list_conversations(self.database_path)
        self.assertEqual(len(conversation.messages), 2)
        self.assertEqual(conversation.created_at, first.created_at)

    def test_conversations_are_listed_newest_first_and_can_be_deleted(self) -> None:
        save_conversation("old", "library", "All", MESSAGES, self.database_path)
        save_conversation("new", "library", "All", MESSAGES, self.database_path)

        self.assertEqual(
            [c.conversation_id for c in list_conversations(self.database_path)],
            ["new", "old"],
        )
        self.assertTrue(delete_conversation("old", self.database_path))
        self.assertFalse(delete_conversation("old", self.database_path))
        self.assertIsNone(get_conversation("old", self.database_path))

    def test_long_questions_are_shortened_for_the_title(self) -> None:
        title = conversation_title([{"role": "user", "content": "word " * 40}])
        self.assertLessEqual(len(title), 80)
        self.assertTrue(title.endswith("…"))

    def test_markdown_export_includes_sources_and_tool_calls(self) -> None:
        save_conversation("c1", "document", "brief.pdf", MESSAGES, self.database_path)

        markdown = conversation_markdown(get_conversation("c1", self.database_path))

        self.assertTrue(markdown.startswith("# Until when can I cancel?"))
        self.assertIn("Uploaded document: brief.pdf", markdown)
        self.assertIn("## Question\n\nUntil when can I cancel?", markdown)
        self.assertIn("## Answer\n\nUntil 29.11.2026 (Page 1).", markdown)
        self.assertIn("**Calculated a date**", markdown)
        self.assertIn('"result_date": "2026-11-29"', markdown)
        self.assertIn("> Zugang am 29.10.2026", markdown)

    def test_json_export_is_plain_json(self) -> None:
        save_conversation("c1", "document", "brief.pdf", MESSAGES, self.database_path)

        exported = json.loads(
            conversation_json(get_conversation("c1", self.database_path))
        )

        answer = exported["messages"][1]
        self.assertEqual(answer["tool_calls"][0]["name"], "calculate_date")
        self.assertEqual(answer["retrieval"]["passages"][0]["similarity"], 0.5)
        self.assertEqual(answer["model"], "anthropic/claude-haiku-5.5")

    def test_csv_export_has_one_row_per_message(self) -> None:
        save_conversation("c1", "document", "brief.pdf", MESSAGES, self.database_path)

        exported = conversation_csv(get_conversation("c1", self.database_path))

        # Excel needs the byte order mark to read UTF-8.
        self.assertTrue(exported.startswith("\ufeff"))
        rows = list(csv.DictReader(io.StringIO(exported.removeprefix("\ufeff"))))
        self.assertEqual([row["role"] for row in rows], ["user", "assistant"])
        self.assertEqual([row["turn"] for row in rows], ["1", "1"])
        self.assertEqual(rows[1]["content"], "Until 29.11.2026 (Page 1).")
        self.assertEqual(rows[1]["tool_calls"], "Calculated a date")
        self.assertEqual(rows[1]["model"], "anthropic/claude-haiku-5.5")
        self.assertEqual(rows[1]["source_count"], "1")
        self.assertIn("1 instruction-like passage", rows[1]["security_note"])

    def test_pdf_export_contains_the_conversation(self) -> None:
        messages = [
            {"role": "user", "content": "Prämie über 184,60 € <b>?</b>"},
            MESSAGES[1] | {"content": "**Kündigung** bis 29.11.2026 (Page 1)."},
        ]
        save_conversation("c1", "document", "brief.pdf", messages, self.database_path)

        exported = conversation_pdf(get_conversation("c1", self.database_path))

        document = pymupdf.open("pdf", exported)
        text = "".join(page.get_text() for page in document)
        self.assertIn("Prämie über 184,60 € <b>?</b>", text)
        self.assertIn("Kündigung bis 29.11.2026 (Page 1).", text)
        self.assertIn("Answered by Claude Haiku 5.5 (Anthropic)", text)
        self.assertIn("Calculated a date", text)
        self.assertIn("Zugang am 29.10.2026", text)

    def test_every_export_format_produces_content(self) -> None:
        save_conversation("c1", "document", "brief.pdf", MESSAGES, self.database_path)
        conversation = get_conversation("c1", self.database_path)

        self.assertEqual(
            [export_format.label for export_format in EXPORT_FORMATS],
            ["PDF", "Markdown", "CSV", "JSON"],
        )
        for export_format in EXPORT_FORMATS:
            with self.subTest(export_format.label):
                self.assertTrue(export_format.export(conversation))


def _conversations_page(database_path: str) -> None:
    from pathlib import Path
    from unittest import mock

    from document_assistant import conversation_store, conversations_ui

    def list_from_test_database():
        return conversation_store.list_conversations(Path(database_path))

    with mock.patch.object(
        conversations_ui, "list_conversations", list_from_test_database
    ):
        conversations_ui.render_conversations_page()


class ConversationsPageTests(unittest.TestCase):
    def test_page_shows_a_saved_conversation_with_downloads(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = Path(directory) / "documents.db"
            save_conversation("c1", "document", "brief.pdf", MESSAGES, database_path)

            app = AppTest.from_function(
                _conversations_page, args=(str(database_path),), default_timeout=30
            ).run()

            self.assertEqual(len(app.exception), 0)
            self.assertEqual(app.selectbox[0].value, "c1")
            self.assertIn(
                "Until when can I cancel?", [element.value for element in app.markdown]
            )
            self.assertEqual(len(app.get("download_button")), 4)
            self.assertEqual(len(app.chat_message), 2)


if __name__ == "__main__":
    unittest.main()
