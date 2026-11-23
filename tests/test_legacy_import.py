import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date
from pathlib import Path

import database_key  # noqa: F401  (a key for the temporary test databases)
import numpy as np

from document_assistant.calendar_store import (
    NewCalendarEvent,
    add_calendar_events,
    list_calendar_events,
)
from document_assistant.conversation_store import list_conversations, save_conversation
from document_assistant.document_store import (
    list_documents,
    load_document_embeddings,
    save_document,
    save_document_embeddings,
)
from document_assistant.legacy_import import import_legacy_data


class LegacyImportTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.legacy = Path(directory.name) / "documents.db"
        self.account = Path(directory.name) / "users" / "abc" / "documents.db"

    def _fill_legacy(self) -> None:
        save_document("doc", "strom.pdf", "Energy", "Summary", b"%PDF", self.legacy)
        save_document_embeddings("doc", "model", np.ones((2, 3)), self.legacy)
        add_calendar_events(
            [NewCalendarEvent("doc", "strom.pdf", date(2026, 11, 30), "Pay", 1, 7)],
            self.legacy,
        )
        save_conversation("conv", "library", "Saved documents", [], self.legacy)

    def test_earlier_data_appears_in_the_account(self) -> None:
        self._fill_legacy()
        # The account already has a deadline of its own, which is kept.
        add_calendar_events(
            [NewCalendarEvent("own", "own.pdf", date(2026, 12, 5), "Own", None, 3)],
            self.account,
        )

        copied = import_legacy_data(self.account, self.legacy)

        self.assertEqual(copied["documents"], 1)
        self.assertEqual(copied["calendar_events"], 1)
        self.assertEqual([d.filename for d in list_documents(self.account)], ["strom.pdf"])
        events = list_calendar_events(self.account)
        self.assertEqual([event.title for event in events], ["Pay", "Own"])
        self.assertEqual(events[0].remind_days_before, 7)
        self.assertEqual(len(list_conversations(self.account)), 1)
        ids, vectors = load_document_embeddings("model", self.account)
        self.assertEqual((ids, vectors.shape), (["doc", "doc"], (2, 3)))
        # The source keeps its data.
        self.assertEqual(len(list_calendar_events(self.legacy)), 1)

    def test_running_twice_copies_nothing_twice(self) -> None:
        self._fill_legacy()
        import_legacy_data(self.account, self.legacy)

        copied = import_legacy_data(self.account, self.legacy)

        self.assertEqual(set(copied.values()), {0})
        self.assertEqual(len(list_calendar_events(self.account)), 1)
        self.assertEqual(len(load_document_embeddings("model", self.account)[0]), 2)

    def test_plain_text_database_from_before_extraction_is_imported(self) -> None:
        with closing(sqlite3.connect(self.legacy)) as connection, connection:
            connection.execute(
                "CREATE TABLE documents (document_id TEXT PRIMARY KEY, "
                "filename TEXT NOT NULL, category TEXT NOT NULL, summary TEXT "
                "NOT NULL, saved_at TEXT NOT NULL, pdf_bytes BLOB NOT NULL)"
            )
            connection.execute(
                "INSERT INTO documents VALUES ('old', 'old.pdf', 'Tax', '', "
                "'2026-01-01', x'00')"
            )

        import_legacy_data(self.account, self.legacy)

        self.assertEqual([d.filename for d in list_documents(self.account)], ["old.pdf"])


if __name__ == "__main__":
    unittest.main()
