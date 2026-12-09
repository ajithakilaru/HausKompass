"""One connection per database for a page run, a count of writes, and syncs that run only after a write."""

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)

from document_assistant import database, sync_guard
from document_assistant.document_store import _connect, initialize_database, list_documents, save_document
from document_assistant.shared_connections import page_connections, write_count
from document_assistant.sync_guard import run_when_changed


class _DatabaseTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "documents.db"
        initialize_database(self.path)
        sync_guard.forget_syncs()

    def _save(self, document_id: str) -> None:
        save_document(document_id, f"{document_id}.pdf", "Tax", "", b"%PDF", database_path=self.path)


class SharedConnectionTests(_DatabaseTestCase):
    def test_a_page_run_opens_each_database_once(self) -> None:
        with mock.patch.object(database, "connect", wraps=database.connect) as opened:
            with page_connections():
                self._save("a")
                self._save("b")
                self.assertEqual(len(list_documents(self.path)), 2)
            self.assertEqual(opened.call_count, 1)
            # Outside a page run every call opens its own, as before: two each,
            # one to check the schema and one for the work.
            list_documents(self.path)
            list_documents(self.path)
            self.assertEqual(opened.call_count, 5)

    def test_a_connection_in_a_transaction_is_not_handed_out_again(self) -> None:
        with page_connections():
            outer = _connect(self.path)
            with outer:
                inner = _connect(self.path)
                # Its own connection: a commit there cannot end this transaction early.
                self.assertIsNot(inner._connection, outer._connection)
                inner.close()
            self.assertIs(_connect(self.path)._connection, outer._connection)

    def test_only_committed_changes_are_counted_as_writes(self) -> None:
        before = write_count(self.path)
        list_documents(self.path)
        self.assertEqual(write_count(self.path), before)
        self._save("a")
        self.assertEqual(write_count(self.path), before + 1)
        with self.assertRaises(RuntimeError), closing(_connect(self.path)) as connection, connection:
            connection.execute("DELETE FROM documents")
            raise RuntimeError("rolled back")
        self.assertEqual(write_count(self.path), before + 1)
        self.assertEqual(len(list_documents(self.path)), 1)


class SyncGuardTests(_DatabaseTestCase):
    def test_a_sync_runs_again_only_after_a_write_or_with_other_inputs(self) -> None:
        runs = []

        def sync() -> int:
            runs.append(1)
            return 1

        self.assertEqual(run_when_changed("test", self.path, sync, "2026-12-01"), 1)
        self.assertEqual(run_when_changed("test", self.path, sync, "2026-12-01"), 0)
        self.assertEqual(len(runs), 1)
        self._save("a")
        run_when_changed("test", self.path, sync, "2026-12-01")
        self.assertEqual(len(runs), 2)
        # Another day is another sync.
        run_when_changed("test", self.path, sync, "2026-12-02")
        self.assertEqual(len(runs), 3)

    def test_a_sync_runs_again_after_a_while_for_writes_of_other_processes(self) -> None:
        runs = []
        run_when_changed("test", self.path, lambda: runs.append(1) or 0)
        with mock.patch.object(sync_guard.time, "monotonic", return_value=10**9):
            run_when_changed("test", self.path, lambda: runs.append(1) or 0)
        self.assertEqual(len(runs), 2)


if __name__ == "__main__":
    unittest.main()
