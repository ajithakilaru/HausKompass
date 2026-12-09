import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)

from document_assistant import database, document_store
from document_assistant.document_store import (
    DERIVED_TABLES,
    KEPT_TABLES,
    SCHEMA_VERSION,
    SchemaVersionError,
    delete_document,
    get_document,
    initialize_database,
    list_documents,
    migrate,
    save_document,
)


class DocumentStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "documents.db"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_saved_document_persists_and_can_be_deleted(self) -> None:
        pdf_bytes = b"%PDF-1.4 test document"
        self.assertTrue(
            save_document(
                document_id="document-hash",
                filename="invoice.pdf",
                category="Invoice",
                summary="Payment is due by November 1.",
                pdf_bytes=pdf_bytes,
                database_path=self.database_path,
            )
        )

        documents = list_documents(self.database_path)
        self.assertEqual(len(documents), 1)
        self.assertEqual(documents[0].category, "Invoice")

        saved = get_document("document-hash", self.database_path)
        self.assertIsNotNone(saved)
        self.assertEqual(saved.pdf_bytes, pdf_bytes)
        self.assertEqual(saved.summary, "Payment is due by November 1.")

        self.assertTrue(delete_document("document-hash", self.database_path))
        self.assertIsNone(get_document("document-hash", self.database_path))
        self.assertFalse(delete_document("document-hash", self.database_path))

    def test_duplicate_document_is_not_overwritten(self) -> None:
        self.assertTrue(
            save_document(
                "document-hash",
                "first.pdf",
                "Invoice",
                "First summary",
                b"first PDF",
                self.database_path,
            )
        )
        self.assertFalse(
            save_document(
                "document-hash",
                "second.pdf",
                "Contract",
                "Second summary",
                b"second PDF",
                self.database_path,
            )
        )

        saved = get_document("document-hash", self.database_path)
        self.assertIsNotNone(saved)
        self.assertEqual(saved.filename, "first.pdf")
        self.assertEqual(saved.pdf_bytes, b"first PDF")


def _create_notes(connection) -> None:
    connection.execute("CREATE TABLE notes (text TEXT NOT NULL)")
    connection.execute("INSERT INTO notes VALUES ('first')")


def _add_author(connection) -> None:
    connection.execute("ALTER TABLE notes ADD COLUMN author TEXT NOT NULL DEFAULT 'me'")


def _fail_halfway(connection) -> None:
    connection.execute("ALTER TABLE notes ADD COLUMN broken TEXT")
    connection.execute("INSERT INTO notes (text) VALUES ('half')")
    raise RuntimeError("the step failed")


class SchemaMigrationTests(unittest.TestCase):
    """A database is brought up to date step by step, and each step once."""

    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"

    def _connection(self):
        return closing(database.connect(self.database_path))

    def _version(self) -> int:
        with self._connection() as connection:
            return connection.execute("PRAGMA user_version").fetchone()[0]

    def _columns(self) -> list[str]:
        with self._connection() as connection:
            return [row["name"] for row in connection.execute("PRAGMA table_info(notes)")]

    def test_every_table_that_names_a_document_is_deleted_with_it_or_kept_on_purpose(self) -> None:
        # The schema has no foreign keys: delete_document deletes from
        # DERIVED_TABLES. A new table that names a document must be added
        # there, or to KEPT_TABLES, or its rows would outlive the document.
        initialize_database(self.database_path)
        with self._connection() as connection:
            tables = [row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
            naming = {
                table
                for table in tables
                if "document_id" in {row[1] for row in connection.execute(f"PRAGMA table_info('{table}')")}
            }

        self.assertEqual(naming - {"documents"}, set(DERIVED_TABLES) | set(KEPT_TABLES))
        self.assertFalse(set(DERIVED_TABLES) & set(KEPT_TABLES))

    def test_a_new_database_gets_the_current_version(self) -> None:
        initialize_database(self.database_path)

        self.assertEqual(self._version(), SCHEMA_VERSION)
        self.assertEqual(list_documents(self.database_path), [])

    def test_an_up_to_date_database_is_not_touched_again(self) -> None:
        initialize_database(self.database_path)
        step = mock.Mock()

        with mock.patch.object(document_store, "_MIGRATIONS", (step,) * SCHEMA_VERSION):
            initialize_database(self.database_path)

        step.assert_not_called()

    def test_only_the_steps_a_database_has_not_had_are_run(self) -> None:
        with self._connection() as connection:
            migrate(connection, [_create_notes])
        self.assertEqual(self._version(), 1)

        # A later release adds a step: the first is not run again (it would
        # fail, the table exists), and the data is kept.
        with self._connection() as connection:
            migrate(connection, [_create_notes, _add_author])
            rows = [tuple(row) for row in connection.execute("SELECT text, author FROM notes")]

        self.assertEqual(self._version(), 2)
        self.assertEqual(rows, [("first", "me")])

    def test_a_step_that_fails_leaves_the_database_as_it_was(self) -> None:
        with self._connection() as connection:
            migrate(connection, [_create_notes])

        with self._connection() as connection, self.assertRaises(RuntimeError):
            migrate(connection, [_create_notes, _fail_halfway, _add_author])

        self.assertEqual(self._version(), 1)
        self.assertEqual(self._columns(), ["text"])
        with self._connection() as connection:
            count = connection.execute("SELECT count(*) FROM notes").fetchone()[0]
        self.assertEqual(count, 1)
        # With the step repaired, the upgrade goes through.
        with self._connection() as connection:
            migrate(connection, [_create_notes, _add_author])
        self.assertEqual(self._columns(), ["text", "author"])

    def test_a_database_of_a_newer_app_is_refused_and_not_changed(self) -> None:
        initialize_database(self.database_path)
        with self._connection() as connection:
            connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")

        with self.assertRaises(SchemaVersionError) as raised:
            list_documents(self.database_path)

        # The pages show a database.Error as a message.
        self.assertIsInstance(raised.exception, database.Error)
        self.assertEqual(self._version(), SCHEMA_VERSION + 1)

    def test_a_database_from_before_versions_keeps_its_data(self) -> None:
        # As earlier releases left it: tables, data, no version number.
        initialize_database(self.database_path)
        save_document(
            document_id="old",
            filename="old.pdf",
            category="Tax",
            summary="",
            pdf_bytes=b"%PDF",
            database_path=self.database_path,
        )
        with self._connection() as connection:
            connection.execute("DROP TABLE paused_answers")
            connection.execute("PRAGMA user_version = 0")

        documents = list_documents(self.database_path)

        self.assertEqual([document.document_id for document in documents], ["old"])
        self.assertEqual(self._version(), SCHEMA_VERSION)
        with self._connection() as connection:
            connection.execute("SELECT count(*) FROM paused_answers").fetchone()


if __name__ == "__main__":
    unittest.main()
