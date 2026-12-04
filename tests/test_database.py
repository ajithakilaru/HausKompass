import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)

from document_assistant import database
from document_assistant.conversation_store import (
    conversation_markdown,
    get_conversation,
    save_conversation,
)
from document_assistant.document_store import SCHEMA_VERSION, get_document, save_document

SECRET_NAME = "Laura Beispiel"


class EncryptedDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"

    def test_saved_data_is_not_stored_in_plain_text(self) -> None:
        save_document(
            "doc",
            "nebenkosten.pdf",
            "Rent",
            f"Letter to {SECRET_NAME}",
            f"%PDF {SECRET_NAME}".encode(),
            self.database_path,
        )
        save_conversation(
            "conv",
            "document",
            "nebenkosten.pdf",
            [
                {"role": "user", "content": f"When must {SECRET_NAME} pay?"},
                {"role": "assistant", "content": f"{SECRET_NAME} pays by 15.11."},
            ],
            self.database_path,
        )

        raw = self.database_path.read_bytes()
        self.assertFalse(database.is_plaintext(self.database_path))
        for secret in [SECRET_NAME, "nebenkosten", "15.11.", "conversations"]:
            self.assertNotIn(secret.encode(), raw)
            self.assertNotIn(secret.encode("utf-16-le"), raw)
        # The standard SQLite library cannot read it.
        with (
            closing(sqlite3.connect(self.database_path)) as connection,
            self.assertRaises(sqlite3.DatabaseError),
        ):
            connection.execute("SELECT * FROM documents").fetchall()

        # With the key, everything reads back, and exports are built from it.
        self.assertIn(SECRET_NAME, get_document("doc", self.database_path).summary)
        conversation = get_conversation("conv", self.database_path)
        self.assertIn(SECRET_NAME, conversation_markdown(conversation))

    def test_a_session_writes_while_another_reads_and_the_log_is_encrypted(self) -> None:
        save_document("doc", "a.pdf", "Tax", "s", b"%PDF", self.database_path)
        with closing(database.connect(self.database_path)) as reader:
            self.assertEqual(reader.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(reader.execute("PRAGMA busy_timeout").fetchone()[0], database.BUSY_TIMEOUT_MS)
            # A read in progress, as in another session's page.
            reader.execute("BEGIN")
            reader.execute("SELECT count(*) FROM documents").fetchone()
            save_document("doc2", "b.pdf", "Tax", f"Letter to {SECRET_NAME}", b"%PDF", self.database_path)
            # The reader still sees the library as it was when its read began.
            self.assertEqual(reader.execute("SELECT count(*) FROM documents").fetchone()[0], 1)
            reader.execute("COMMIT")
            log = self.database_path.with_name(self.database_path.name + "-wal")
            self.assertTrue(log.exists())
            self.assertNotIn(SECRET_NAME.encode(), log.read_bytes())
        self.assertIn(SECRET_NAME, get_document("doc2", self.database_path).summary)

    def test_wrong_key_is_refused(self) -> None:
        save_document("doc", "a.pdf", "Tax", "s", b"%PDF", self.database_path)
        with (
            mock.patch.dict(os.environ, {database.KEY_VARIABLE: database.generate_key()}),
            self.assertRaises(database.DatabaseKeyError),
        ):
            get_document("doc", self.database_path)

    def test_missing_or_malformed_key_is_refused(self) -> None:
        for key in ["", "not-a-key", "ab" * 31]:
            with (
                self.subTest(key=key),
                mock.patch.dict(os.environ, {database.KEY_VARIABLE: key}),
                self.assertRaises(database.DatabaseKeyError),
            ):
                get_document("doc", self.database_path)
        self.assertFalse(self.database_path.exists())

    def test_key_errors_are_caught_as_database_errors(self) -> None:
        # The pages catch database.Error, so a bad key shows a message there.
        self.assertTrue(issubclass(database.DatabaseKeyError, database.Error))

    def test_plain_text_database_is_encrypted_on_first_open(self) -> None:
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.execute(
                "CREATE TABLE documents (document_id TEXT PRIMARY KEY, "
                "filename TEXT NOT NULL, category TEXT NOT NULL, summary TEXT "
                "NOT NULL, saved_at TEXT NOT NULL, pdf_bytes BLOB NOT NULL, "
                "extraction_json TEXT)"
            )
            connection.execute(
                "INSERT INTO documents VALUES ('old', 'old.pdf', 'Tax', ?, '2026-01-01', x'00', NULL)",
                (f"Letter to {SECRET_NAME}",),
            )
            # No schema version: a database from before versions were kept.
        self.assertTrue(database.is_plaintext(self.database_path))

        stored = get_document("old", self.database_path)

        self.assertEqual(stored.summary, f"Letter to {SECRET_NAME}")
        self.assertFalse(database.is_plaintext(self.database_path))
        self.assertNotIn(SECRET_NAME.encode(), self.database_path.read_bytes())
        self.assertEqual(
            [path.name for path in self.database_path.parent.iterdir()],
            ["documents.db"],
        )
        # Opened by the store, it was also brought up to the current schema.
        with closing(database.connect(self.database_path)) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone()[0], SCHEMA_VERSION)

    def test_encrypting_keeps_the_schema_version(self) -> None:
        with closing(sqlite3.connect(self.database_path)) as connection, connection:
            connection.execute("CREATE TABLE notes (text TEXT)")
            connection.execute("PRAGMA user_version = 3")

        with closing(database.connect(self.database_path)) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]

        self.assertFalse(database.is_plaintext(self.database_path))
        self.assertEqual(version, 3)


class AccountKeyTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database_path = Path(directory.name) / "documents.db"

    def _write(self, account: str | None, text: str) -> None:
        with closing(database.connect(self.database_path, account)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS notes (text TEXT)")
            connection.execute("INSERT INTO notes VALUES (?)", (text,))

    def _read(self, account: str | None) -> list[str]:
        with closing(database.connect(self.database_path, account)) as connection:
            return [row["text"] for row in connection.execute("SELECT text FROM notes")]

    def test_every_account_has_its_own_key(self) -> None:
        master = database.database_key()

        alice, bob = database.account_key(master, "alice"), database.account_key(master, "bob")

        self.assertRegex(alice, r"^[0-9a-f]{64}$")
        self.assertEqual(alice, database.account_key(master, "alice"))
        self.assertEqual(len({master, alice, bob}), 3)

    def test_an_account_database_opens_only_with_that_accounts_key(self) -> None:
        self._write("alice", "Letter to Laura Beispiel")

        self.assertEqual(self._read("alice"), ["Letter to Laura Beispiel"])
        # Neither the master key itself nor another account's key opens it.
        master = database.database_key()
        for key in [master, database.account_key(master, "bob")]:
            with self.subTest(key=key[:6]), self.assertRaises(database.DatabaseKeyError):
                database._open(self.database_path, key)

    def test_a_database_encrypted_with_the_master_key_gets_the_account_key(self) -> None:
        # As saved by the version before accounts had their own keys.
        self._write(None, "Letter to Laura Beispiel")

        self.assertEqual(self._read("alice"), ["Letter to Laura Beispiel"])

        with self.assertRaises(database.DatabaseKeyError):
            database._open(self.database_path, database.database_key())
        # Later opens, and new data, use the account's key.
        self._write("alice", "Second letter")
        self.assertEqual(len(self._read("alice")), 2)
        self.assertEqual([path.name for path in self.database_path.parent.iterdir()], ["documents.db"])

    def test_a_database_of_another_installation_is_still_refused(self) -> None:
        self._write("alice", "Letter")
        with (
            mock.patch.dict(os.environ, {database.KEY_VARIABLE: database.generate_key()}),
            self.assertRaises(database.DatabaseKeyError),
        ):
            self._read("alice")
        # The failed attempt changed nothing.
        self.assertEqual(self._read("alice"), ["Letter"])

    def test_signed_in_accounts_are_stored_with_their_own_key(self) -> None:
        from document_assistant import document_store

        users_directory = self.database_path.parent / "users"
        with mock.patch.object(document_store, "USERS_DIRECTORY", users_directory):
            document_store.set_user_id_provider(lambda: "issuer|alice")
            self.addCleanup(document_store.set_user_id_provider, None)
            save_document("doc", "a.pdf", "Tax", "summary", b"%PDF")
            path = document_store.user_database_path("issuer|alice")

            self.assertEqual(document_store.account_of(path), path.parent.name)
            self.assertIsNone(document_store.account_of(self.database_path))
            self.assertEqual(get_document("doc").filename, "a.pdf")
        with self.assertRaises(database.DatabaseKeyError):
            database._open(path, database.database_key())


if __name__ == "__main__":
    unittest.main()
