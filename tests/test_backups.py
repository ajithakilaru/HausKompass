import json
import os
import tempfile
import unittest
from contextlib import closing
from datetime import datetime
from pathlib import Path
from unittest import mock

import database_key  # noqa: F401  (a key for the temporary test databases)

from document_assistant import database
from document_assistant.backups import (
    BACKUPS_FOLDER,
    BackupError,
    back_up,
    check_backup,
    databases,
    list_backups,
    restore,
)
from document_assistant.backups import (
    _key_name as key_name,
)

SECRET = "Laura Beispiel zahlt 184,60 EUR"
ACCOUNT = "a" * 64
WORKSPACE = "0123456789abcdef"
FILES = [
    Path("documents.db"),
    Path("users") / ACCOUNT / "documents.db",
    Path("users") / ACCOUNT / "workspaces" / WORKSPACE / "documents.db",
]


class BackupTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.data = Path(directory.name)
        for relative in FILES:
            self._write(relative, SECRET)
        # A copy taken by hand earlier: neither backed up nor touched.
        self._write(Path("backup-before-account-keys") / "users" / ACCOUNT / "documents.db", "old")

    def _write(self, relative: Path, value: str) -> None:
        path = self.data / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(database.connect(path, key_name(relative))) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS notes (text TEXT)")
            connection.execute("DELETE FROM notes")
            connection.execute("INSERT INTO notes VALUES (?)", (value,))
            connection.execute("PRAGMA user_version = 12")

    def _read(self, path: Path, relative: Path) -> str:
        with closing(database.connect(path, key_name(relative))) as connection:
            return connection.execute("SELECT text FROM notes").fetchone()[0]

    def _back_up(self, minute: int = 0, keep: int = 7) -> Path:
        folder, _ = back_up(self.data, datetime(2026, 12, 4, 15, minute), keep)
        return folder

    def test_every_database_is_copied_encrypted_with_its_own_key_and_checked(self) -> None:
        folder, files = back_up(self.data, datetime(2026, 12, 4, 15, 0))

        self.assertEqual(folder.name, "2026-12-04_150000")
        self.assertEqual([file.relative_path for file in files], sorted(path.as_posix() for path in FILES))
        self.assertTrue(all(file.schema_version == 12 for file in files))
        for relative in FILES:
            copy = folder / relative
            self.assertFalse(database.is_plaintext(copy))
            self.assertNotIn(SECRET.encode(), copy.read_bytes())
            self.assertEqual(self._read(copy, relative), SECRET)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["files"]), 3)
        self.assertEqual(list_backups(self.data), ["2026-12-04_150000"])
        self.assertFalse(any(path.name.endswith(".partial") for path in (self.data / BACKUPS_FOLDER).iterdir()))

    def test_a_backup_is_not_read_with_another_key(self) -> None:
        folder = self._back_up()
        with (
            mock.patch.dict(os.environ, {database.KEY_VARIABLE: database.generate_key()}),
            self.assertRaises(BackupError),
        ):
            check_backup(folder.name, self.data)

    def test_only_the_newest_backups_are_kept_and_other_folders_are_left(self) -> None:
        (self.data / BACKUPS_FOLDER).mkdir()
        by_hand = self.data / BACKUPS_FOLDER / "before-undo-2026-12-03.tar.gz"
        by_hand.write_bytes(b"x")
        for minute in range(4):
            self._back_up(minute, keep=2)
        self.assertEqual(list_backups(self.data), ["2026-12-04_150200", "2026-12-04_150300"])
        self.assertTrue(by_hand.exists())
        # A backup never copies the backups.
        self.assertEqual(databases(self.data), sorted(FILES))

    def test_a_restore_puts_the_databases_back_and_can_be_undone(self) -> None:
        folder = self._back_up()
        for relative in FILES:
            self._write(relative, "changed")
        newer = Path("users") / ("b" * 64) / "documents.db"
        self._write(newer, "new account")

        plan = restore(folder.name, self.data)
        self.assertIn(f"{newer.as_posix()}: kept, it is not in the backup", plan)
        self.assertEqual(self._read(self.data / FILES[1], FILES[1]), "changed")

        lines = restore(folder.name, self.data, apply=True)
        for relative in FILES:
            self.assertEqual(self._read(self.data / relative, relative), SECRET)
        self.assertEqual(self._read(self.data / newer, newer), "new account")
        # The state before the restore was backed up first.
        before = lines[-1].split("backup ")[1].rstrip(".")
        self.assertEqual(self._read(self.data / BACKUPS_FOLDER / before / FILES[1], FILES[1]), "changed")

    def test_a_damaged_or_changed_backup_is_refused_and_nothing_is_restored(self) -> None:
        folder = self._back_up()
        self._write(FILES[0], "changed")
        copy = folder / FILES[0]
        raw = bytearray(copy.read_bytes())
        raw[-100] ^= 0xFF
        copy.write_bytes(bytes(raw))

        with self.assertRaises(BackupError):
            restore(folder.name, self.data, apply=True)
        self.assertEqual(self._read(self.data / FILES[0], FILES[0]), "changed")
        self.assertEqual(list_backups(self.data), [folder.name])

    def test_a_manifest_cannot_name_a_file_outside_the_backup(self) -> None:
        folder = self._back_up()
        manifest = folder / "manifest.json"
        content = json.loads(manifest.read_text(encoding="utf-8"))
        content["files"][0]["relative_path"] = "../../documents.db"
        manifest.write_text(json.dumps(content), encoding="utf-8")
        with self.assertRaises(BackupError):
            restore(folder.name, self.data, apply=True)
        for name in ("../x", "2026-12-04_150000/.."):
            with self.subTest(name), self.assertRaises(BackupError):
                check_backup(name, self.data)


if __name__ == "__main__":
    unittest.main()
