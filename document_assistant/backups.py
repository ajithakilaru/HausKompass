"""Back up every database of the app, check each copy, and restore a backup.

    uv run python -m document_assistant.backups                 make a backup
    uv run python -m document_assistant.backups --list          list the backups
    uv run python -m document_assistant.backups --restore NAME  say what a restore would do
    uv run python -m document_assistant.backups --restore NAME --apply

A backup is a folder in data/backups named by its time, with every database
of every account and workspace at the same place as in data/. Each copy is
made inside one read of its database, so it is consistent even while the
app writes, and it is encrypted with the same key as the original: the
backup is as safe to keep as the data folder, and it is of no use without
the key. The key itself is never in a backup: keep HAUSKOMPASS_DATABASE_KEY
somewhere else, such as a password manager.

Every copy is opened again and checked (PRAGMA integrity_check) before the
backup counts; manifest.json lists each file with its SHA-256. The newest
KEEP backups are kept, older ones deleted. Folders not made by this module
(such as backups taken by hand) are never touched.

Restore only with the app stopped. It checks the backup first, then backs
up the current state, so a restore can itself be undone, and then puts each
database back. A database that is newer than the backup (an account made
since) is kept and named.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from document_assistant import database, document_store

DATA_DIRECTORY = document_store.DATABASE_PATH.parent
BACKUPS_FOLDER = "backups"
KEEP = 7
_NAME = re.compile(r"\d{4}-\d{2}-\d{2}_\d{6}")
_MANIFEST = "manifest.json"


class BackupError(database.Error):
    """A backup could not be made, or a backup is damaged."""


@dataclass(frozen=True)
class BackupFile:
    relative_path: str
    sha256: str
    size_bytes: int
    schema_version: int


def _key_name(relative: Path) -> str | None:
    # Where the database lives in data/ decides its key; asked of the
    # app's own rule, as if the data folder were the app's.
    return document_store.key_name_of(document_store.DATABASE_PATH.parent / relative)


def _key(key_name: str | None) -> str:
    master = database.database_key()
    return database.account_key(master, key_name) if key_name else master


def databases(data_directory: Path = DATA_DIRECTORY) -> list[Path]:
    """Every database of the app, relative to the data folder.

    Backups, and folders of earlier copies (named backup...), are left out.
    """
    found = []
    for path in sorted(data_directory.rglob("*.db")):
        relative = path.relative_to(data_directory)
        if relative.parts[0].startswith("backup"):
            continue
        found.append(relative)
    return found


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_database(source: Path, target: Path, key_name: str | None) -> int:
    """Copy one database, encrypted with its own key; return its schema version."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    key = _key(key_name)
    with closing(database.connect(source, key_name)) as connection:
        # The key is hexadecimal (checked by database_key), so it is safe here.
        connection.execute(f"ATTACH DATABASE ? AS backup KEY \"x'{key}'\"", (str(target),))
        try:
            # One read: what is copied is the database at one moment.
            connection.execute("BEGIN")
            try:
                version = int(connection.execute("PRAGMA main.user_version").fetchone()[0])
                connection.execute("SELECT sqlcipher_export('backup')")
                connection.execute(f"PRAGMA backup.user_version = {version}")
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise
        finally:
            connection.execute("DETACH DATABASE backup")
    return version


def check_database(path: Path, key_name: str | None) -> None:
    """Raise BackupError unless the copy opens with its key and is intact."""
    try:
        with closing(database.connect(path, key_name)) as connection:
            result = connection.execute("PRAGMA integrity_check").fetchone()[0]
    except database.Error as error:
        raise BackupError(f"{path.name} cannot be read: {error}") from error
    if result != "ok":
        raise BackupError(f"{path} is damaged: {result}")


def list_backups(data_directory: Path = DATA_DIRECTORY) -> list[str]:
    """The finished backups, oldest first."""
    folder = data_directory / BACKUPS_FOLDER
    if not folder.is_dir():
        return []
    return sorted(
        path.name for path in folder.iterdir() if _NAME.fullmatch(path.name) and (path / _MANIFEST).is_file()
    )


def back_up(
    data_directory: Path = DATA_DIRECTORY, now: datetime | None = None, keep: int = KEEP
) -> tuple[Path, list[BackupFile]]:
    """Make a checked backup of every database; return its folder and files."""
    name = (now or datetime.now()).strftime("%Y-%m-%d_%H%M%S")
    backups = data_directory / BACKUPS_FOLDER
    finished = backups / name
    if finished.exists():
        raise BackupError(f"A backup named {name} already exists.")
    partial = backups / f"{name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    files = []
    try:
        for relative in databases(data_directory):
            key_name = _key_name(relative)
            target = partial / relative
            version = copy_database(data_directory / relative, target, key_name)
            # Checked before its checksum is taken: opening a database sets
            # its journal mode, which is stored in the file.
            check_database(target, key_name)
            files.append(BackupFile(relative.as_posix(), _sha256(target), target.stat().st_size, version))
        (partial / _MANIFEST).parent.mkdir(parents=True, exist_ok=True)
        (partial / _MANIFEST).write_text(
            json.dumps(
                {"created_at": name, "files": [file.__dict__ for file in files]},
                indent=2,
            ),
            encoding="utf-8",
        )
        # Only a complete, checked backup gets its name.
        os.replace(partial, finished)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    for old in list_backups(data_directory)[:-keep] if keep > 0 else []:
        shutil.rmtree(backups / old)
    return finished, files


def _read_manifest(folder: Path) -> list[BackupFile]:
    try:
        manifest = json.loads((folder / _MANIFEST).read_text(encoding="utf-8"))
        return [BackupFile(**entry) for entry in manifest["files"]]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise BackupError(f"{folder.name} is not a finished backup: {error}") from error


def check_backup(name: str, data_directory: Path = DATA_DIRECTORY) -> list[BackupFile]:
    """Raise BackupError unless every file of the backup is as it was made."""
    if not _NAME.fullmatch(name):
        raise BackupError(f"There is no backup named {name!r}.")
    folder = data_directory / BACKUPS_FOLDER / name
    files = _read_manifest(folder)
    for file in files:
        relative = Path(file.relative_path)
        # The manifest names files inside the backup only.
        if relative.is_absolute() or ".." in relative.parts:
            raise BackupError(f"{file.relative_path} is outside the backup.")
        path = folder / relative
        if not path.is_file() or _sha256(path) != file.sha256:
            raise BackupError(f"{file.relative_path} is missing or was changed since the backup.")
        check_database(path, _key_name(relative))
    return files


def restore(name: str, data_directory: Path = DATA_DIRECTORY, apply: bool = False) -> list[str]:
    """Put the databases of a backup back; with apply False, only say what would happen.

    Run it only while the app is stopped.
    """
    files = check_backup(name, data_directory)
    restored = {file.relative_path for file in files}
    lines = [f"{file.relative_path}: back to the backup (schema version {file.schema_version})" for file in files]
    lines += [
        f"{relative.as_posix()}: kept, it is not in the backup"
        for relative in databases(data_directory)
        if relative.as_posix() not in restored
    ]
    if not apply:
        return [*lines, "Nothing was changed. Stop the app, then run again with --apply."]
    current, _ = back_up(data_directory, keep=0)
    folder = data_directory / BACKUPS_FOLDER / name
    for file in files:
        target = data_directory / file.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        # The log of changes belongs to the database being replaced.
        for suffix in ("-wal", "-shm", "-journal"):
            target.with_name(target.name + suffix).unlink(missing_ok=True)
        temporary = target.with_name(target.name + ".restoring")
        shutil.copyfile(folder / file.relative_path, temporary)
        os.replace(temporary, target)
    return [*lines, f"Restored. The state before is in the backup {current.name}."]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="list the backups")
    parser.add_argument("--restore", metavar="NAME", help="the backup to restore")
    parser.add_argument("--apply", action="store_true", help="with --restore: restore; without, only list")
    parser.add_argument("--keep", type=int, default=KEEP, help=f"backups to keep (default {KEEP})")
    options = parser.parse_args()
    from dotenv import load_dotenv

    # The database key, as the app reads it.
    load_dotenv(DATA_DIRECTORY.parent / ".env")
    if options.list:
        for name in list_backups():
            print(name)
        return
    if options.restore:
        for line in restore(options.restore, apply=options.apply):
            print(line)
        return
    folder, files = back_up(keep=options.keep)
    print(f"Backed up and checked {len(files)} database(s) in {folder}.")
    print("The key is not in the backup: without HAUSKOMPASS_DATABASE_KEY it cannot be read.")


if __name__ == "__main__":
    main()
