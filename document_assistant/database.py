"""Encrypted SQLite databases (SQLCipher).

Every database the app opens is encrypted at rest with AES-256: documents,
summaries, extracted details, calendar entries, conversations (from which
exports are built in memory), and embeddings. Without the key a database file
is indistinguishable from random bytes.

The master key is a random 256-bit value in the HAUSKOMPASS_DATABASE_KEY
environment variable, read from `.env`, or in a file outside the project
that HAUSKOMPASS_DATABASE_KEY_FILE names. Each account's database has its own
key, derived from the master key and the account's folder name with
HMAC-SHA256, so the key of one account opens no other account's data. Keys
are used directly as SQLCipher keys, so no password-stretching is needed.

Databases of earlier versions are converted the first time they are opened:
plain-text ones are encrypted, and account databases still encrypted with the
master key are re-encrypted with the account's own key.

Use the names exported here instead of the sqlite3 module: SQLCipher has its
own exception classes, which do not inherit from sqlite3.Error.
"""

import hashlib
import hmac
import os
import re
import secrets
import threading
from pathlib import Path

from sqlcipher3 import dbapi2 as _sqlcipher

KEY_VARIABLE = "HAUSKOMPASS_DATABASE_KEY"
# The path of a file that holds the key, instead of the key itself. This
# keeps the key out of `.env`: in a file only the app's user may read, or
# in a secret that Docker, Kubernetes, or a cloud host mounts as a file.
KEY_FILE_VARIABLE = "HAUSKOMPASS_DATABASE_KEY_FILE"
Error = _sqlcipher.Error
OperationalError = _sqlcipher.OperationalError
Connection = _sqlcipher.Connection
Row = _sqlcipher.Row
Binary = _sqlcipher.Binary

_PLAINTEXT_HEADER = b"SQLite format 3\x00"
_KEY_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
# How long a connection waits for another one's write before it gives up.
BUSY_TIMEOUT_MS = 10_000
# One migration at a time, so two sessions never encrypt the same file at once.
_migration_lock = threading.Lock()


class DatabaseKeyError(Error):
    """The database key is missing, malformed, or does not open a database."""


def generate_key() -> str:
    """A new random key, as 64 hexadecimal characters."""
    return secrets.token_hex(32)


def database_key() -> str:
    """Return the configured key, or raise DatabaseKeyError if there is none."""
    key = os.getenv(KEY_VARIABLE, "").strip()
    if key_file := os.getenv(KEY_FILE_VARIABLE, "").strip():
        try:
            key = Path(key_file).expanduser().read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            raise DatabaseKeyError(
                f"The key file named in {KEY_FILE_VARIABLE} cannot be read "
                f"({error}), so your data cannot be stored encrypted."
            ) from error
        # A file written as a line of `.env` is accepted too.
        key = key.removeprefix(f"{KEY_VARIABLE}=").strip()
    if not key:
        raise DatabaseKeyError(
            f"{KEY_VARIABLE} is not set, so your data cannot be stored "
            "encrypted. Create a key with `uv run python -m "
            "document_assistant.database` and add it to `.env`."
        )
    if not _KEY_PATTERN.fullmatch(key):
        raise DatabaseKeyError(
            f"{KEY_VARIABLE} must be 64 hexadecimal characters. Create one with "
            "`uv run python -m document_assistant.database`."
        )
    return key.lower()


def account_key(master_key: str, account: str) -> str:
    """The key of one account's database, derived from the master key.

    account is the account's folder name. The derivation is one-way: an
    account key reveals neither the master key nor another account's key.
    """
    return hmac.new(
        bytes.fromhex(master_key), account.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def _key_pragma(key: str) -> str:
    # The key is validated as hexadecimal, so it is safe inside the statement.
    return f"PRAGMA key = \"x'{key}'\""


def is_plaintext(path: Path) -> bool:
    """Whether path is an unencrypted SQLite database."""
    try:
        with path.open("rb") as file:
            return file.read(len(_PLAINTEXT_HEADER)) == _PLAINTEXT_HEADER
    except FileNotFoundError:
        return False


def _encrypt_in_place(path: Path, key: str) -> None:
    """Replace a plain-text database with an encrypted copy of it."""
    encrypted_path = path.with_name(path.name + ".encrypting")
    encrypted_path.unlink(missing_ok=True)
    connection = _sqlcipher.connect(str(path))
    try:
        user_version = connection.execute("PRAGMA user_version").fetchone()[0]
        connection.execute(
            f"ATTACH DATABASE ? AS encrypted KEY \"x'{key}'\"",
            (str(encrypted_path),),
        )
        connection.execute("SELECT sqlcipher_export('encrypted')")
        connection.execute(f"PRAGMA encrypted.user_version = {int(user_version)}")
        connection.execute("DETACH DATABASE encrypted")
    finally:
        connection.close()
    os.replace(encrypted_path, path)
    # A leftover journal belongs to the plain-text file and would hold its data.
    for suffix in ("-journal", "-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)


def _open(path: Path, key: str) -> Connection:
    """Open path with key; raise DatabaseKeyError if the key does not fit."""
    connection = _sqlcipher.connect(str(path))
    try:
        connection.execute(_key_pragma(key))
        # The key is checked only when the first page is read.
        connection.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except _sqlcipher.DatabaseError as error:
        connection.close()
        raise DatabaseKeyError(
            f"{path.name} cannot be opened with the configured "
            f"{KEY_VARIABLE}. Was the key changed? ({error})"
        ) from error
    connection.row_factory = Row
    # Sessions of one account share its database: one waits for another's
    # write instead of failing at once with "database is locked".
    connection.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    # Readers no longer wait for a writer, nor a writer for readers. The mode
    # is stored in the file, so this changes it once; the log of changes
    # (the -wal file) is encrypted like the database.
    connection.execute("PRAGMA journal_mode = WAL")
    return connection


def connect(path: Path, account: str | None = None) -> Connection:
    """Open the encrypted database at path, creating it if needed.

    account is the folder name of the account the database belongs to; its
    database is opened with the account's own key. Without an account (the
    evaluation library, the database of earlier versions) the master key is
    used.
    """
    master_key = database_key()
    key = account_key(master_key, account) if account else master_key
    if is_plaintext(path):
        with _migration_lock:
            if is_plaintext(path):
                _encrypt_in_place(path, key)
    try:
        return _open(path, key)
    except DatabaseKeyError:
        if account is None:
            raise
    # An account database from before accounts had their own keys is still
    # encrypted with the master key: give it the account's key, once.
    with _migration_lock:
        try:
            # Another session may have converted it in the meantime.
            return _open(path, key)
        except DatabaseKeyError:
            pass
        connection = _open(path, master_key)
        try:
            # Changing the key rewrites every page, which needs the plain
            # rollback journal; the next open switches back to WAL.
            connection.execute("PRAGMA journal_mode = DELETE")
            connection.execute(f"PRAGMA rekey = \"x'{key}'\"")
        finally:
            connection.close()
    return _open(path, key)


if __name__ == "__main__":
    print(f"{KEY_VARIABLE}={generate_key()}")
