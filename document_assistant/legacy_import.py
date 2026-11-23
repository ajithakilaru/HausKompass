"""Copy data saved before sign-in existed into one account.

Before accounts, everything was saved in data/documents.db. The app no longer
opens that file, so its documents, calendar deadlines, conversations, and
evaluation runs are not shown to anyone. This command copies them into the
database of one account. It is run by whoever runs the server, never by the
app itself: the shared file must not go to whichever household signs in first.

    uv run python -m document_assistant.legacy_import          # list accounts
    uv run python -m document_assistant.legacy_import <account folder>

The source keeps all its data (it is encrypted in place, like every database
the app opens), and running the command twice copies nothing twice.
"""

import argparse
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

from document_assistant import database
from document_assistant.document_store import (
    DATABASE_PATH,
    USERS_DIRECTORY,
    account_of,
    initialize_database,
)

# Tables copied row by row; rows already in the account are kept as they are.
# calendar_events gets new IDs, its UNIQUE constraint prevents duplicates.
_TABLES = {
    "documents": ["document_id"],
    "calendar_events": ["document_id", "due_date", "title"],
    "conversations": ["conversation_id"],
    "rag_evaluation_runs": ["run_id"],
    "knowledge_embeddings": ["text_hash", "embedding_model"],
}


def account_databases() -> list[Path]:
    return sorted(USERS_DIRECTORY.glob("*/documents.db"))


def _columns(connection, schema: str, table: str) -> list[str]:
    return [
        row["name"]
        for row in connection.execute(f'PRAGMA {schema}.table_info("{table}")')
    ]


def import_legacy_data(
    target_path: Path, legacy_path: Path = DATABASE_PATH
) -> dict[str, int]:
    """Copy the legacy database into target_path; return new rows per table."""
    if not legacy_path.exists():
        raise FileNotFoundError(f"There is no earlier database at {legacy_path}.")
    if legacy_path.resolve() == target_path.resolve():
        raise ValueError("The source and the target are the same file.")
    # Bring both databases up to the current schema and encryption first.
    initialize_database(legacy_path)
    initialize_database(target_path)
    key = database.database_key()
    copied: dict[str, int] = {}
    with closing(
        database.connect(target_path, account_of(target_path))
    ) as connection, connection:
        connection.execute(
            f"ATTACH DATABASE ? AS legacy KEY \"x'{key}'\"", (str(legacy_path),)
        )
        for table, unique_columns in _TABLES.items():
            columns = [
                column
                for column in _columns(connection, "legacy", table)
                if column in _columns(connection, "main", table)
                and column != "event_id"
            ]
            column_list = ", ".join(columns)
            match = " AND ".join(
                f"main.{table}.{column} = legacy.{table}.{column}"
                for column in unique_columns
            )
            cursor = connection.execute(
                f"INSERT INTO main.{table} ({column_list}) "
                f"SELECT {column_list} FROM legacy.{table} "
                f"WHERE NOT EXISTS (SELECT 1 FROM main.{table} WHERE {match})"
            )
            copied[table] = cursor.rowcount
        # Chunk embeddings have no key of their own: copy those of documents
        # that have none in the account yet, so a second run adds nothing.
        cursor = connection.execute(
            """
            INSERT INTO main.document_chunks (document_id, embedding_model, embedding)
            SELECT document_id, embedding_model, embedding
            FROM legacy.document_chunks
            WHERE NOT EXISTS (
                SELECT 1 FROM main.document_chunks AS existing
                WHERE existing.document_id = legacy.document_chunks.document_id
                AND existing.embedding_model = legacy.document_chunks.embedding_model
            )
            ORDER BY rowid
            """
        )
        copied["document_chunks"] = cursor.rowcount
    return copied


def _describe(path: Path) -> str:
    with closing(database.connect(path, account_of(path))) as connection:
        documents = connection.execute("SELECT count(*) FROM documents").fetchone()[0]
        events = connection.execute(
            "SELECT count(*) FROM calendar_events"
        ).fetchone()[0]
    changed = datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m.%Y %H:%M")
    return (
        f"{path.parent.name}  ({documents} documents, {events} deadlines, "
        f"last changed {changed})"
    )


def main(arguments: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    load_dotenv(DATABASE_PATH.parent.parent / ".env")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "account",
        nargs="?",
        help="The account folder name under data/users to copy the data into.",
    )
    options = parser.parse_args(arguments)

    accounts = account_databases()
    if options.account is None:
        if not accounts:
            print("No account has signed in yet. Sign in once, then run this again.")
            return 1
        print("Accounts (sign in and save something to see which one is yours):")
        for path in accounts:
            print(f"  {_describe(path)}")
        print("\nRun again with the account folder name to copy the earlier data.")
        return 0

    target = USERS_DIRECTORY / options.account / "documents.db"
    if target not in accounts:
        print(f"There is no account folder named {options.account}.")
        return 1
    copied = import_legacy_data(target)
    for table, count in copied.items():
        print(f"{table}: {count} copied")
    return 0


if __name__ == "__main__":
    sys.exit(main())
