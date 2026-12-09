"""Take databases back to an earlier schema version, to run an earlier app again.

A version of the app refuses a database that a newer version has changed
(document_store.migrate). To go back to an earlier version of the app:

1. Stop the app and copy the whole `data` folder somewhere safe.
2. With the newer code still checked out, run

       uv run python -m document_assistant.schema_rollback --to 1

   It lists what it would do; add `--apply` to do it.
3. Check out the earlier version of the app and start it.

Every step back undoes exactly one step of document_store._MIGRATIONS, in
one transaction per database. What is given up is said by the step:

- 2 -> 1 drops the workspace settings from each account's Personal
  database: whether the account was asked how it wants to use the app, and
  which workspace it had open. No document, deadline, or conversation is
  touched. The folders of business workspaces stay on disk, unread by the
  earlier app, and are found again when the newer app returns.

- 3 -> 2 drops the two tables of the business profile. In a Personal
  database they are empty; a database that holds a profile is refused, so
  no profile is lost by going back.

- 4 -> 3 drops the table of business documents, which is empty in a
  Personal database; a database that holds business documents is refused.

- 5 -> 4 drops the two tables of the invoices, empty in a Personal
  database; a database that holds invoices is refused.

- 6 -> 5 drops the three tables of the business deadlines, empty in a
  Personal database; a database that holds such deadlines is refused.

- 7 -> 6 drops the table of what was read from contracts and policies,
  empty in a Personal database; a database that holds such rows is refused.

- 8 -> 7 drops the three tables of the cash flow, empty in a Personal
  database; a database that holds transactions, their history, or an
  opening balance is refused.
- 9 -> 8 drops the tables of the categories and of the recurring and
  planned entries of the cash flow; a database that holds any is refused.
- 10 -> 9 drops the table of the payments of invoices; a database that
  holds a payment, also a reversed one, is refused.
- 11 -> 10 drops the tables of the CSV imports of the cash flow; a database
  that holds an import, also a rolled-back one, is refused.
- 12 -> 11 drops the text read from the saved documents. Nothing is lost:
  the earlier app reads it from the PDFs again.
- 13 -> 12 drops the columns of repeating deadlines from the calendar. A
  database that holds a deadline repeating every week or every month is
  refused: remove it from the calendar first, or keep the newer app.
- 14 -> 13 drops the accounts of the cash flow (the columns account and
  transfer_direction, and the account of an opening balance). The tables
  are empty in a Personal database; one that holds a transaction is refused.
- 15 -> 14 drops the hashes of the passages stored with the vectors of
  the saved documents. Nothing is lost: the vectors stay, and a newer app
  embeds the documents again once.
- 16 -> 15 drops the checkpoints of answers that wait for a decision. The
  earlier app keeps its own copy of a paused answer (paused_answers), so
  only an answer paused by the newer app is given up.
- 17 -> 16 drops the full-text index of the passages. Nothing is lost: the
  earlier app searches by meaning only, and a newer app fills it again.
- 18 -> 17 drops when the deadlines of the calendar were marked done. They
  stay marked done; only the date and time it happened are given up.

The databases of business workspaces are never taken back: only a version
of the app that knows workspaces opens them.
"""

import argparse
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

from document_assistant import database, document_store
from document_assistant.document_store import SCHEMA_VERSION, _connect


def _drop_workspace_settings(connection: database.Connection) -> None:
    connection.execute("DROP TABLE IF EXISTS workspace_settings")


def _drop_document_texts(connection: database.Connection) -> None:
    connection.execute("DROP TABLE IF EXISTS document_texts")


def _drop_calendar_repeats(connection: database.Connection) -> None:
    if connection.execute("SELECT 1 FROM calendar_events WHERE repeats != '' LIMIT 1").fetchone():
        raise database.Error(
            "The calendar holds a deadline that repeats, which an earlier "
            "version of the app cannot keep. Nothing was changed."
        )
    connection.execute("ALTER TABLE calendar_events DROP COLUMN repeats")
    connection.execute("ALTER TABLE calendar_events DROP COLUMN done_through")


def _drop_cash_flow_accounts(connection: database.Connection) -> None:
    for table in ("cash_flow_transactions", "cash_flow_opening_balances"):
        if connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
            raise database.Error(
                f"{table} holds business data, which an earlier version of the app cannot keep. Nothing was changed."
            )
    connection.execute("ALTER TABLE cash_flow_transactions DROP COLUMN account")
    connection.execute("ALTER TABLE cash_flow_transactions DROP COLUMN transfer_direction")
    connection.execute("ALTER TABLE cash_flow_opening_balances DROP COLUMN account")


def _drop_chunk_hashes(connection: database.Connection) -> None:
    connection.execute("ALTER TABLE document_chunks DROP COLUMN text_hash")


def _drop_graph_checkpoints(connection: database.Connection) -> None:
    connection.execute("DROP TABLE IF EXISTS graph_writes")
    connection.execute("DROP TABLE IF EXISTS graph_checkpoints")


def _drop_keyword_index(connection: database.Connection) -> None:
    connection.execute("DROP TABLE IF EXISTS chunk_search")


def _drop_calendar_done_times(connection: database.Connection) -> None:
    # Only when the deadlines were marked done; the marks themselves stay.
    connection.execute("ALTER TABLE calendar_events DROP COLUMN done_at")


def _drop_empty(connection: database.Connection, tables: tuple[str, ...]) -> None:
    for table in tables:
        if connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone():
            raise database.Error(
                f"{table} holds business data, which an earlier version of "
                "the app cannot keep. Nothing was changed."
            )
        connection.execute(f"DROP TABLE {table}")


# The step that takes a database from the version named to the one before.
ROLLBACKS: dict[int, Callable[[database.Connection], None]] = {
    2: _drop_workspace_settings,
    3: lambda connection: _drop_empty(connection, ("business_profile_versions", "business_profile_documents")),
    4: lambda connection: _drop_empty(connection, ("business_documents",)),
    5: lambda connection: _drop_empty(connection, ("invoices", "invoice_changes")),
    6: lambda connection: _drop_empty(
        connection, ("business_events", "business_event_changes", "business_event_scans")
    ),
    7: lambda connection: _drop_empty(connection, ("contract_records",)),
    8: lambda connection: _drop_empty(
        connection, ("cash_flow_transactions", "cash_flow_changes", "cash_flow_opening_balances")
    ),
    9: lambda connection: _drop_empty(
        connection,
        ("cash_flow_planned", "cash_flow_recurrences", "cash_flow_category_changes", "cash_flow_categories"),
    ),
    10: lambda connection: _drop_empty(connection, ("invoice_settlements",)),
    11: lambda connection: _drop_empty(connection, ("cash_flow_import_rows", "cash_flow_imports")),
    # Text read from the PDFs, which are kept: an earlier app reads them again.
    12: _drop_document_texts,
    13: _drop_calendar_repeats,
    14: _drop_cash_flow_accounts,
    15: _drop_chunk_hashes,
    16: _drop_graph_checkpoints,
    17: _drop_keyword_index,
    18: _drop_calendar_done_times,
}


def schema_version(database_path: Path) -> int:
    with closing(_connect(database_path)) as connection:
        return connection.execute("PRAGMA user_version").fetchone()[0]


def rollback_database(database_path: Path, version: int) -> int:
    """Take one database back to version; return the version it had.

    A database at or below version is left alone. Either every step
    succeeds or the database stays as it was.
    """
    if not 1 <= version <= SCHEMA_VERSION:
        raise ValueError(f"There is no schema version {version}.")
    with closing(_connect(database_path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            before = connection.execute("PRAGMA user_version").fetchone()[0]
            if before > SCHEMA_VERSION:
                raise document_store.SchemaVersionError(
                    f"{database_path} has schema version {before}, which this "
                    "version of the app does not know."
                )
            for step in range(before, version, -1):
                ROLLBACKS[step](connection)
                connection.execute(f"PRAGMA user_version = {step - 1}")
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
    return before


def personal_databases() -> list[Path]:
    """The Personal database of every account, and the database from before accounts."""
    paths = sorted(document_store.USERS_DIRECTORY.glob("*/documents.db"))
    if document_store.DATABASE_PATH.exists():
        paths.append(document_store.DATABASE_PATH)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--to", type=int, required=True, help="the schema version to go back to")
    parser.add_argument("--apply", action="store_true", help="change the databases; without it, only list them")
    parser.add_argument("paths", nargs="*", type=Path, help="more databases, such as the evaluation library")
    options = parser.parse_args()
    from dotenv import load_dotenv

    # The database key, as the app reads it.
    load_dotenv(document_store.DATABASE_PATH.parent.parent / ".env")
    for path in [*personal_databases(), *options.paths]:
        before = rollback_database(path, options.to) if options.apply else schema_version(path)
        after = min(before, options.to)
        action = "taken back" if options.apply else "would be taken back"
        note = f"{action} from version {before} to {after}" if before > after else f"already at version {before}"
        print(f"{path}: {note}")
    if not options.apply:
        print("Nothing was changed. Copy the data folder, then run again with --apply.")


if __name__ == "__main__":
    main()
