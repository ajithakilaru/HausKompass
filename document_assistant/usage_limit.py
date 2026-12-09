"""A daily limit on AI requests per account.

Every piece of work that calls the AI model counts as one request: a chat
answer, an analysed upload, a form, a document scanned for tax deductions,
and so on. The count is kept in the database of the workspace the work was
done in, and the limit is for the account: the requests of all its
workspaces are added up. The limit keeps one account, or a mistake, from
running up a large bill on the shared OpenRouter key.
"""

import os
from contextlib import closing
from datetime import date
from pathlib import Path

import streamlit as st

from document_assistant import database
from document_assistant.ai_events import LIMIT_HIT, note_event
from document_assistant.app_log import log_error
from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
    account_databases,
    account_of,
    initialize_database,
    resolve_database_path,
)
from document_assistant.i18n import t
from document_assistant.usage_ui import usage_tracker

# Set in `.env`; 0 switches the limit off.
LIMIT_VARIABLE = "HAUSKOMPASS_DAILY_AI_REQUESTS"
DEFAULT_DAILY_LIMIT = 200


def daily_limit() -> int | None:
    """The most AI requests an account may make in a day; None for no limit."""
    try:
        limit = int(os.getenv(LIMIT_VARIABLE, "").strip() or DEFAULT_DAILY_LIMIT)
    except ValueError:
        limit = DEFAULT_DAILY_LIMIT
    return limit if limit > 0 else None


def requests_in(database_path: Path, today: date | None = None) -> int:
    """The AI requests of the day counted in one database."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            "SELECT COALESCE(SUM(requests), 0) FROM ai_usage WHERE day = ?",
            ((today or date.today()).isoformat(),),
        ).fetchone()
    return int(row[0])


def requests_today(database_path: Path = DATABASE_PATH, today: date | None = None) -> int:
    """The account's AI requests of the day in all its workspaces, including
    those of a deleted account with the same sign-in, so that neither a
    second workspace nor deleting the account gets around the limit."""
    from document_assistant.account_data import carried_over_requests

    resolved = resolve_database_path(database_path)
    used = sum(requests_in(path, today) for path in account_databases(resolved))
    return used + carried_over_requests(account_of(resolved), today)


def _record(connection: database.Connection, kind: str, count: int, today: date | None) -> None:
    connection.execute(
        """
        INSERT INTO ai_usage (day, kind, requests) VALUES (?, ?, ?)
        ON CONFLICT (day, kind) DO UPDATE SET requests = requests + excluded.requests
        """,
        ((today or date.today()).isoformat(), kind, count),
    )


def record_requests(
    kind: str,
    count: int = 1,
    database_path: Path = DATABASE_PATH,
    today: date | None = None,
) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        _record(connection, kind, count, today)


def claim_requests(
    kind: str,
    count: int,
    limit: int | None,
    database_path: Path = DATABASE_PATH,
    today: date | None = None,
) -> bool:
    """Count requests if the day's limit allows them; False, counting nothing, if not.

    Checking and counting are one step for the whole account: the write
    lock of the account's Personal database is held from the count to the
    record, so two sessions (two tabs, or two people in the demo) cannot
    both see room for one more request and both make it.
    """
    resolved = resolve_database_path(database_path)
    personal = account_databases(resolved)[0]
    initialize_database(personal)
    initialize_database(resolved)
    with closing(_connect(personal)) as lock, lock:
        lock.execute("BEGIN IMMEDIATE")
        if limit is not None and requests_today(resolved, today) + count > limit:
            return False
        if resolved == personal:
            _record(lock, kind, count, today)
        else:
            record_requests(kind, count, resolved, today)
    return True


def use_ai_requests(
    kind: str, count: int = 1, database_path: Path = DATABASE_PATH
) -> bool:
    """Count AI requests that are about to be made, if the limit allows them.

    Returns False, with a notice on the page, when they would go over the
    day's limit; nothing is counted then and the caller must not call the
    model.
    """
    limit = daily_limit()
    try:
        if not claim_requests(kind, count, limit, database_path):
            note_event(LIMIT_HIT, database_path=database_path, kind=kind, limit=limit)
            st.warning(
                t(
                    "This account has reached its limit of {limit} AI requests "
                    "for today. You can still read your documents, calendar, "
                    "and conversations; new requests work again tomorrow.",
                    limit=limit,
                ),
                icon=":material/hourglass_disabled:",
            )
            return False
        # The tokens of the model calls that follow are counted as this work.
        usage_tracker().kind = kind
    except database.Error as error:
        # Bookkeeping must not stop the app; the pages report a database
        # that cannot be opened themselves.
        log_error("AI usage", error)
    return True
