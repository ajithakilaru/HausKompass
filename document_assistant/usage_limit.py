"""A daily limit on AI requests per account.

Every piece of work that calls the AI model counts as one request: a chat
answer, an analysed upload, a form, a document scanned for tax deductions,
and so on. The count is kept in the account's own database. The limit keeps
one account, or a mistake, from running up a large bill on the shared
OpenRouter key.
"""

import os
from contextlib import closing
from datetime import date
from pathlib import Path

import streamlit as st

from document_assistant import database
from document_assistant.app_log import log_error
from document_assistant.document_store import (
    DATABASE_PATH,
    _connect,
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


def requests_today(database_path: Path = DATABASE_PATH, today: date | None = None) -> int:
    """The account's AI requests of the day, including those of a deleted
    account with the same sign-in, so deleting it does not reset the limit."""
    from document_assistant.account_data import carried_over_requests

    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        row = connection.execute(
            "SELECT COALESCE(SUM(requests), 0) FROM ai_usage WHERE day = ?",
            ((today or date.today()).isoformat(),),
        ).fetchone()
    account = account_of(resolve_database_path(database_path))
    return int(row[0]) + carried_over_requests(account, today)


def record_requests(
    kind: str,
    count: int = 1,
    database_path: Path = DATABASE_PATH,
    today: date | None = None,
) -> None:
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO ai_usage (day, kind, requests) VALUES (?, ?, ?)
            ON CONFLICT (day, kind) DO UPDATE SET requests = requests + excluded.requests
            """,
            ((today or date.today()).isoformat(), kind, count),
        )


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
        if limit is not None and requests_today(database_path) + count > limit:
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
        record_requests(kind, count, database_path)
        # The tokens of the model calls that follow are counted as this work.
        usage_tracker().kind = kind
    except database.Error as error:
        # Bookkeeping must not stop the app; the pages report a database
        # that cannot be opened themselves.
        log_error("AI usage", error)
    return True
