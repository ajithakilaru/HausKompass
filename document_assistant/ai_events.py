"""Counts of what went wrong in AI work, for monitoring.

A failed tool call, a grading that was skipped, an answer that could not be
created, and a request stopped by the daily limit are each written to the
log as one JSON line and counted per day in the account's database. The
Analytics page shows them as a share of the day's AI requests, and a log
entry "alert" is written when that share passes a threshold.

Only the kind of event is kept, never a question, an answer, or letter text.
"""

import logging
import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from contextvars import ContextVar
from datetime import date
from pathlib import Path

import pandas as pd

from document_assistant import database
from document_assistant.app_log import log_account, log_error, log_event
from document_assistant.document_store import (
    DATABASE_PATH,
    NotSignedInError,
    _connect,
    account_of,
    initialize_database,
    resolve_database_path,
)

TOOL_FAILED = "tool_failed"
GRADER_FALLBACK = "grader_fallback"
ANSWER_FAILED = "answer_failed"
LIMIT_HIT = "limit_hit"
# The events that count as errors, with their names on screen.
ERROR_LABELS = {
    TOOL_FAILED: "Failed tool calls",
    GRADER_FALLBACK: "Passage grading skipped",
    ANSWER_FAILED: "Failed answers",
}

# The share of a day's AI requests that may go wrong before an alert is
# logged, set in `.env`; 0 switches the alert off.
ALERT_VARIABLE = "HAUSKOMPASS_ALERT_ERROR_RATE"
DEFAULT_ALERT_RATE = 0.2
# A single failure on a quiet day is not an alert.
ALERT_MINIMUM_ERRORS = 5
# The length of an account's hash, as in the names of Langfuse traces.
_HASH_CHARACTERS = 16

# The database the events of the current work are counted in.
_database_path: ContextVar[Path | None] = ContextVar("event_database", default=None)


def alert_rate() -> float | None:
    """The error rate from which an alert is due; None for no alert."""
    try:
        rate = float(os.getenv(ALERT_VARIABLE, "").strip() or DEFAULT_ALERT_RATE)
    except ValueError:
        rate = DEFAULT_ALERT_RATE
    return rate if rate > 0 else None


def alert_due(errors: int, requests: int) -> bool:
    rate = alert_rate()
    return (
        rate is not None
        and errors >= ALERT_MINIMUM_ERRORS
        and errors / max(requests, 1) >= rate
    )


@contextmanager
def counting_events(database_path: Path = DATABASE_PATH) -> Iterator[None]:
    """Count the events of the work inside the block for this account.

    Without the block, as in tests and the evaluation, events are only
    logged. The account's database is found here, where the signed-in
    account is known, not later inside a node of the answer graph.
    """
    try:
        resolved = resolve_database_path(database_path)
    except NotSignedInError:
        yield
        return
    account = account_of(resolved)
    token = _database_path.set(resolved)
    try:
        with log_account(account[:_HASH_CHARACTERS] if account else None):
            yield
    finally:
        _database_path.reset(token)


def _day_totals(connection: database.Connection, day: str) -> tuple[int, int]:
    """The errors and the AI requests of one day."""
    marks = ", ".join("?" for _ in ERROR_LABELS)
    errors = connection.execute(
        f"SELECT COALESCE(SUM(count), 0) FROM ai_events WHERE day = ? AND event IN ({marks})",
        (day, *ERROR_LABELS),
    ).fetchone()[0]
    requests = connection.execute(
        "SELECT COALESCE(SUM(requests), 0) FROM ai_usage WHERE day = ?", (day,)
    ).fetchone()[0]
    return int(errors), int(requests)


def record_event(
    event: str, database_path: Path = DATABASE_PATH, today: date | None = None
) -> None:
    """Add one to the day's count of event, and log an alert when it is due."""
    day = (today or date.today()).isoformat()
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection, connection:
        connection.execute(
            """
            INSERT INTO ai_events (day, event, count) VALUES (?, ?, 1)
            ON CONFLICT (day, event) DO UPDATE SET count = count + 1
            """,
            (day, event),
        )
        errors, requests = _day_totals(connection, day)
    # Logged once, with the error that takes the day over the threshold.
    if (
        event in ERROR_LABELS
        and alert_due(errors, requests)
        and not alert_due(errors - 1, requests)
    ):
        log_event(
            "alert",
            level=logging.ERROR,
            reason="error_rate",
            errors=errors,
            requests=requests,
            rate=round(errors / max(requests, 1), 3),
            threshold=alert_rate(),
        )


def note_event(
    event: str,
    *,
    node: str | None = None,
    database_path: Path | None = None,
    **fields: object,
) -> None:
    """Log an event and count it. fields must hold no text from documents."""
    log_event(event, node=node, level=logging.WARNING, **fields)
    path = database_path or _database_path.get()
    if path is None:
        return
    try:
        record_event(event, path)
    except (database.Error, NotSignedInError) as error:
        # Bookkeeping must not stop the work it describes.
        log_error("AI events", error)


def event_counts(
    database_path: Path = DATABASE_PATH, start: date | None = None
) -> pd.DataFrame:
    """One row per day and event since start, with the day's AI requests."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        rows = connection.execute(
            """
            SELECT e.day, e.event, e.count,
                   (SELECT COALESCE(SUM(requests), 0) FROM ai_usage u WHERE u.day = e.day)
            FROM ai_events e
            WHERE e.day >= ?
            ORDER BY e.day, e.event
            """,
            (start.isoformat() if start else "",),
        ).fetchall()
    return pd.DataFrame(
        [tuple(row) for row in rows], columns=["Day", "Event", "Count", "Requests"]
    )


def error_rates(counts: pd.DataFrame) -> pd.DataFrame:
    """The errors per day as a share of the day's AI requests."""
    errors = counts[counts["Event"].isin(ERROR_LABELS)].copy()
    errors["Day"] = pd.to_datetime(errors["Day"])
    # An error can come without a counted request, so a day's share is at most 1.
    errors["Rate"] = (errors["Count"] / errors["Requests"].clip(lower=1)).clip(upper=1.0)
    return errors.reset_index(drop=True)


def errors_today(
    database_path: Path = DATABASE_PATH, today: date | None = None
) -> tuple[int, int]:
    """Today's errors and AI requests, for the alert on the Analytics page."""
    initialize_database(database_path)
    with closing(_connect(database_path)) as connection:
        return _day_totals(connection, (today or date.today()).isoformat())
